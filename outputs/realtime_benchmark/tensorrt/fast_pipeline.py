"""How many FPS can we get? Pure TensorRT pipeline (YOLO engine + full WiLoR engine) plus:

  gpu crop    the 256x256 hand crop with grid_sample on the GPU instead of ViTDetDataset on the CPU
              (same affine as WiLoR's cv2.warpAffine, incl. left-hand flip and the anti-alias blur)
  tracking    the detector runs only every N frames; in between, the box comes from the last keypoints
              (keypoint box * 1.37, the measured ratio between detector box and keypoint box)
  pipelined   the detector for frame t+1 runs in a second thread while WiLoR works on frame t
              (throughput instead of latency: each frame still takes about the same time end to end)

Runs on consecutive frames (tracking needs them): 3 subjC gloved sessions x 3 cameras x 50 frames = 9 sequences,
tracking resets at each sequence start. Accuracy against the hand labels (2D px, 21 joints), and against the
per-frame baseline (CPU crop, detector every frame).

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib \
        .venv/bin/python outputs/realtime_benchmark/tensorrt/fast_pipeline.py
"""
import copy
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
SESSIONS = ["2026-11-02_subjC_gloved_open", "2026-11-02_subjC_gloved_operation", "2026-11-02_subjC_gloved_pinch"]
START, LENGTH = 100, 50
BOX_FROM_KEYPOINTS = 1.37
WARMUP = 20


def load_sequences():
    sequences = []
    for session in SESSIONS:
        for cam in ["cam0", "cam1", "cam2"]:
            names = [f"{session}/{cam}/color/{i:06d}.png" for i in range(START, START + LENGTH)]
            sequences.append([(name, cv2.imread(str(ROOT / "data" / "raw" / name))) for name in names])
    return sequences


def load_labels():
    """{image name: {side: keypoints_2d (21, 2)}} for the frames we use."""
    labels = {}
    for session in SESSIONS:
        data = np.load(ROOT / "data" / "labeled" / f"{session}.npz")
        for name, right, kp in zip(data["image"], data["is_right"], data["keypoints_2d"]):
            labels.setdefault(str(name), {})["right" if right else "left"] = kp
    return labels


def expand_to_aspect_ratio(wh, target=(192, 256)):
    w, h = wh
    w_t, h_t = target
    if h / w < h_t / w_t:
        return np.array([w, max(w * h_t / w_t, h)])
    return np.array([max(h * w_t / h_t, w), h])


def gaussian_kernel(sigma, device):
    radius = int(4.0 * sigma + 0.5)  # skimage / scipy truncate=4.0
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), radius


def blur(img, sigma):
    """Separable gaussian on (1, 3, H, W) with edge replication, like skimage.filters.gaussian(mode='nearest')."""
    k, r = gaussian_kernel(sigma, img.device)
    x = F.pad(img, (r, r, 0, 0), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)


BLUR = os.environ.get("WILOR_BLUR", "1") == "1"  # 0: skip WiLoR's anti-alias blur in the graphs (speed test)
MAX_BLUR_RADIUS = 4  # covers sigma up to 0.875, i.e. boxes up to ~1400 px; larger ones use the normal path
MAX_GRAPH_BOX = 512 * (1 + 2 * (MAX_BLUR_RADIUS - 0.5) / 4.0)


def blur_per_hand(frame, box_size):
    """WiLoR's anti-alias blur for each hand, with the sigma as a tensor (no host sync, CUDA-graph safe).

    frame (1, 3, H, W) -> (n, 3, H, W), one blurred copy per hand. factor = box_size / 256 / 2; if factor > 1.1,
    gaussian with sigma = (factor - 1) / 2, truncated at radius int(4 sigma + 0.5) like scipy; otherwise the
    identity kernel. Runs in FP16 and pads with zeros instead of skimage's edge replication: that only changes
    pixels within 4 px of the image border.
    """
    n = box_size.shape[0]
    if not BLUR:
        return frame.expand(n, -1, -1, -1)
    factor = box_size / 512.0
    sigma = ((factor - 1) / 2).clamp(min=1e-3)
    x = torch.arange(-MAX_BLUR_RADIUS, MAX_BLUR_RADIUS + 1, device=frame.device, dtype=torch.float32)
    radius = torch.floor(4.0 * sigma + 0.5).view(n, 1)
    k = torch.exp(-0.5 * (x.view(1, -1) / sigma.view(n, 1)) ** 2) * (x.abs().view(1, -1) <= radius)
    k = k / k.sum(dim=1, keepdim=True)
    identity = (x == 0).float().view(1, -1).expand(n, -1)
    k = torch.where((factor > 1.1).view(n, 1), k, identity).half()  # (n, 2R+1)
    k = k.repeat(3, 1)  # output channel order of a grouped conv: (channel 0: hand 0..n-1), (channel 1: ...), ...
    H, W = frame.shape[2:]
    r = MAX_BLUR_RADIUS
    y = F.conv2d(frame.half(), k.view(3 * n, 1, 1, -1), padding=(0, r), groups=3)  # 3 -> 3n channels
    y = F.conv2d(y, k.view(3 * n, 1, -1, 1), padding=(r, 0), groups=3 * n)
    return y.view(3, n, H, W).transpose(0, 1)


class Pipeline:
    def __init__(self, detector_engine, wilor_engine, cfg):
        from ultralytics import YOLO
        from bench_trt import TRTModule
        self.detector = YOLO(str(detector_engine), task="pose")
        self.wilor = TRTModule(wilor_engine)
        self.cfg = cfg
        self.size = cfg.MODEL.IMAGE_SIZE
        self.mean = torch.tensor(cfg.MODEL.IMAGE_MEAN, device="cuda").view(1, 3, 1, 1) * 255
        self.std = torch.tensor(cfg.MODEL.IMAGE_STD, device="cuda").view(1, 3, 1, 1) * 255
        self.focal_cfg = cfg.EXTRA.FOCAL_LENGTH
        u = torch.arange(self.size, device="cuda", dtype=torch.float32) - self.size / 2
        self.stream = torch.cuda.Stream()  # TensorRT warns about extra syncs on the default stream
        self.grid_u, self.grid_v = u.view(1, 1, -1).expand(1, self.size, -1), u.view(1, -1, 1).expand(1, -1, self.size)

    def detect(self, image):
        result = self.detector(image, conf=0.1, verbose=False)[0]
        hands = {}
        for box, confidence, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            side = "right" if cls == 1 else "left"
            if side not in hands or confidence > hands[side][1]:
                hands[side] = (box, confidence)
        return {side: h[0] for side, h in hands.items()}

    def boxes_to_params(self, boxes):
        b = np.array(boxes, dtype=np.float32)
        center = (b[:, 2:4] + b[:, 0:2]) / 2
        size = np.array([expand_to_aspect_ratio(2.0 * (x[2:4] - x[0:2])).max() for x in b], dtype=np.float32)
        return center, size

    def crop_gpu(self, frame_gpu, boxes, is_right):
        """frame_gpu (1, 3, H, W) float RGB 0..255. Returns (N, 3, 256, 256) normalized crops."""
        _, _, H, W = frame_gpu.shape
        center, size = self.boxes_to_params(boxes)
        crops = []
        for c, s, right in zip(center, size, is_right):
            src = frame_gpu
            factor = s / self.size / 2.0
            if factor > 1.1:
                src = blur(frame_gpu, (factor - 1) / 2)
            scale = s / self.size
            sign = 1.0 if right else -1.0  # left hands: mirror around the box center (WiLoR's flip)
            x = c[0] + sign * self.grid_u * scale
            y = c[1] + self.grid_v * scale
            grid = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], dim=-1)
            crops.append(F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=True))
        crops = torch.cat(crops)
        return (crops - self.mean) / self.std, center, size

    def crop_cpu(self, image, boxes, is_right):
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        dataset = ViTDetDataset(self.cfg, image, np.array(boxes), np.array(is_right, dtype=np.float32), rescale_factor=2.0)
        items = [dataset[i] for i in range(len(dataset))]
        img = torch.from_numpy(np.stack([it["img"] for it in items])).cuda()
        return img, np.stack([it["box_center"] for it in items]).astype(np.float32), np.array([it["box_size"] for it in items], np.float32)

    def keypoints(self, image, hands, gpu_crop):
        with torch.cuda.stream(self.stream):
            frame_gpu = upload(image) if gpu_crop else None
            return self._keypoints(image, frame_gpu, hands, gpu_crop)

    def _keypoints(self, image, frame_gpu, hands, gpu_crop):
        sides = list(hands)
        boxes = [hands[s] for s in sides]
        is_right = [s == "right" for s in sides]
        if gpu_crop:
            img, center, size = self.crop_gpu(frame_gpu, boxes, is_right)
        else:
            img, center, size = self.crop_cpu(image, boxes, is_right)
        out = self.wilor(img)
        H, W = image.shape[:2]
        sign = torch.tensor([1.0 if r else -1.0 for r in is_right], device="cuda")
        cam = out["pred_cam"].float().clone()
        cam[:, 1] = sign * cam[:, 1]
        focal = self.focal_cfg / self.size * max(W, H)
        center_t = torch.from_numpy(center).cuda()
        bs = torch.from_numpy(size).cuda() * cam[:, 0] + 1e-9
        cam_t = torch.stack([2 * (center_t[:, 0] - W / 2) / bs + cam[:, 1], 2 * (center_t[:, 1] - H / 2) / bs + cam[:, 2],
                             2 * focal / bs], dim=-1)
        joints = out["pred_keypoints_3d"].float().clone()
        joints[:, :, 0] = sign[:, None] * joints[:, :, 0]
        points = joints + cam_t[:, None]
        pixels = focal * points[:, :, :2] / points[:, :, 2:3] + torch.tensor([W / 2, H / 2], device="cuda")
        pixels = pixels.cpu().numpy()
        return {s: pixels[i] for i, s in enumerate(sides)}


class GraphedPipeline(Pipeline):
    """Crop + WiLoR engine + postprocessing captured as one CUDA graph per (number of hands, frame size).

    Per frame the host only copies the frame and 4 numbers per hand into static buffers and replays the graph.
    WiLoR's anti-alias blur is part of the graph (blur_per_hand); only boxes over ~1400 px use the normal path.
    """

    def __init__(self, *args):
        super().__init__(*args)
        self.graphs = {}

    def _body(self, frame_u8, params, wilor, half_wh):
        H, W = frame_u8.shape[:2]
        n = params.shape[0]
        frame = blur_per_hand(frame_u8.permute(2, 0, 1).flip(0).unsqueeze(0), params[:, 2] * self.size)
        cx, cy, scale, sign = [params[:, i].view(n, 1, 1) for i in range(4)]
        x = cx + sign * self.grid_u * scale
        y = cy + self.grid_v * scale
        grid = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], dim=-1)
        # FP32 sampling: an FP16 grid would be off by up to ~0.6 px at 1280 px
        img = (F.grid_sample(frame.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
               - self.mean) / self.std
        out = wilor(img)
        sign = params[:, 3]
        cam = out["pred_cam"].float()
        cam = torch.stack([cam[:, 0], sign * cam[:, 1], cam[:, 2]], dim=-1)
        focal = self.focal_cfg / self.size * max(W, H)
        bs = params[:, 2] * self.size * cam[:, 0] + 1e-9
        cam_t = torch.stack([2 * (params[:, 0] - W / 2) / bs + cam[:, 1], 2 * (params[:, 1] - H / 2) / bs + cam[:, 2],
                             2 * focal / bs], dim=-1)
        joints = out["pred_keypoints_3d"].float()
        joints = torch.cat([sign.view(n, 1, 1) * joints[:, :, :1], joints[:, :, 1:]], dim=-1)
        points = joints + cam_t[:, None]
        return focal * points[:, :, :2] / points[:, :, 2:3] + half_wh

    def _graph(self, n, shape):
        key = (n,) + tuple(shape)
        if key not in self.graphs:
            frame_u8 = torch.zeros(shape, dtype=torch.uint8, device="cuda")
            params = torch.tensor([[shape[1] / 2, shape[0] / 2, 1.0, 1.0]] * n, device="cuda")
            wilor = copy.copy(self.wilor)  # own execution context per graph: its shapes stay fixed
            wilor.context = wilor.engine.create_execution_context()
            half_wh = torch.tensor([shape[1] / 2, shape[0] / 2], device="cuda")
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._body(frame_u8, params, wilor, half_wh)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                pixels = self._body(frame_u8, params, wilor, half_wh)
            self.graphs[key] = (graph, frame_u8, params, pixels, wilor, half_wh)  # keep every input alive
        return self.graphs[key]

    def keypoints(self, image, hands, gpu_crop=True):
        sides = list(hands)
        center, size = self.boxes_to_params([hands[s] for s in sides])
        if (size > MAX_GRAPH_BOX).any():
            return super().keypoints(image, hands, True)
        p = np.stack([center[:, 0], center[:, 1], size / self.size,
                      np.array([1.0 if s == "right" else -1.0 for s in sides])], axis=1).astype(np.float32)
        graph, frame_u8, params, pixels, _, _ = self._graph(len(sides), image.shape)
        with torch.cuda.stream(self.stream):
            frame_u8.copy_(torch.from_numpy(image))
            params.copy_(torch.from_numpy(p))  # blocking: p is a temporary
            graph.replay()
            out = pixels.cpu().numpy()
        return {s: out[i] for i, s in enumerate(sides)}


class FrameGraph(GraphedPipeline):
    """The whole frame as one CUDA graph: letterbox on the GPU -> YOLO engine -> best box per class (left, right)
    -> both crops -> WiLoR engine (always batch 2) -> pixels. One copy in, one copy out, one sync per frame.

    The best box per class is exactly what NMS + "most confident box per side" keeps (the top box is never
    suppressed), so no NMS is needed. A hand is valid if its confidence is above 0.1. Frames with a box over
    ~1400 px (blur kernel wider than the graph's) fall back to the normal GPU path.
    """

    def __init__(self, pipe, detector_raw):
        from bench_trt import TRTModule
        self.__dict__.update(pipe.__dict__)
        self.graphs = {}
        self.yolo = TRTModule(detector_raw)
        self.in_h, self.in_w = self.yolo.engine.get_tensor_shape(self.yolo.inputs[0])[2:]
        self.fallback = pipe

    def _frame_body(self, frame_u8, consts):
        H, W = frame_u8.shape[:2]
        gain, new_w, new_h, left, top = consts["letterbox"]
        rgb = frame_u8.permute(2, 0, 1).flip(0).unsqueeze(0).float()
        small = F.interpolate(rgb, size=(new_h, new_w), mode="bilinear", align_corners=False)
        x = F.pad(small, (left, self.in_w - new_w - left, top, self.in_h - new_h - top), value=114.0) / 255.0
        pred = self.yolo(x)["output0"][0].float()  # (4 + 2 classes + 63, anchors)
        scores = pred[4:6]
        best_class = scores.argmax(0)
        boxes, conf = [], []
        for c in (0, 1):  # 0 = left, 1 = right
            masked = torch.where(best_class == c, scores[c], torch.zeros_like(scores[c]))
            i = masked.argmax().view(1)  # stays on the GPU: no sync inside the graph
            conf.append(masked.index_select(0, i)[0])
            boxes.append(pred[:4].index_select(1, i)[:, 0])
        conf = torch.stack(conf)
        xywh = torch.stack(boxes)
        cx = ((xywh[:, 0] - left) / gain).clamp(0, W)
        cy = ((xywh[:, 1] - top) / gain).clamp(0, H)
        x1 = ((xywh[:, 0] - xywh[:, 2] / 2 - left) / gain).clamp(0, W)
        x2 = ((xywh[:, 0] + xywh[:, 2] / 2 - left) / gain).clamp(0, W)
        y1 = ((xywh[:, 1] - xywh[:, 3] / 2 - top) / gain).clamp(0, H)
        y2 = ((xywh[:, 1] + xywh[:, 3] / 2 - top) / gain).clamp(0, H)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        size = torch.maximum(2 * (x2 - x1) * 256 / 192, 2 * (y2 - y1))  # expand_to_aspect_ratio(...).max()
        params = torch.stack([cx, cy, size / self.size, consts["sign"]], dim=1)
        pixels = self._body(frame_u8, params, consts["wilor"], consts["half_wh"])
        return pixels, conf, size

    def _frame_graph(self, shape):
        key = tuple(shape)
        if key not in self.graphs:
            H, W = shape[:2]
            gain = min(self.in_w / W, self.in_h / H)
            new_w, new_h = int(round(W * gain)), int(round(H * gain))
            left, top = int(round((self.in_w - new_w) / 2 - 0.1)), int(round((self.in_h - new_h) / 2 - 0.1))
            wilor = copy.copy(self.wilor)
            wilor.context = wilor.engine.create_execution_context()
            consts = {"letterbox": (gain, new_w, new_h, left, top), "wilor": wilor,
                      "sign": torch.tensor([-1.0, 1.0], device="cuda"),
                      "half_wh": torch.tensor([W / 2, H / 2], device="cuda")}
            frame_u8 = torch.zeros(shape, dtype=torch.uint8, device="cuda")
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._frame_body(frame_u8, consts)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                outs = self._frame_body(frame_u8, consts)
            self.graphs[key] = (graph, frame_u8, outs, consts)  # consts keeps every captured input alive
        return self.graphs[key]

    def frame(self, image):
        """Returns {side: keypoints (21, 2)} for one BGR frame."""
        graph, frame_u8, (pixels, conf, size), _ = self._frame_graph(image.shape)
        with torch.cuda.stream(self.stream):
            frame_u8.copy_(torch.from_numpy(image))
            graph.replay()
            out = torch.cat([pixels.reshape(-1), conf, size]).cpu().numpy()
        pixels, conf, size = out[:84].reshape(2, 21, 2), out[84:86], out[86:88]
        valid = conf > 0.1
        if (valid & (size > MAX_GRAPH_BOX)).any():  # box over ~1400 px: blur kernel too wide, use the normal path
            hands = self.fallback.detect(image)
            return self.fallback.keypoints(image, hands, True) if hands else {}
        return {side: pixels[i] for i, side in enumerate(["left", "right"]) if valid[i]}


def run_frame_graph(fg, sequences):
    results, latencies = {}, []
    wall_start = time.perf_counter()
    for sequence in sequences:
        for name, image in sequence:
            start = time.perf_counter()
            results[name] = fg.frame(image)
            latencies.append((time.perf_counter() - start) * 1000)
    return latencies, {"frame": latencies}, time.perf_counter() - wall_start, results


def boxes_from_keypoints(keypoints, shape):
    H, W = shape[:2]
    boxes = {}
    for side, kp in keypoints.items():
        lo, hi = kp.min(0), kp.max(0)
        c, half = (lo + hi) / 2, (hi - lo) / 2 * BOX_FROM_KEYPOINTS
        box = [max(0, c[0] - half[0]), max(0, c[1] - half[1]), min(W - 1, c[0] + half[0]), min(H - 1, c[1] + half[1])]
        if box[2] - box[0] > 8 and box[3] - box[1] > 8:
            boxes[side] = box
    return boxes


def upload(image):
    t = torch.from_numpy(image).cuda(non_blocking=True)
    return t.permute(2, 0, 1)[[2, 1, 0]].unsqueeze(0).float()  # BGR -> RGB, (1, 3, H, W)


def run(pipe, sequences, gpu_crop=True, detect_every=1, pipelined=False, graph=False):
    """Returns per-frame latencies (ms), wall time, and {image name: {side: keypoints}}."""
    results, latencies, stages = {}, [], {"detect": [], "crop+wilor+post": []}
    pool = ThreadPoolExecutor(1) if pipelined else None
    wall_start = time.perf_counter()
    for sequence in sequences:
        last = {}
        pending = pool.submit(pipe.detect, sequence[0][1]) if pipelined else None
        for t, (name, image) in enumerate(sequence):
            start = time.perf_counter()
            if pipelined:
                hands = pending.result()
                if t + 1 < len(sequence):
                    pending = pool.submit(pipe.detect, sequence[t + 1][1])
            elif t % detect_every == 0 or not last:
                hands = pipe.detect(image)
            else:
                hands = boxes_from_keypoints(last, image.shape)
            mid = time.perf_counter()
            if hands:
                last = (pipe.graphed if graph else pipe).keypoints(image, hands, gpu_crop)
            else:
                last = {}
            end = time.perf_counter()
            results[name] = last
            latencies.append((end - start) * 1000)
            stages["detect"].append((mid - start) * 1000)
            stages["crop+wilor+post"].append((end - mid) * 1000)
    wall = time.perf_counter() - wall_start
    if pool:
        pool.shutdown()
    return latencies, stages, wall, results


def errors_vs_labels(results, labels):
    errs, missed, total = [], 0, 0
    for name, sides in labels.items():
        if name not in results:
            continue
        for side, kp in sides.items():
            total += 1
            if side in results[name]:
                errs.append(np.linalg.norm(results[name][side] - kp, axis=-1).mean())
            else:
                missed += 1
    e = np.array(errs)
    return {"mean_px": float(e.mean()), "median_px": float(np.median(e)), "p95_px": float(np.percentile(e, 95)),
            "found": f"{total - missed}/{total}"}


def deviation(a, b):
    d = [np.linalg.norm(a[n][s] - b[n][s], axis=-1).mean() for n in a for s in a[n] if n in b and s in b[n]]
    return {"mean_px": float(np.mean(d)), "p95_px": float(np.percentile(d, 95)), "max_px": float(np.max(d))}


def wilor_config():
    from wilor.configs import get_config
    cwd = os.getcwd()
    os.chdir(Path.home() / "WiLoR")
    cfg = get_config("./pretrained_models/model_config.yaml", update_cachedir=True)
    os.chdir(cwd)
    cfg.defrost()
    cfg.MODEL.BBOX_SHAPE = [192, 256]  # as load_wilor sets it for the ViT backbone
    cfg.freeze()
    return cfg


def main():
    """argv: [wilor engine file in engines/ (default full_fp16.engine)] [variant names to run (default all)]"""
    from bench_trt import BASELINE, ENGINES, Sampler, meminfo_used_gb
    sampler = Sampler()
    engine = sys.argv[1] if len(sys.argv) > 1 else "full_fp16.engine"
    only = sys.argv[2:]
    pipe = Pipeline(ENGINES / "detector.engine", ENGINES / engine, wilor_config())
    graphed = GraphedPipeline.__new__(GraphedPipeline)  # shares the detector and the engine with pipe
    graphed.__dict__.update(pipe.__dict__)
    graphed.graphs = {}
    pipe.graphed = graphed
    sequences = load_sequences()
    labels = load_labels()
    labels = {n: labels[n] for seq in sequences for n, _ in seq if n in labels}
    print(f"{sum(len(s) for s in sequences)} frames in {len(sequences)} sequences, {sum(len(v) for v in labels.values())} labeled hands", flush=True)
    warm = [sequences[0][:WARMUP]]
    for gpu in (False, True):
        run(pipe, warm, gpu_crop=gpu)
    for n in (1, 2):
        graphed._graph(n, sequences[0][0][1].shape)
    run(pipe, warm, graph=True)
    frame_graph = FrameGraph(pipe, ENGINES / "detector_raw.engine")
    run_frame_graph(frame_graph, warm)

    variants = [("baseline_cpu_crop", dict(gpu_crop=False)), ("gpu_crop", dict(gpu_crop=True)),
                ("gpu_crop_track2", dict(detect_every=2)), ("gpu_crop_track3", dict(detect_every=3)),
                ("gpu_crop_track5", dict(detect_every=5)), ("gpu_crop_pipelined", dict(pipelined=True)),
                ("graph", dict(graph=True)), ("graph_pipelined", dict(graph=True, pipelined=True)),
                ("graph_track3", dict(graph=True, detect_every=3)), ("frame_graph", dict(frame_graph=True))]
    if only:
        variants = [v for v in variants if v[0] in only or v[0] == "baseline_cpu_crop"]
    report, outputs = {"engine": engine}, {}
    for name, kwargs in variants:
        if kwargs.get("frame_graph"):
            lat, stages, wall, res = run_frame_graph(frame_graph, sequences)
        else:
            lat, stages, wall, res = run(pipe, sequences, **kwargs)
        outputs[name] = res
        lat = np.array(lat)
        n = len(lat)
        row = {"latency_median_ms": float(np.median(lat)), "latency_p95_ms": float(np.percentile(lat, 95)),
               "fps_throughput": n / wall, "fps_median_latency": 1000 / float(np.median(lat)),
               "stages_median_ms": {k: float(np.median(v)) for k, v in stages.items()},
               "vs_labels": errors_vs_labels(res, labels)}
        if name != "baseline_cpu_crop":
            row["vs_baseline"] = deviation(res, outputs["baseline_cpu_crop"])
        report[name] = row
        print(name, json.dumps(row), flush=True)
    report["memory"] = {"system_peak_gb": sampler.peak - BASELINE, "system_end_gb": meminfo_used_gb() - BASELINE,
                        "note": "system-wide used memory minus the value at process start (before CUDA init)"}
    sampler.stop()
    print("memory", json.dumps(report["memory"]), flush=True)
    tag = Path(engine).stem + ("" if BLUR else "_noblur")
    (OUT / "results" / f"fast_pipeline_{tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
