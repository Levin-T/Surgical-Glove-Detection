"""Is live tracking with three cameras fast enough? The fast pipeline (fast_pipeline.py, one camera: 9.2 ms) extended
to a synchronized set of three frames, with the multi-view hand selection (inference/multiview.py) in between:

  stage 1 (one CUDA graph)  3 frames -> GPU letterbox -> YOLO engine x3 -> top 100 raw boxes per camera
  host                      per-class NMS (like Ultralytics, IoU 0.7) -> HandSelector (3D hands, sides, work volume)
  stage 2 (CUDA graphs)     the chosen crops of all cameras -> WiLoR FP8 engine (max batch 4: more crops = 2 calls)

Variants:
  per_camera   the old rule, one FrameGraph per image (best box per class), 3 images one after the other
  all_views    multi-view selection, WiLoR on every chosen crop (up to 6: 2 hands x 3 cameras)
  best2_views  multi-view selection, WiLoR only on the two most confident views per hand (up to 4 crops)

Timing starts with the three BGR frames in host memory (as the RealSense driver delivers them: no decoding) and
ends with the keypoints on the host. Not included: camera exposure/USB transfer, which runs in the camera threads.
WiLoR's anti-alias blur is off in the multi-camera graphs (report.md part 2: no measurable effect).
Data: 3 subjC gloved sessions, frames 100-249, all three cameras (the multi-view parameters come from subjA/subjB).

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib \
        .venv/bin/python outputs/realtime_benchmark/tensorrt/multicam_pipeline.py [full_fp8.engine]
"""
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
from fast_pipeline import FrameGraph, GraphedPipeline, Pipeline, wilor_config  # noqa: E402
from inference.multiview import HandSelector, Params, load_views  # noqa: E402

SESSIONS = ["2026-11-02_subjC_gloved_open", "2026-11-02_subjC_gloved_operation", "2026-11-02_subjC_gloved_pinch"]
START, LENGTH = 100, 150
CAMERAS = 3
TOPK = 100
MAX_BATCH = 4  # the WiLoR engines are built for 1..4 crops
WARMUP = 20


def area(b):
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])


def nms(boxes, scores, iou=0.7):
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        order = rest[inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9) <= iou]
    return keep


def detections_from_raw(raw, min_conf=0.05):
    """raw (TOPK, 6) x1 y1 x2 y2 conf cls -> (boxes, conf, is_right) after per-class NMS, like Ultralytics."""
    raw = raw[raw[:, 4] >= min_conf]
    keep = []
    for cls in (0, 1):
        idx = np.flatnonzero(raw[:, 5] == cls)
        keep += list(idx[nms(raw[idx, :4], raw[idx, 4])])
    raw = raw[keep]
    return raw[:, :4], raw[:, 4], raw[:, 5] == 1


class MultiCamGraph(FrameGraph):
    def __init__(self, pipe, detector_raw):
        super().__init__(pipe, detector_raw)
        self.det_graph = None
        self.crop_graphs = {}

    def _detect_body(self, frames_u8, consts):
        C, H, W = frames_u8.shape[:3]
        gain, new_w, new_h, left, top = consts["letterbox"]
        rgb = frames_u8.permute(0, 3, 1, 2).flip(1).float()  # (C, 3, H, W) RGB
        small = F.interpolate(rgb, size=(new_h, new_w), mode="bilinear", align_corners=False)
        x = F.pad(small, (left, self.in_w - new_w - left, top, self.in_h - new_h - top), value=114.0) / 255.0
        out = []
        for c in range(C):  # the YOLO engine has batch 1
            pred = self.yolo(x[c:c + 1])["output0"][0].float()
            conf, cls = pred[4:6].max(0)
            top_conf, idx = conf.topk(TOPK)
            xywh = pred[:4].index_select(1, idx)
            x1 = ((xywh[0] - xywh[2] / 2 - left) / gain).clamp(0, W)
            x2 = ((xywh[0] + xywh[2] / 2 - left) / gain).clamp(0, W)
            y1 = ((xywh[1] - xywh[3] / 2 - top) / gain).clamp(0, H)
            y2 = ((xywh[1] + xywh[3] / 2 - top) / gain).clamp(0, H)
            out.append(torch.stack([x1, y1, x2, y2, top_conf, cls.index_select(0, idx).float()], 1))
        return torch.stack(out), rgb.half()

    def detect(self, images):
        if self.det_graph is None:
            H, W = images[0].shape[:2]
            gain = min(self.in_w / W, self.in_h / H)
            new_w, new_h = int(round(W * gain)), int(round(H * gain))
            left, top = int(round((self.in_w - new_w) / 2 - 0.1)), int(round((self.in_h - new_h) / 2 - 0.1))
            consts = {"letterbox": (gain, new_w, new_h, left, top)}
            frames_u8 = torch.zeros((CAMERAS, H, W, 3), dtype=torch.uint8, device="cuda")
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._detect_body(frames_u8, consts)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                raw, frames_rgb = self._detect_body(frames_u8, consts)
            self.det_graph = (graph, frames_u8, raw, frames_rgb, consts)
        graph, frames_u8, raw, _, _ = self.det_graph
        with torch.cuda.stream(self.stream):
            frames_u8.copy_(torch.from_numpy(np.stack(images)))
            graph.replay()
            raw = raw.cpu().numpy()
        return [detections_from_raw(r) for r in raw]

    def _crop_body(self, frames_rgb, cams, params, wilor, half_wh):
        H, W = frames_rgb.shape[2:]
        n = params.shape[0]
        frame = frames_rgb.index_select(0, cams)
        cx, cy, scale, sign = [params[:, i].view(n, 1, 1) for i in range(4)]
        x = cx + sign * self.grid_u * scale
        y = cy + self.grid_v * scale
        grid = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], dim=-1)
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

    def _crop_graph(self, n):
        if n not in self.crop_graphs:
            _, _, _, frames_rgb, _ = self.det_graph
            H, W = frames_rgb.shape[2:]
            cams = torch.zeros(n, dtype=torch.long, device="cuda")
            params = torch.tensor([[W / 2, H / 2, 1.0, 1.0]] * n, device="cuda")
            wilor = copy.copy(self.wilor)
            wilor.context = wilor.engine.create_execution_context()
            half_wh = torch.tensor([W / 2, H / 2], device="cuda")
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._crop_body(frames_rgb, cams, params, wilor, half_wh)
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                pixels = self._crop_body(frames_rgb, cams, params, wilor, half_wh)
            self.crop_graphs[n] = (graph, cams, params, pixels, wilor, half_wh)
        return self.crop_graphs[n]

    def keypoints(self, crops):
        """crops: list of (camera, box, side). Returns one (21, 2) array per crop."""
        out = []
        for start in range(0, len(crops), MAX_BATCH):
            chunk = crops[start:start + MAX_BATCH]
            boxes = [c[1] for c in chunk]
            center, size = self.boxes_to_params(boxes)
            p = np.stack([center[:, 0], center[:, 1], size / self.size,
                          np.array([1.0 if c[2] == "right" else -1.0 for c in chunk])], 1).astype(np.float32)
            graph, cams, params, pixels, _, _ = self._crop_graph(len(chunk))
            with torch.cuda.stream(self.stream):
                cams.copy_(torch.tensor([c[0] for c in chunk]))
                params.copy_(torch.from_numpy(p))
                graph.replay()
                out += list(pixels.cpu().numpy())
        return out


def select_crops(chosen, hands, views_per_hand):
    """chosen: per camera {side: (box, conf)}. With views_per_hand, keep each side's most confident views."""
    crops = [(c, box, side, conf) for c, sides in enumerate(chosen) for side, (box, conf) in sides.items()]
    if views_per_hand:
        kept = []
        for side in ("left", "right"):
            mine = sorted([x for x in crops if x[2] == side], key=lambda x: -x[3])
            kept += mine[:views_per_hand]
        crops = kept
    return [(c, box, side) for c, box, side, _ in crops]


def load_data():
    sets, labels = [], {}
    for session in SESSIONS:
        frames = []
        for f in range(START, START + LENGTH):
            frames.append((session, f, [cv2.imread(str(ROOT / "data" / "raw" / session / f"cam{c}" / "color" / f"{f:06d}.png"))
                                        for c in range(CAMERAS)]))
        sets.append(frames)
        data = np.load(ROOT / "data" / "labeled" / f"{session}.npz")
        for name, right, kp, frame in zip(data["image"], data["is_right"], data["keypoints_2d"], data["frame"]):
            if START <= frame < START + LENGTH:
                labels[(session, int(frame), int(str(name).split("/")[1][3:]), "right" if right else "left")] = kp
    return sets, labels


def make_selector(session):
    fit = json.loads((ROOT / "outputs" / "multiview_side" / "fit.json").read_text())
    params = Params(hand_size=fit["hand_size"], **fit.get("params", {}))
    views = load_views(ROOT / "data" / "raw" / session / "calibration.json")
    return HandSelector(views, (fit["low"], fit["high"]), params, fit["right_direction"])


def run_multiview(mc, sets, views_per_hand):
    results, times = {}, {"total": [], "detect": [], "select": [], "wilor": [], "crops": []}
    wall = time.perf_counter()
    for frames in sets:
        selector = make_selector(frames[0][0])
        for session, f, images in frames:
            t0 = time.perf_counter()
            dets = mc.detect(images)
            t1 = time.perf_counter()
            chosen, hands = selector.update(dets)
            crops = select_crops(chosen, hands, views_per_hand)
            t2 = time.perf_counter()
            pixels = mc.keypoints(crops) if crops else []
            t3 = time.perf_counter()
            for (c, _, side), px in zip(crops, pixels):
                results[(session, f, c, side)] = px
            for k, v in (("total", t3 - t0), ("detect", t1 - t0), ("select", t2 - t1), ("wilor", t3 - t2)):
                times[k].append(v * 1000)
            times["crops"].append(len(crops))
    return results, times, time.perf_counter() - wall


def run_per_camera(fg, sets):
    results, times = {}, {"total": []}
    wall = time.perf_counter()
    for frames in sets:
        for session, f, images in frames:
            t0 = time.perf_counter()
            for c, image in enumerate(images):
                for side, px in fg.frame(image).items():
                    results[(session, f, c, side)] = px
            times["total"].append((time.perf_counter() - t0) * 1000)
    return results, times, time.perf_counter() - wall


def accuracy(results, labels):
    errors = [np.linalg.norm(results[k] - kp, axis=-1).mean() for k, kp in labels.items() if k in results]
    e = np.array(errors)
    return {"found": f"{len(e)}/{len(labels)}", "mean_px": float(e.mean()), "median_px": float(np.median(e)),
            "over_100px": int((e > 100).sum())}


def main():
    from bench_trt import ENGINES
    engine = sys.argv[1] if len(sys.argv) > 1 else "full_fp8.engine"
    pipe = Pipeline(ENGINES / "detector.engine", ENGINES / engine, wilor_config())
    graphed = GraphedPipeline.__new__(GraphedPipeline)
    graphed.__dict__.update(pipe.__dict__)
    graphed.graphs = {}
    pipe.graphed = graphed
    sets, labels = load_data()
    print(f"{sum(len(s) for s in sets)} frame sets x {CAMERAS} cameras, {len(labels)} labeled hands", flush=True)
    fg = FrameGraph(pipe, ENGINES / "detector_raw.engine")
    mc = MultiCamGraph(pipe, ENGINES / "detector_raw.engine")
    warm = [sets[0][:WARMUP]]
    run_per_camera(fg, warm)
    for n in range(1, MAX_BATCH + 1):
        mc.detect(warm[0][0][2])
        mc._crop_graph(n)
    run_multiview(mc, warm, None)
    report = {"engine": engine, "frame_sets": sum(len(s) for s in sets)}
    for name, fn in (("per_camera", lambda: run_per_camera(fg, sets)),
                     ("all_views", lambda: run_multiview(mc, sets, None)),
                     ("best2_views", lambda: run_multiview(mc, sets, 2))):
        results, times, wall = fn()
        total = np.array(times["total"])
        row = {"latency_median_ms": float(np.median(total)), "latency_p95_ms": float(np.percentile(total, 95)),
               "latency_max_ms": float(total.max()), "fps_median_latency": 1000 / float(np.median(total)),
               "fps_throughput": len(total) / wall,
               "stages_median_ms": {k: float(np.median(v)) for k, v in times.items() if k not in ("total", "crops")},
               "crops_mean": float(np.mean(times["crops"])) if "crops" in times else None,
               "vs_labels": accuracy(results, labels)}
        report[name] = row
        print(name, json.dumps(row), flush=True)
    (OUT / "results" / f"multicam_{Path(engine).stem}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
