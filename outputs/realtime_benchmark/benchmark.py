"""Real-time benchmark of the current pipeline (YOLO hand detector + WiLoR with the LoRA finetune), batch 1 = one frame.

Times every stage per frame with CUDA synchronisation: detector, WiLoR preprocessing (crop on the CPU), WiLoR forward
(split into ViT backbone and the rest), postprocessing. Runs several precision variants on the same frames.

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD .venv/bin/python outputs/realtime_benchmark/benchmark.py
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "realtime_benchmark"
SESSIONS = ["2026-11-02_subjC_gloved_open", "2026-11-02_subjC_gloved_operation", "2026-11-02_subjC_gloved_pinch"]
FRAMES_PER_CAMERA = 15
WARMUP = 15


def load_frames():
    frames = []
    for session in SESSIONS:
        for cam in ["cam0", "cam1", "cam2"]:
            folder = ROOT / "data" / "raw" / session / cam / "color"
            names = sorted(folder.glob("*.png"))
            for name in names[:: max(1, len(names) // FRAMES_PER_CAMERA)][:FRAMES_PER_CAMERA]:
                frames.append(cv2.imread(str(name)))
    return frames


class Timer:
    def __init__(self):
        self.times = {}

    def mark(self):
        torch.cuda.synchronize()
        return time.perf_counter()

    def add(self, key, start):
        end = self.mark()
        self.times.setdefault(key, []).append((end - start) * 1000)
        return end


def make_backbone_hooks(model, holder):
    state = {}

    def before(module, args):
        state["start"] = holder["timer"].mark()

    def after(module, args, output):
        holder["timer"].add("wilor_backbone", state["start"])

    model.backbone.register_forward_pre_hook(before)
    model.backbone.register_forward_hook(after)


def run_frame(predictor, image, timer, wilor_dtype, yolo_half):
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils.renderer import cam_crop_to_full

    start = timer.mark()
    t0 = start
    result = predictor.detector(image, conf=predictor.min_confidence, verbose=False, half=yolo_half)[0]
    hands = {}
    for box, confidence, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
        side = "right" if cls == 1 else "left"
        if side not in hands or confidence > hands[side][1]:
            hands[side] = (box, confidence)
    t0 = timer.add("detector", t0)
    if not hands:
        timer.add("total", start)
        return 0
    boxes = [h[0] for h in hands.values()]
    is_right = [s == "right" for s in hands]
    dataset = ViTDetDataset(predictor.cfg, image, np.array(boxes), np.array(is_right, dtype=np.float32), rescale_factor=2.0)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)))
    batch = {k: v.to(predictor.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    t0 = timer.add("wilor_preprocess", t0)
    with torch.no_grad(), torch.autocast("cuda", dtype=wilor_dtype, enabled=wilor_dtype != torch.float32):
        out = predictor.model(batch)
    t0 = timer.add("wilor_forward", t0)
    sign = 2 * batch["right"] - 1
    cam = out["pred_cam"].float().clone()
    cam[:, 1] = sign * cam[:, 1]
    img_size = batch["img_size"].float()
    focal = predictor.cfg.EXTRA.FOCAL_LENGTH / predictor.cfg.MODEL.IMAGE_SIZE * img_size.max()
    cam_t = cam_crop_to_full(cam, batch["box_center"].float(), batch["box_size"].float(), img_size, focal)
    joints = out["pred_keypoints_3d"].float().clone()
    joints[:, :, 0] = sign[:, None] * joints[:, :, 0]
    points = joints + cam_t[:, None]
    pixels = focal * points[:, :, :2] / points[:, :, 2:3] + img_size[:, None] / 2
    joints, pixels = joints.cpu(), pixels.cpu()
    timer.add("postprocess", t0)
    timer.add("total", start)
    return len(boxes), pixels


def summarize(timer, hands):
    rows = {}
    for key, values in timer.times.items():
        v = np.array(values)
        rows[key] = {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "n": len(v)}
    total = np.array(timer.times["total"])
    rows["fps_mean"] = float(1000 / total.mean())
    rows["fps_median"] = float(1000 / np.median(total))
    rows["hands_per_frame"] = float(np.mean(hands))
    return rows


def main():
    from training.evaluate import Predictor
    frames = load_frames()
    print(f"{len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]}", flush=True)
    predictor = Predictor(0.1, ROOT / "outputs" / "wilor_lora" / "lora_r16" / "best.pt")
    torch.backends.cudnn.benchmark = True
    params = sum(p.numel() for p in predictor.model.parameters())
    backbone = sum(p.numel() for p in predictor.model.backbone.parameters())
    print(f"WiLoR params {params / 1e6:.0f}M (backbone {backbone / 1e6:.0f}M)", flush=True)

    variants = [("fp32", torch.float32, False), ("wilor_fp16+yolo_fp16", torch.float16, True),
                ("wilor_bf16+yolo_fp16", torch.bfloat16, True)]
    stats = subprocess.Popen(["tegrastats", "--interval", "500", "--logfile", str(OUT / "tegrastats.log")])
    results = {"frames": len(frames), "resolution": [frames[0].shape[1], frames[0].shape[0]],
               "params_m": params / 1e6, "backbone_params_m": backbone / 1e6, "variants": {}}
    reference = None
    holder = {}
    make_backbone_hooks(predictor.model, holder)
    try:
        for name, dtype, half in variants:
            torch.cuda.reset_peak_memory_stats()
            timer = Timer()
            holder["timer"] = timer
            for image in frames[:WARMUP]:
                run_frame(predictor, image, timer, dtype, half)
            timer.times = {}
            hands, pixels = [], []
            phase_start = time.time()
            for image in frames:
                out = run_frame(predictor, image, timer, dtype, half)
                hands.append(out if isinstance(out, int) else out[0])
                pixels.append(None if isinstance(out, int) else out[1])
            row = summarize(timer, hands)
            row["peak_cuda_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            row["wall"] = [phase_start, time.time()]
            if reference is None:
                reference = pixels
            else:
                diffs = [(a - b).norm(dim=-1).mean().item() for a, b in zip(reference, pixels)
                         if a is not None and b is not None and a.shape == b.shape]
                row["mean_2d_diff_vs_fp32_px"] = float(np.mean(diffs))
            results["variants"][name] = row
            print(name, json.dumps({k: (round(v["median"], 1) if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
    finally:
        stats.terminate()
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
