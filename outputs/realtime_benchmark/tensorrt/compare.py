"""Keypoint deviation (px) of each variant against PyTorch FP16 and FP32, from results/<variant>_pixels.npy.

Only frames where both runs found the same number of hands are compared (the YOLO engine can change detections);
the mean is over hands and the 21 joints, plus median, p95 and max per hand.
"""
import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def load(name):
    return np.load(RESULTS / f"{name}_pixels.npy", allow_pickle=True)


def compare(a, b):
    per_hand, skipped = [], 0
    for x, y in zip(a, b):
        if x is None and y is None:
            continue
        if x is None or y is None or x.shape != y.shape:
            skipped += 1
            continue
        per_hand.extend(np.linalg.norm(x - y, axis=-1).mean(axis=1).tolist())
    v = np.array(per_hand)
    return {"mean_px": float(v.mean()), "median_px": float(np.median(v)), "p95_px": float(np.percentile(v, 95)),
            "max_px": float(v.max()), "hands": len(v), "frames_skipped": skipped}


def main():
    variants = sys.argv[1:] or ["torch_fp16", "trt_backbone", "trt_full", "trt_full_yolo"]
    out = {}
    for ref in ["torch_fp32", "torch_fp16"]:
        for v in variants:
            if v != ref and (RESULTS / f"{v}_pixels.npy").exists():
                out[f"{v}_vs_{ref}"] = compare(load(ref), load(v))
                print(f"{v} vs {ref}", json.dumps({k: round(x, 3) for k, x in out[f'{v}_vs_{ref}'].items()}))
    (RESULTS / "accuracy.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
