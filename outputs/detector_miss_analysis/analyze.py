import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluation.zero_shot import ROOT, OUTPUT, WiLoRPredictor

OUT = ROOT / "outputs" / "detector_miss_analysis"
LABELS = ROOT / "data" / "labeled"


def gt_box(keypoints, pad=0.15):
    x1, y1 = keypoints.min(0)
    x2, y2 = keypoints.max(0)
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h])


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def collect():
    """One row per labeled hand that was evaluated: condition, gt box size and whether zero-shot found it."""
    rows = []
    for path in sorted(OUTPUT.glob("*.npz")):
        _, subject, glove, gesture = path.stem.split("_")
        res = np.load(path)
        labels = np.load(LABELS / path.name)
        for i in range(len(res["found"])):
            r = int(res["row"][i])
            kp = labels["keypoints_2d"][r]
            box = gt_box(kp, 0.0)
            rows.append(dict(session=path.stem, subject=subject, glove=glove, gesture=gesture, i=i, label_row=r,
                             found=bool(res["found"][i]), is_right=bool(res["is_right"][i]), camera=int(res["camera"][i]),
                             frame=int(res["frame"][i]), image=str(labels["image"][r]), kp=kp,
                             size=float(min(box[2] - box[0], box[3] - box[1])),
                             e2d=float(np.nanmean(res["error_2d"][i])) if res["found"][i] else np.nan))
    return rows


def main():
    rows = collect()
    import pickle
    pickle.dump([{k: v for k, v in r.items()} for r in rows], open(OUT / "rows.pkl", "wb"))
    predictor = WiLoRPredictor()
    missed = [r for r in rows if not r["found"]]
    print(len(rows), "rows,", len(missed), "missed", flush=True)
    by_image = {}
    for r in missed:
        by_image.setdefault(r["image"], []).append(r)
    done = 0
    for name, items in by_image.items():
        image = cv2.imread(str(ROOT / "data" / "raw" / name))
        result = predictor.detector(image, conf=0.001, verbose=False)[0]
        boxes = result.boxes.xyxy.tolist()
        confs = result.boxes.conf.tolist()
        sides = ["right" if c == 1 else "left" for c in result.boxes.cls.tolist()]
        for r in items:
            side = "right" if r["is_right"] else "left"
            g = gt_box(r["kp"])
            cands = [(iou(g, b), c, s, b) for b, c, s in zip(boxes, confs, sides)]
            near = [c for c in cands if c[0] >= 0.3]
            r["n_boxes_total"] = len(boxes)
            r["n_boxes_ge03"] = sum(c >= 0.3 for c in confs)
            same = [c for c in near if c[2] == side]
            other = [c for c in near if c[2] != side]
            best_same = max(same, key=lambda c: c[1]) if same else None
            best_other = max(other, key=lambda c: c[1]) if other else None
            r["same_conf"] = best_same[1] if best_same else np.nan
            r["same_iou"] = best_same[0] if best_same else np.nan
            r["other_conf"] = best_other[1] if best_other else np.nan
            r["any_weak"] = max([c[0] for c in cands], default=0.0)
            r["best_same_box"] = best_same[3] if best_same else None
            if best_other is not None and best_other[1] >= 0.3:
                r["cause"] = "wrong side (other class >=0.3)"
            elif best_same is not None:
                r["cause"] = "right side, conf below 0.3"
            elif best_other is not None:
                r["cause"] = "wrong side, conf below 0.3"
            elif r["any_weak"] >= 0.1:
                r["cause"] = "box too small/shifted (IoU 0.1-0.3)"
            else:
                r["cause"] = "no box at all (conf>=0.001)"
        done += len(items)
        if done % 300 < len(items):
            print(done, "/", len(missed), flush=True)
    # rescue test: run WiLoR on weak right-side boxes (sample) and measure the 2D error
    rng = np.random.default_rng(0)
    rescue = [r for r in missed if r["cause"] == "right side, conf below 0.3"]
    rescue = [rescue[j] for j in rng.permutation(len(rescue))[:400]]
    for r in rescue:
        image = cv2.imread(str(ROOT / "data" / "raw" / r["image"]))
        side = "right" if r["is_right"] else "left"
        joints, pixels = predictor.predict(image, [r["best_same_box"]], [side == "right"])
        r["rescue_e2d"] = float(torch.as_tensor(r["kp"]).sub(pixels[0]).norm(dim=1).mean())
    pickle.dump(rows, open(OUT / "rows.pkl", "wb"))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
