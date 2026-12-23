"""Box-level check of the multi-view hand selection (inference/multiview.py) against the labels, without WiLoR.

For every labeled hand (every 3rd frame, like the WiLoR evaluation) the box chosen for its camera and side is sorted
into: correct (on the labeled hand), swap (on the subject's other labeled hand), wrong (elsewhere) or missing.
Boxes chosen for a side that has no label and was not dropped by the labeling count as extra.
The selector runs online over all frames (15 fps), the evaluation only reads every 3rd.

    python outputs/multiview_side/evaluate_boxes.py fit          # workspace, hand size, layout from subjA/subjB
    python outputs/multiview_side/evaluate_boxes.py run --subjects A B [--set key=value ...]
Needs detections.npz (dump_detections.py), data/labeled/*.npz and the sessions' calibration.json
(CALIB, default data/raw).
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inference.multiview import HandSelector, Params, best_per_class, iou, load_views  # noqa: E402

OUT = ROOT / "outputs" / "multiview_side"
LABELS = ROOT / "data" / "labeled"
CALIB = Path(os.environ.get("CALIB", ROOT / "data" / "raw"))
STEP = 3


def label_box(keypoints, pad=0.15):
    x1, y1 = keypoints.min(0)
    x2, y2 = keypoints.max(0)
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h])


def load_detections():
    d = dict(np.load(OUT / "detections.npz"))  # NpzFile would decompress on every access
    by_session = {}
    for s, name in enumerate(d["sessions"]):
        idx = np.flatnonzero(d["session"] == s)
        frames = {}
        for i in idx:
            frames.setdefault(int(d["frame"][i]), [[] for _ in range(3)])[int(d["camera"][i])].append(i)
        n = int(d["frame"][idx].max()) + 1 if len(idx) else 0
        per_frame = []
        for f in range(n):
            cams = frames.get(f, [[] for _ in range(3)])
            per_frame.append([(d["box"][c].reshape(-1, 4), d["conf"][c], d["is_right"][c]) for c in cams])
        by_session[str(name)] = per_frame
    return by_session


def session_labels(name):
    labels = dict(np.load(LABELS / f"{name}.npz"))
    hands = {}
    for r, (image, right) in enumerate(zip(labels["image"], labels["is_right"])):
        camera = int(str(image).split("/")[1][3:])
        hands.setdefault((int(labels["frame"][r]), camera), {})["right" if right else "left"] = r
    dropped = {(int(d["frame"]), int(d["camera"]), str(d["side"])) for d in labels["dropped"]}
    return labels, hands, dropped


def load_fit(name="fit.json"):
    return json.loads((OUT / name).read_text())


def make_selector(name, fit, params):
    views = load_views(CALIB / name / "calibration.json")
    return HandSelector(views, (fit["low"], fit["high"]), params, fit["right_direction"])


def inside(box, label):
    """The label box's center lies in the box (hands seen edge-on have flat label boxes and a low IoU)."""
    cx, cy = (label[0] + label[2]) / 2, (label[1] + label[3]) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def classify(choice, side, own, other):
    """correct: on the labeled hand, swap: on the subject's other labeled hand, wrong: elsewhere."""
    if choice is None:
        return "missing"
    box = choice[0]
    score_own = iou(box, own) if inside(box, own) or iou(box, own) >= 0.3 else 0.0
    score_other = 0.0
    if other is not None and (inside(box, other) or iou(box, other) >= 0.3):
        score_other = iou(box, other)
    if score_own == 0.0 and score_other == 0.0:
        return "wrong"
    return "correct" if score_own >= score_other else "swap"


def evaluate_session(name, frames, fit, params, records):
    labels, hands, dropped = session_labels(name)
    selector = make_selector(name, fit, params)
    for f, dets in enumerate(frames):
        chosen, _ = selector.update(dets)
        if f % STEP:
            continue
        for camera in range(3):
            base = best_per_class(*dets[camera], min_conf=params.min_conf)
            sides = hands.get((f, camera), {})
            boxes = {s: label_box(labels["keypoints_2d"][r]) for s, r in sides.items()}
            for side in ("left", "right"):
                other = "right" if side == "left" else "left"
                for method, pick in (("baseline", base), ("multiview", chosen[camera])):
                    choice = pick.get(side)
                    box = None if choice is None else np.asarray(choice[0], np.float32)
                    if side in sides:
                        kind = classify(choice, side, boxes[side], boxes.get(other))
                        records.append((name, method, f, camera, side, kind, sides[side], box))
                    elif choice is not None and (f, camera, side) not in dropped:
                        records.append((name, method, f, camera, side, "extra", -1, box))


def summarize(records, key=lambda r: r[0].split("_")[2]):
    table = {}
    for r in records:
        table.setdefault((key(r), r[1]), Counter())[r[5]] += 1
    lines = [f"{'group':<22}{'method':<11}{'labels':>7}{'found':>8}{'correct':>9}{'swap':>6}{'wrong':>7}{'extra':>7}"]
    for (group, method), c in sorted(table.items()):
        n = c["correct"] + c["swap"] + c["wrong"] + c["missing"]
        lines.append(f"{group:<22}{method:<11}{n:>7}{100 * (n - c['missing']) / max(n, 1):>7.1f}%"
                     f"{c['correct']:>9}{c['swap']:>6}{c['wrong']:>7}{c['extra']:>7}")
    return "\n".join(lines)


def fit(args):
    """Work volume, typical box size and left->right direction from the labels of the tuning subjects."""
    detections = load_detections()
    centers, sizes, right_minus_left = [], [], []
    for name in sorted(detections):
        if name.split("_")[1][-1] not in args.subjects:
            continue
        labels, hands, _ = session_labels(name)
        views = load_views(CALIB / name / "calibration.json")
        joints = labels["joints_3d"]
        centers.append(joints.mean(1))
        by_frame = {}
        for r, right in enumerate(labels["is_right"]):
            by_frame.setdefault(int(labels["frame"][r]), {})["right" if right else "left"] = joints[r].mean(0)
        right_minus_left += [s["right"] - s["left"] for s in by_frame.values() if len(s) == 2]
        for (f, camera), sides in hands.items():
            if f % STEP:
                continue
            boxes, conf, is_right = detections[name][f][camera]
            for side, r in sides.items():
                own = label_box(labels["keypoints_2d"][r])
                hits = [b for b in boxes if iou(b, own) >= 0.5]
                if hits:
                    b = max(hits, key=lambda b: iou(b, own))
                    depth = views[camera].depth(joints[r].mean(0))[0]
                    sizes.append(np.sqrt((b[2] - b[0]) * (b[3] - b[1])) * depth / views[camera].focal)
    centers = np.concatenate(centers)
    low = np.percentile(centers, args.pct, 0) - args.margin
    high = np.percentile(centers, 100 - args.pct, 0) + args.margin
    direction = np.mean(right_minus_left, 0)
    result = dict(subjects=args.subjects, margin=args.margin, pct=args.pct, low=low.tolist(), high=high.tolist(),
                  hand_size=float(np.median(sizes)), right_direction=(direction / np.linalg.norm(direction)).tolist(),
                  right_minus_left_mean_m=float(np.linalg.norm(direction)))
    (OUT / args.fit).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def run(args):
    fit_ = load_fit(args.fit)
    params = Params(hand_size=fit_["hand_size"])
    for item in args.set or []:
        key, value = item.split("=")
        setattr(params, key, type(getattr(params, key))(value) if not isinstance(getattr(params, key), bool)
                else value.lower() in ("1", "true", "yes"))
    detections = load_detections()
    records = []
    for name in sorted(detections):
        if name.split("_")[1][-1] in args.subjects and (LABELS / f"{name}.npz").exists():
            evaluate_session(name, detections[name], fit_, params, records)
    print(params)
    print(summarize(records))
    print(summarize(records, key=lambda r: f"{r[0].split('_')[2]} cam{r[3]}"))
    if args.save:  # chosen boxes for evaluate_wilor.py
        with open(OUT / args.save, "wb") as f:
            pickle.dump(records, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fit", "run"])
    parser.add_argument("--subjects", nargs="+", default=["A", "B"])
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--pct", type=float, default=0.0, help="work volume: this percentile of the hand centers")
    parser.add_argument("--fit", default="fit.json")
    parser.add_argument("--set", nargs="*")
    parser.add_argument("--save")
    args = parser.parse_args()
    fit(args) if args.command == "fit" else run(args)
