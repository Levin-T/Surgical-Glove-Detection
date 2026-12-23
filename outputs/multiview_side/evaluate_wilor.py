"""WiLoR (LoRA finetune lora_r16) on the boxes the multi-view selection chose, scored exactly like training/evaluate.py
(same frames, same metrics, same .npz format), so the numbers compare 1:1 with outputs/wilor_lora/eval/lora_r16/.

Run from the project folder on the Jetson, after `evaluate_boxes.py run --subjects C --save choices_subjC.pkl`:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD .venv/bin/python outputs/multiview_side/evaluate_wilor.py
    PYTHONPATH=$PWD .venv/bin/python outputs/multiview_side/evaluate_wilor.py report
Writes outputs/multiview_side/eval/<session>.npz and prints the comparison with the single-camera rule.
"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import evaluation.zero_shot as zero_shot  # noqa: E402

OUT = ROOT / "outputs" / "multiview_side"
EVAL = OUT / "eval"
BASELINE = ROOT / "outputs" / "wilor_lora" / "eval" / "lora_r16"
STEP = 3


def run():
    from common.camera import load_cameras
    from training.dataset import crop_rotation
    from training.evaluate import Predictor
    records = pickle.load(open(OUT / "choices_subjC.pkl", "rb"))
    chosen = {(r[0], r[2], r[3], r[4]): r[7] for r in records if r[1] == "multiview" and r[7] is not None}
    predictor = Predictor(0.1, ROOT / "outputs" / "wilor_lora" / "lora_r16" / "best.pt")
    EVAL.mkdir(exist_ok=True)
    for session in sorted({k[0] for k in chosen}):
        if (EVAL / f"{session}.npz").exists():
            continue
        labels = np.load(ROOT / "data" / "labeled" / f"{session}.npz")
        cameras = load_cameras(ROOT / "data" / "raw" / session / "calibration.json")
        rows = np.flatnonzero(labels["frame"] % STEP == 0)
        names = labels["image"][rows]
        n = len(rows)
        result = {"row": rows, "found": np.zeros(n, bool), "error_2d": np.full((n, 21), np.nan, np.float32),
                  "mpjpe": np.full(n, np.nan, np.float32), "pa_mpjpe": np.full(n, np.nan, np.float32),
                  "pred_2d": np.zeros((n, 21, 2), np.float16), "pred_3d": np.zeros((n, 21, 3), np.float16)}
        by_image = {}
        for i, name in enumerate(names):
            by_image.setdefault(str(name), []).append(i)
        for name, indices in by_image.items():
            camera_id = int(name.split("/")[1][3:])
            frame = int(labels["frame"][rows[indices[0]]])
            sides = ["right" if labels["is_right"][rows[i]] else "left" for i in indices]
            keep = [(i, s) for i, s in zip(indices, sides) if (session, frame, camera_id, s) in chosen]
            if not keep:
                continue
            image = cv2.imread(str(ROOT / "data" / "raw" / name))
            boxes = [chosen[(session, frame, camera_id, s)].tolist() for _, s in keep]
            joints, pixels = predictor.predict(image, boxes, [s == "right" for _, s in keep])
            camera = cameras[camera_id]
            for k, (i, _) in enumerate(keep):
                row = rows[i]
                box = boxes[k]
                turn = torch.as_tensor(crop_rotation(camera.K.numpy(), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)),
                                       dtype=torch.float32)
                truth_3d = torch.as_tensor(labels["joints_3d"][row]) @ camera.R.T + camera.t
                pred = (joints[k] - joints[k][0]) @ turn
                truth = truth_3d - truth_3d[0]
                result["found"][i] = True
                result["error_2d"][i] = (pixels[k] - torch.as_tensor(labels["keypoints_2d"][row])).norm(dim=1).numpy()
                result["mpjpe"][i] = (pred - truth).norm(dim=1).mean() * 1000
                result["pa_mpjpe"][i] = (zero_shot.procrustes(pred, truth) - truth).norm(dim=1).mean() * 1000
                result["pred_2d"][i] = pixels[k].numpy()
                result["pred_3d"][i] = pred.numpy()
        np.savez_compressed(EVAL / f"{session}.npz", is_right=labels["is_right"][rows],
                            camera=np.array([int(s.split("/")[1][3:]) for s in names]), frame=labels["frame"][rows],
                            **result)
        print(session, int(result["found"].sum()), "/", n, flush=True)


def report():
    """Single-camera rule (lora_r16 eval) vs multi-view selection, per glove/gesture, plus per-hand changes."""
    records = pickle.load(open(OUT / "choices_subjC.pkl", "rb"))
    kinds = {}
    for r in records:
        if r[5] != "extra":
            kinds[(r[0], r[1], r[6], r[3])] = r[5]  # (session, method, label row, camera)
    lines = [f"{'group':<18}{'method':<11}{'labels':>7}{'found':>8}{'2D mean':>9}{'2D med':>8}{'>100px':>8}"
             f"{'MPJPE':>7}"]
    changes = {}
    totals = {}
    for path in sorted(EVAL.glob("*.npz")):
        _, _, glove, gesture = path.stem.split("_")
        new, old = np.load(path), np.load(BASELINE / path.name)
        assert (new["row"] == old["row"]).all()
        for method, d in (("baseline", old), ("multiview", new)):
            for key in (glove, f"{glove} {gesture}"):
                t = totals.setdefault((key, method), {"n": 0, "err": [], "mpjpe": []})
                t["n"] += len(d["found"])
                t["err"].append(np.nanmean(d["error_2d"][d["found"]], 1))
                t["mpjpe"].append(d["mpjpe"][d["found"]])
        e_old = np.nanmean(old["error_2d"], 1)
        e_new = np.nanmean(new["error_2d"], 1)
        for i in range(len(new["row"])):
            before = "missing" if not old["found"][i] else (">100" if e_old[i] > 100 else "ok")
            after = "missing" if not new["found"][i] else (">100" if e_new[i] > 100 else "ok")
            kind = kinds.get((path.stem, "baseline", int(new["row"][i]), int(new["camera"][i])), "?")
            changes.setdefault((glove, before, after, kind), []).append(
                (e_old[i], e_new[i]) if old["found"][i] and new["found"][i] else None)
    for (key, method), t in sorted(totals.items()):
        err, mpjpe = np.concatenate(t["err"]), np.concatenate(t["mpjpe"])
        lines.append(f"{key:<18}{method:<11}{t['n']:>7}{100 * len(err) / t['n']:>7.1f}%{err.mean():>9.2f}"
                     f"{np.median(err):>8.2f}{(err > 100).sum():>8}{np.nanmean(mpjpe):>7.1f}")
    lines.append("")
    lines.append("per labeled hand: before -> after (baseline box kind), count, and for hands found both times the "
                 "share that got worse by > 5 px and the mean change")
    for (glove, before, after, kind), v in sorted(changes.items()):
        both = np.array([x for x in v if x is not None])
        extra = ""
        if len(both):
            diff = both[:, 1] - both[:, 0]
            extra = f"  worse>5px {int((diff > 5).sum()):>4}  better>5px {int((diff < -5).sum()):>4}  mean {diff.mean():+.2f}"
        lines.append(f"{glove:<7}{before:>8} -> {after:<8}{kind:<8}{len(v):>6}{extra}")
    text = "\n".join(lines)
    print(text)
    (OUT / "wilor_report.txt").write_text(text + "\n")


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else run()
