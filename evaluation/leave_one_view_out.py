"""Leave-one-view-out check of the labels (RQ2): fits each hand with only 2 of the 3 cameras and measures how well
the fit lands in the camera that was left out. Uses a random sample of frames per session, with a time limit.

Run from the project folder on the Jetson:
    PYTHONPATH=$PWD python -m evaluation.leave_one_view_out run --until 00:45
    PYTHONPATH=$PWD python -m evaluation.leave_one_view_out report
Nothing in data/labeled is touched: results go to outputs/leave_one_view_out/.
"""
import argparse
import datetime
import time
from pathlib import Path

import numpy as np
import torch

from labeling.run import LabelingPipeline, SIDES

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "leave_one_view_out"
MAX_ERROR = 10.0  # same limit as the label export: only fits that would have become labels count


class LeaveOneViewOut:
    """Runs the labeling pipeline's keypoints and fit on one session, once with all cameras, then once per left-out camera."""

    def __init__(self, session, subject, seed=0):
        self.pipeline = LabelingPipeline(session, subject)
        self.session = session
        self.seed = seed

    def fit(self, side, points, weights):
        """A fresh fit (no previous frame) of one hand, or None if too little of the hand is seen to place it."""
        start, _ = self.pipeline.start(side, points, weights)
        if start is None:
            return None
        return self.pipeline.fitters[side].fit(points, weights, self.pipeline.shape, start)

    def frame(self, frame):
        """Result rows for one frame: (side, left-out camera, error in that camera, error of the all-camera fit there,
        distance between the 3D joints of the two fits in mm, error of the all-camera fit over all cameras)."""
        pipeline = self.pipeline
        pipeline.last_box = {}  # frames are not consecutive: no boxes carried over from another frame
        points, weights = pipeline.keypoints_2d(frame)
        rows = []
        for side in SIDES:
            seen = [c for c in range(len(pipeline.cameras)) if weights[side][c].sum() > 0]
            if len(seen) < 3:
                continue
            full = self.fit(side, points[side], weights[side])
            if full is None:
                continue
            for c in seen:
                reduced = weights[side].clone()
                reduced[c] = 0
                fit = self.fit(side, points[side], reduced)
                if fit is None:
                    continue
                valid = weights[side][c] > 0
                projected = pipeline.cameras[c].project(fit["joints"])
                held_out = (projected - points[side][c]).norm(dim=1)[valid].mean()
                difference = (fit["joints"] - full["joints"]).norm(dim=1).mean() * 1000
                rows.append((side == "right", c, float(held_out), float(full["errors"][c]), float(difference),
                             float(full["errors"].nanmean())))
        return rows

    def run(self, seconds):
        """Frames in random order until the time is up. Saves one .npz with a row per (hand, left-out camera)."""
        frames = np.random.RandomState(self.seed).permutation(self.pipeline.num_frames())
        start = time.time()
        rows, used = [], 0
        for frame in frames:
            if time.time() - start > seconds:
                break
            rows += [(int(frame),) + row for row in self.frame(int(frame))]
            used += 1
        names = ["frame", "is_right", "camera", "held_out_error", "in_sample_error", "difference_3d", "full_error"]
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUTPUT / f"{self.session}.npz", frames_tried=used, **{n: np.array(c) for n, c in zip(names, zip(*rows))})
        return used, len(rows)


def seconds_until(clock):
    """Seconds from now until the next HH:MM on the local clock."""
    hour, minute = map(int, clock.split(":"))
    now = datetime.datetime.now()
    end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if end <= now:
        end += datetime.timedelta(days=1)
    return (end - now).total_seconds()


def run(until):
    """Gives every session an equal share of the time that is left until the deadline."""
    end = time.time() + seconds_until(until)
    labels = sorted(Path(ROOT / "data" / "labeled").glob("2026-11-02_subj*.npz"))
    todo = [p for p in labels if not (OUTPUT / p.name).exists()]  # finished sessions are skipped, so the run can be resumed
    for i, path in enumerate(todo):
        seconds = (end - time.time()) / (len(todo) - i) - 60  # a minute for loading the models
        if seconds < 30:
            break
        subject = path.stem.split("_")[1]
        used, rows = LeaveOneViewOut(path.stem, subject).run(seconds)
        print(f"{time.strftime('%H:%M:%S')} {path.stem}: {used} frames, {rows} fits", flush=True)


def report():
    groups = {}
    for path in sorted(OUTPUT.glob("*.npz")):
        _, subject, glove, gesture = path.stem.split("_")
        data = np.load(path)
        if "frame" not in data.files:
            continue
        keep = data["full_error"] < MAX_ERROR
        columns = np.stack([data[n][keep] for n in ("held_out_error", "in_sample_error", "difference_3d")], axis=1)
        for key in (("all", "all"), ("glove", glove), ("subject", subject), ("gesture", gesture), ("glove+subject", f"{glove} {subject}")):
            groups.setdefault(key, []).append(columns)
    print(f"{'':<14} {'fits':>6} {'held-out mean':>13} {'median':>7} {'in-sample':>10} {'3D diff mm':>10}  (px unless noted)")
    for kind in ("all", "glove", "subject", "gesture", "glove+subject"):
        print(f"--- {kind}")
        for key in sorted(k for k in groups if k[0] == kind):
            c = np.concatenate(groups[key])
            c = c[~np.isnan(c).any(1)]
            print(f"{key[1]:<14} {len(c):>6} {c[:, 0].mean():>13.1f} {np.median(c[:, 0]):>7.1f} {c[:, 1].mean():>10.1f} {c[:, 2].mean():>10.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--until", default="00:45", help="local time (HH:MM) by which all sessions must be done")
    args = parser.parse_args()
    run(args.until) if args.command == "run" else report()
