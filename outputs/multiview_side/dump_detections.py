"""Runs the hand detector once on every frame of every camera of the labeled sessions and keeps all boxes with
confidence >= 0.05 (both classes, no per-class choice). The multi-view logic is then tuned and evaluated on these
boxes without the GPU.

Run from the project folder on the Jetson:
    PYTHONPATH=$PWD .venv/bin/python outputs/multiview_side/dump_detections.py
Writes outputs/multiview_side/detections.npz: per box session, frame, camera, x1, y1, x2, y2, conf, is_right.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "multiview_side"


def main():
    detector = YOLO(str(ROOT / "models" / "detector.pt")).to("cuda")  # same call as evaluation/zero_shot.py
    sessions, rows = [], []
    for s, folder in enumerate(sorted((ROOT / "data" / "raw").glob("2026-11-02_subj*"))):
        sessions.append(folder.name)
        n = len(list((folder / "cam0" / "color").glob("*.png")))
        for frame in range(n):
            for camera in range(3):
                image = cv2.imread(str(folder / f"cam{camera}" / "color" / f"{frame:06d}.png"))
                result = detector(image, conf=0.05, verbose=False)[0]
                for box, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                          result.boxes.cls.tolist()):
                    rows.append((s, frame, camera, *box, conf, cls))
        print(folder.name, len(rows), flush=True)
    rows = np.array(rows, np.float64)
    np.savez_compressed(OUT / "detections.npz", sessions=np.array(sessions), session=rows[:, 0].astype(np.int16),
                        frame=rows[:, 1].astype(np.int16), camera=rows[:, 2].astype(np.int8),
                        box=rows[:, 3:7].astype(np.float32), conf=rows[:, 7].astype(np.float32),
                        is_right=rows[:, 8] == 1)


if __name__ == "__main__":
    sys.exit(main())
