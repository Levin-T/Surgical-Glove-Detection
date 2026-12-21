"""Zero-shot baseline: runs the pretrained WiLoR on our labeled sessions and measures it against the labels.

Run from the project folder on the Jetson (WiLoR lives outside the repo):
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD python -m evaluation.zero_shot run --step 3
    PYTHONPATH=$PWD python -m evaluation.zero_shot report
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common.camera import load_cameras

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "zero_shot"
WILOR = Path.home() / "WiLoR"


def procrustes(pred, target):
    """Rotates, scales and shifts pred (21, 3) so it fits target (21, 3) as well as possible (similarity transform)."""
    pred_mean, target_mean = pred.mean(0), target.mean(0)
    pred, target = pred - pred_mean, target - target_mean
    U, S, Vt = torch.linalg.svd(pred.T @ target)
    D = torch.eye(3)
    D[2, 2] = torch.sign(torch.det(U @ Vt))  # no mirroring
    R = U @ D @ Vt
    scale = (S * D.diag()).sum() / (pred ** 2).sum()
    return scale * pred @ R + target_mean


class WiLoRPredictor:
    """The WiLoR demo pipeline for images: YOLO finds the hands, WiLoR predicts MANO for each box."""

    def __init__(self, device="cuda"):
        from wilor.models import load_wilor
        self.device = device
        os.chdir(WILOR)  # WiLoR's config uses paths relative to its own folder
        self.model, self.cfg = load_wilor("./pretrained_models/wilor_final.ckpt", "./pretrained_models/model_config.yaml")
        self.model = self.model.to(device).eval()
        self.detector = YOLO(str(ROOT / "models" / "detector.pt")).to(device)  # same weights as WiLoR's detector.pt

    def detect(self, image, min_confidence=0.3):
        """Returns {side: (box, confidence)} with the most confident box for the left and the right hand."""
        result = self.detector(image, conf=min_confidence, verbose=False)[0]
        hands = {}
        for box, confidence, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
            side = "right" if cls == 1 else "left"
            if side not in hands or confidence > hands[side][1]:
                hands[side] = (box, confidence)
        return hands

    def predict(self, image, boxes, is_right):
        """boxes (N, 4), is_right (N,) bool. Returns joints (N, 21, 3) in the camera frame (meters, as WiLoR sees it)
        and keypoints_2d (N, 21, 2) in image pixels, both for the 21 joints in the order of our labels."""
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.utils.renderer import cam_crop_to_full
        dataset = ViTDetDataset(self.cfg, image, np.array(boxes), np.array(is_right, dtype=np.float32), rescale_factor=2.0)
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)))
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.no_grad():
            out = self.model(batch)
        sign = 2 * batch["right"] - 1  # WiLoR sees left hands mirrored: mirror the output back
        cam = out["pred_cam"].clone()
        cam[:, 1] = sign * cam[:, 1]
        img_size = batch["img_size"].float()  # (W, H)
        focal = self.cfg.EXTRA.FOCAL_LENGTH / self.cfg.MODEL.IMAGE_SIZE * img_size.max()
        cam_t = cam_crop_to_full(cam, batch["box_center"].float(), batch["box_size"].float(), img_size, focal)
        joints = out["pred_keypoints_3d"].clone()
        joints[:, :, 0] = sign[:, None] * joints[:, :, 0]
        points = joints + cam_t[:, None]
        pixels = focal * points[:, :, :2] / points[:, :, 2:3] + img_size[:, None] / 2  # WiLoR's own camera: centered, f = 5000 / 256 * image size
        return joints.cpu(), pixels.cpu()


class ZeroShotRun:
    """Compares WiLoR's predictions with the labels of one session and saves the errors."""

    def __init__(self, predictor, step):
        self.predictor = predictor
        self.step = step  # use every step-th frame: neighboring frames look almost the same

    def evaluate(self, label_file):
        labels = np.load(label_file)
        session = Path(label_file).stem
        cameras = load_cameras(ROOT / "data" / "raw" / session / "calibration.json")
        rows = np.flatnonzero(labels["frame"] % self.step == 0)
        names = labels["image"][rows]
        n = len(rows)
        result = {"row": rows, "found": np.zeros(n, bool), "error_2d": np.full((n, 21), np.nan, np.float32),
                  "mpjpe": np.full(n, np.nan, np.float32), "pa_mpjpe": np.full(n, np.nan, np.float32),
                  "pred_2d": np.zeros((n, 21, 2), np.float16), "pred_3d": np.zeros((n, 21, 3), np.float16)}
        by_image = {}
        for i, name in enumerate(names):
            by_image.setdefault(str(name), []).append(i)
        for name, indices in by_image.items():
            image = cv2.imread(str(ROOT / "data" / "raw" / name))
            hands = self.predictor.detect(image)
            indices = [i for i in indices if ("right" if labels["is_right"][rows[i]] else "left") in hands]
            if not indices:
                continue
            sides = ["right" if labels["is_right"][rows[i]] else "left" for i in indices]
            joints, pixels = self.predictor.predict(image, [hands[s][0] for s in sides], [s == "right" for s in sides])
            camera = cameras[int(name.split("/")[1][3:])]
            for k, i in enumerate(indices):
                row = rows[i]
                truth_3d = labels["joints_3d"][row]  # world frame, meters: move it into this camera's frame
                truth_3d = torch.as_tensor(truth_3d) @ camera.R.T + camera.t
                pred = joints[k] - joints[k][0]  # relative to the wrist
                truth = truth_3d - truth_3d[0]
                result["found"][i] = True
                result["error_2d"][i] = (pixels[k] - torch.as_tensor(labels["keypoints_2d"][row])).norm(dim=1).numpy()
                result["mpjpe"][i] = (pred - truth).norm(dim=1).mean() * 1000  # mm
                result["pa_mpjpe"][i] = (procrustes(pred, truth) - truth).norm(dim=1).mean() * 1000
                result["pred_2d"][i] = pixels[k].numpy()
                result["pred_3d"][i] = pred.numpy()
        np.savez_compressed(OUTPUT / f"{session}.npz", is_right=labels["is_right"][rows], camera=np.array([int(s.split("/")[1][3:]) for s in names]),
                            frame=labels["frame"][rows], **result)
        return n, int(result["found"].sum())

    def run(self, label_folder):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for label_file in sorted(Path(label_folder).glob("2026-11-02_subj*.npz")):
            if (OUTPUT / label_file.name).exists():
                continue  # finished in an earlier run
            start = time.time()
            n, found = self.evaluate(label_file)
            print(f"{time.strftime('%H:%M:%S')} {label_file.stem}: {found}/{n} hands found, {time.time() - start:.0f} s", flush=True)


class Report:
    """Averages the saved errors per condition (bare/gloved, subject, gesture)."""

    def __init__(self):
        self.parts = {}  # (kind, value) -> the saved result files that belong to it
        for path in sorted(OUTPUT.glob("*.npz")):
            _, subject, glove, gesture = path.stem.split("_")
            data = np.load(path)
            for key in (("all", "all"), ("glove", glove), ("subject", subject), ("gesture", gesture), ("glove+subject", f"{glove} {subject}")):
                self.parts.setdefault(key, []).append(data)

    def line(self, key):
        parts = self.parts[key]
        total = sum(len(d["found"]) for d in parts)
        found = np.concatenate([d["found"] for d in parts])
        error_2d = np.concatenate([d["error_2d"] for d in parts])[found].mean(1)
        mpjpe = np.concatenate([d["mpjpe"] for d in parts])[found]
        pa = np.concatenate([d["pa_mpjpe"] for d in parts])[found]
        return (f"{key[1]:<14} {total:>7} {100 * found.mean():>6.1f}% {error_2d.mean():>8.1f} {np.median(error_2d):>8.1f} "
                f"{100 * (error_2d < 20).mean():>6.1f}% {mpjpe.mean():>8.1f} {pa.mean():>8.1f}")

    def print(self):
        print(f"{'':<14} {'labels':>7} {'found':>7} {'2D mean':>8} {'2D med':>8} {'<20px':>7} {'MPJPE':>8} {'PA-MPJPE':>8}   (px / mm)")
        for kind in ("all", "glove", "subject", "gesture", "glove+subject"):
            print(f"--- {kind}")
            for key in sorted(k for k in self.parts if k[0] == kind):
                print(self.line(key))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--step", type=int, default=1, help="use every step-th frame")
    parser.add_argument("--labels", default=str(ROOT / "data" / "labeled"))
    args = parser.parse_args()
    if args.command == "run":
        ZeroShotRun(WiLoRPredictor(), args.step).run(args.labels)
    else:
        Report().print()
