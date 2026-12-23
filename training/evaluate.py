"""Test-subject comparison: pretrained WiLoR vs the LoRA finetune, with the full pipeline (detector + WiLoR).
Both use the same detector threshold and the same frames, so the numbers are comparable.

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD .venv/bin/python -m training.evaluate run --model baseline
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD .venv/bin/python -m training.evaluate run --model lora_r16
    PYTHONPATH=$PWD .venv/bin/python -m training.evaluate report --model baseline
Results go to outputs/wilor_lora/eval/<model>/ (one .npz per test session, same format as evaluation/zero_shot.py).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import evaluation.zero_shot as zero_shot
from common.camera import load_cameras
from training.dataset import crop_rotation, split_sessions
from training.train import load_config

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "outputs" / "wilor_lora"


class Predictor(zero_shot.WiLoRPredictor):
    """The zero-shot pipeline with a configurable detector threshold and, optionally, the finetuned weights."""

    def __init__(self, min_confidence, finetune=None):
        super().__init__()
        self.min_confidence = min_confidence
        if finetune is not None:
            from training.lora import load_finetune
            self.model = load_finetune(self.model.cpu(), finetune).to(self.device).eval()

    def detect(self, image, min_confidence=None):
        return super().detect(image, self.min_confidence)


class TestRun(zero_shot.ZeroShotRun):
    """ZeroShotRun.evaluate, with one change: WiLoR's 3D output is turned from the crop's virtual camera back into the
    real camera before it is compared with the labels (see crop_rotation). Without it, every hand away from the image
    center carries a rotation error that has nothing to do with the hand pose."""

    def evaluate(self, label_file):
        labels = np.load(label_file)
        session = Path(label_file).stem
        cameras = load_cameras(zero_shot.ROOT / "data" / "raw" / session / "calibration.json")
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
            image = cv2.imread(str(zero_shot.ROOT / "data" / "raw" / name))
            hands = self.predictor.detect(image)
            indices = [i for i in indices if ("right" if labels["is_right"][rows[i]] else "left") in hands]
            if not indices:
                continue
            sides = ["right" if labels["is_right"][rows[i]] else "left" for i in indices]
            boxes = [hands[s][0] for s in sides]
            joints, pixels = self.predictor.predict(image, boxes, [s == "right" for s in sides])
            camera = cameras[int(name.split("/")[1][3:])]
            for k, i in enumerate(indices):
                row = rows[i]
                box = boxes[k]
                turn = torch.as_tensor(crop_rotation(camera.K.numpy(), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)), dtype=torch.float32)
                truth_3d = torch.as_tensor(labels["joints_3d"][row]) @ camera.R.T + camera.t
                pred = (joints[k] - joints[k][0]) @ turn  # crop frame -> camera frame, relative to the wrist
                truth = truth_3d - truth_3d[0]
                result["found"][i] = True
                result["error_2d"][i] = (pixels[k] - torch.as_tensor(labels["keypoints_2d"][row])).norm(dim=1).numpy()
                result["mpjpe"][i] = (pred - truth).norm(dim=1).mean() * 1000
                result["pa_mpjpe"][i] = (zero_shot.procrustes(pred, truth) - truth).norm(dim=1).mean() * 1000
                result["pred_2d"][i] = pixels[k].numpy()
                result["pred_3d"][i] = pred.numpy()
        np.savez_compressed(zero_shot.OUTPUT / f"{session}.npz", is_right=labels["is_right"][rows],
                            camera=np.array([int(s.split("/")[1][3:]) for s in names]), frame=labels["frame"][rows], **result)
        return n, int(result["found"].sum())


def run(args):
    config = load_config(args.config)
    _, _, test_files = split_sessions(config)
    finetune = None if args.model == "baseline" else OUTPUT / args.model / args.checkpoint
    zero_shot.OUTPUT = OUTPUT / "eval" / args.model  # ZeroShotRun and Report write and read here
    zero_shot.OUTPUT.mkdir(parents=True, exist_ok=True)
    evaluation = TestRun(Predictor(config["eval"]["min_confidence"], finetune), config["eval"]["step"])
    for path in test_files:
        if (zero_shot.OUTPUT / path.name).exists():
            continue  # finished in an earlier run
        start = time.time()
        n, found = evaluation.evaluate(path)
        print(f"{time.strftime('%H:%M:%S')} {path.stem}: {found}/{n} hands found, {time.time() - start:.0f} s", flush=True)


def report(args):
    zero_shot.OUTPUT = OUTPUT / "eval" / args.model
    zero_shot.Report().print()
    over = {}
    for path in sorted(zero_shot.OUTPUT.glob("*.npz")):
        _, _, glove, gesture = path.stem.split("_")
        data = np.load(path)
        error = data["error_2d"][data["found"]].mean(1)
        for key in (glove, f"{glove} {gesture}"):
            over.setdefault(key, []).append(error)
    print("--- share of found hands with > 100 px mean 2D error")
    for key in sorted(over):
        error = np.concatenate(over[key])
        print(f"{key:<20} {len(error):>7} {100 * (error > 100).mean():>6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--model", default="baseline", help="baseline, or a run name under outputs/wilor_lora/")
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--config", default=str(ROOT / "configs" / "training.yaml"))
    args = parser.parse_args()
    run(args) if args.command == "run" else report(args)
