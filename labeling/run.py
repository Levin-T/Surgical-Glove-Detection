import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from common.camera import load_cameras
from common.mano import Hand
from labeling.detector import HandDetector, overlap
from labeling.export import LabelExporter
from labeling.fit import HandFitter
from labeling.initialize import HandInitializer
from labeling.keypoints import KeypointDetector
from labeling.triangulate import Triangulator

ROOT = Path(__file__).resolve().parent.parent  # the project folder
MODELS = ROOT / "models"
SIDES = ("left", "right")


class LabelingPipeline:
    """Runs all labeling steps over one recorded session and saves its labels."""

    def __init__(self, session, subject, max_missed_frames=5):
        self.session = session
        self.subject = subject
        self.folder = ROOT / "data" / "raw" / session
        self.cameras = load_cameras(self.folder / "calibration.json")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector = HandDetector(str(MODELS / "detector.pt"), device=device)
        # RTMPose stays on the CPU: this onnxruntime has no CUDAExecutionProvider (needs onnxruntime-gpu)
        self.keypoints = KeypointDetector()
        self.triangulator = Triangulator(self.cameras)
        hands = {side: Hand(str(MODELS), side) for side in SIDES}
        self.initializers = {side: HandInitializer(hands[side]) for side in SIDES}
        self.fitters = {side: HandFitter(hands[side], self.cameras) for side in SIDES}
        self.exporter = LabelExporter(session, self.cameras)
        self.shape = torch.zeros(10)  # average hand shape until we fit one per subject
        self.max_missed_frames = max_missed_frames
        self.last_box = {}  # (camera, side) -> [box, frames since it was last detected]
        self.previous = {side: None for side in SIDES}  # last frame's fit for each hand
        self.swaps = []  # (frame, cameras) where left and right were exchanged
        self.frame = None

    def num_frames(self):
        return len(list((self.folder / "cam0" / "color").glob("*.png")))

    def image(self, camera, frame):
        return cv2.imread(str(self.folder / f"cam{camera}" / "color" / f"{frame:06d}.png"))

    def box(self, camera, side, found):
        """This frame's box for a hand, or the last one if it was missed only briefly."""
        if side in found:
            self.last_box[camera, side] = [found[side]["box"], 0]
        elif (camera, side) in self.last_box and self.last_box[camera, side][1] < self.max_missed_frames:
            self.last_box[camera, side][1] += 1
        else:
            return None
        return self.last_box[camera, side][0]

    def keypoints_2d(self, frame):
        """Steps 1 and 2 for all cameras: 2D keypoints and weights for each hand."""
        V = len(self.cameras)
        points = {side: torch.zeros(V, 21, 2) for side in SIDES}
        weights = {side: torch.zeros(V, 21) for side in SIDES}
        for camera in range(V):
            image = self.image(camera, frame)
            found = self.detector.detect(image)
            for side, other in (("left", "right"), ("right", "left")):
                old = self.last_box.get((camera, side))
                if side not in found and other in found and old is not None and overlap(old[0], found[other]["box"]) > 0.5:
                    del self.last_box[camera, side]  # YOLO now sees that hand as the other side: don't put both sides on it
            for side in SIDES:
                box = self.box(camera, side, found)
                if box is None:
                    continue
                keypoints, confidences = self.keypoints.predict(image, box)
                points[side][camera] = torch.as_tensor(keypoints)
                weights[side][camera] = torch.as_tensor(confidences)
        return self.fix_sides(points, weights)

    def consistency(self, points, weights):
        """How well the left and the right hand each triangulate: sum of their mean reprojection errors."""
        total = 0.0
        for side in SIDES:
            views = int((weights[side].sum(1) > 0).sum())
            if views == 1:
                total = total + 100.0  # a hand in one camera can't be checked: count it as a bad match
                continue
            joints_3d = self.triangulator.triangulate(points[side], weights[side])
            total = total + float(self.triangulator.error(joints_3d, points[side], weights[side]))
        return total

    def swap(self, points, weights, cameras):
        """Copies of points and weights with left and right exchanged in the given cameras."""
        points = {side: points[side].clone() for side in SIDES}
        weights = {side: weights[side].clone() for side in SIDES}
        for camera in cameras:
            for tensors in (points, weights):
                tensors["left"][camera], tensors["right"][camera] = tensors["right"][camera].clone(), tensors["left"][camera].clone()
        return points, weights

    def fix_sides(self, points, weights, margin=0.7):
        """YOLO sometimes calls the left hand right in one camera. Tries swapping the sides in a minority
        of the cameras that see a hand and keeps the combination where the hands triangulate best.
        Swaps only if that is clearly better than keeping YOLO's sides."""
        both = [camera for camera in range(len(self.cameras))
                if any(weights[side][camera].sum() > 0 for side in SIDES)]  # cameras that see a hand
        if len(both) < 3:
            return points, weights  # with two cameras either one could be the wrong one
        keep_error = self.consistency(points, weights)
        best, best_error = [], keep_error
        for flags in itertools.product([False, True], repeat=len(both)):
            swapped = [camera for camera, flag in zip(both, flags) if flag]
            if not swapped or 2 * len(swapped) >= len(both):
                continue  # swapping most cameras gives the same split of the points with the sides flipped: the majority decides
            error = self.consistency(*self.swap(points, weights, swapped))
            if error < best_error:
                best, best_error = swapped, error
        if not best or best_error >= margin * keep_error:
            return points, weights
        self.swaps.append((self.frame, best))
        for camera in best:  # the boxes carried over to the next frames swap too
            left, right = self.last_box.pop((camera, "left"), None), self.last_box.pop((camera, "right"), None)
            if right is not None:
                self.last_box[camera, "left"] = right
            if left is not None:
                self.last_box[camera, "right"] = left
        return self.swap(points, weights, best)

    def start(self, side, points, weights):
        """Where the fit starts: last frame's result, or a fresh placement (step 3)."""
        if self.previous[side] is not None:
            return self.previous[side], self.previous[side]["joints"]
        joints_3d = self.triangulator.triangulate(points, weights)
        placed = self.initializers[side].initialize(joints_3d, self.shape)
        if placed is None:
            return None, None
        rotation, translation = placed
        return {"pose": torch.zeros(45), "rotation": rotation, "translation": translation}, None

    def run_frame(self, frame):
        self.frame = frame
        points, weights = self.keypoints_2d(frame)
        for side in SIDES:
            start, previous_joints = self.start(side, points[side], weights[side])
            if start is None:  # not enough of the hand seen to place it
                self.exporter.drop(frame, side, -1, "no_start")
                self.previous[side] = None
                continue
            fit = self.fitters[side].fit(points[side], weights[side], self.shape, start, previous_joints)  # step 4
            self.exporter.add(frame, side, fit)                                                            # steps 5, 6
            good = fit["errors"].nanmean() < self.exporter.max_error
            self.previous[side] = fit if good else None  # a bad fit is not used as the next start

    def run(self):
        previous_image = None
        duplicates = 0
        for frame in range(self.num_frames()):
            image = self.image(0, frame)
            if previous_image is not None and np.array_equal(image, previous_image):
                duplicates += 1  # the recorder saved the same frame set again: label it only once
                continue
            previous_image = image
            self.run_frame(frame)
        print(f"skipped {duplicates} duplicate frames")
        print(f"swapped left and right in {len(self.swaps)} frames")
        output = ROOT / "data" / "labeled" / f"{self.session}.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        self.exporter.save(output, self.shape, self.subject)
        return output


if __name__ == "__main__":
    # python -m labeling.run <session> <subject>
    print("saved", LabelingPipeline(sys.argv[1], sys.argv[2]).run())
