"""Training samples for WiLoR from our labels: one crop per labeled hand, in the format WiLoR's own loss expects."""
from pathlib import Path

import numpy as np
import torch

from scipy.spatial.transform import Rotation

from common.camera import load_cameras

ROOT = Path(__file__).resolve().parent.parent
SUBJECT_FILES = "2026-11-02_subj*.npz"


def crop_rotation(K, center):
    """Rotation from the real camera into a virtual camera that looks straight through the crop center.
    WiLoR sees only the crop and assumes it lies on the optical axis, so its 3D output lives in this frame:
    labels must be turned into it for training, and predictions turned back for evaluation in the camera frame."""
    ray = np.linalg.solve(np.asarray(K, np.float64), np.array([center[0], center[1], 1.0]))
    ray /= np.linalg.norm(ray)
    axis = np.cross(ray, [0.0, 0.0, 1.0])
    angle = np.arccos(np.clip(ray[2], -1.0, 1.0))
    if np.linalg.norm(axis) < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix()


def split_sessions(config):
    """Returns (train, val, test) lists of label files. Test = the held-out subjects, never seen in training."""
    data = config["data"]
    train, val, test = [], [], []
    for path in sorted((ROOT / data["labels"]).glob(SUBJECT_FILES)):
        subject = path.stem.split("_")[1]
        if subject in config["eval"]["test_subjects"]:
            test.append(path)
        elif path.stem in data["val_sessions"]:
            val.append(path)
        elif subject in data["train_subjects"]:
            train.append(path)
    return train, val, test


class GloveHandDataset(torch.utils.data.Dataset):
    """All labeled hands of some sessions (every step-th frame). Left hands are mirrored by WiLoR's get_example."""

    def __init__(self, label_files, step, model_cfg, config, train):
        self.cfg = model_cfg
        self.train = train
        self.box_padding = config["data"]["box_padding"]
        self.rescale = config["data"]["rescale"]
        self.images, self.is_right, self.keypoints_2d, self.joints_3d = [], [], [], []
        self.global_orient, self.hand_pose, self.betas = [], [], []
        for path in label_files:
            labels = np.load(path)
            cameras = load_cameras(ROOT / "data" / "raw" / path.stem / "calibration.json")
            rows = np.flatnonzero(labels["frame"] % step == 0)
            for row in rows:
                name = str(labels["image"][row])
                camera = cameras[int(name.split("/")[1][3:])]
                keypoints = labels["keypoints_2d"][row]
                turn = crop_rotation(camera.K.numpy(), (keypoints.min(0) + keypoints.max(0)) / 2)
                joints = labels["joints_3d"][row] @ camera.R.numpy().T + camera.t.numpy()  # world -> this camera
                orient = Rotation.from_matrix(turn) * Rotation.from_rotvec(labels["global_orient"][row])
                self.images.append(name)
                self.is_right.append(bool(labels["is_right"][row]))
                self.keypoints_2d.append(keypoints)
                self.joints_3d.append(joints @ turn.T)  # -> the crop's virtual camera
                self.global_orient.append(orient.as_rotvec())
                self.hand_pose.append(labels["hand_pose"][row])
                self.betas.append(labels["shape"])
        self.keypoints_2d = np.array(self.keypoints_2d, np.float32)
        self.joints_3d = np.array(self.joints_3d, np.float32)
        self.global_orient = np.array(self.global_orient, np.float32)
        self.hand_pose = np.array(self.hand_pose, np.float32)
        self.betas = np.array(self.betas, np.float32)

    def __len__(self):
        return len(self.images)

    def box(self, keypoints):
        """Center and side length of the square crop, as WiLoR's demo would cut it around a detector box."""
        from wilor.datasets.utils import expand_to_aspect_ratio
        low, high = keypoints.min(0), keypoints.max(0)
        center = (low + high) / 2
        size = self.rescale * self.box_padding * np.maximum(high - low, 8.0)
        size = expand_to_aspect_ratio(size, target_aspect_ratio=self.cfg.MODEL.BBOX_SHAPE).max()
        return center, size

    def __getitem__(self, i):
        from wilor.datasets.utils import get_example
        cfg = self.cfg
        center, size = self.box(self.keypoints_2d[i])
        keypoints_2d = np.concatenate([self.keypoints_2d[i], np.ones((21, 1), np.float32)], 1)
        keypoints_3d = np.concatenate([self.joints_3d[i], np.ones((21, 1), np.float32)], 1)
        mano = {"global_orient": self.global_orient[i].copy(), "hand_pose": self.hand_pose[i].copy(), "betas": self.betas[i].copy()}
        has_mano = {k: np.array(1.0, np.float32) for k in mano}
        image, keypoints_2d, keypoints_3d, mano, has_mano, image_size = get_example(
            str(ROOT / "data" / "raw" / self.images[i]), center[0], center[1], size, size,
            keypoints_2d, keypoints_3d, mano, has_mano, list(range(21)),
            cfg.MODEL.IMAGE_SIZE, cfg.MODEL.IMAGE_SIZE,
            255.0 * np.array(cfg.MODEL.IMAGE_MEAN), 255.0 * np.array(cfg.MODEL.IMAGE_STD),
            self.train, self.is_right[i], cfg.DATASETS.CONFIG)
        return {"img": image.astype(np.float32), "keypoints_2d": keypoints_2d.astype(np.float32),
                "keypoints_3d": keypoints_3d.astype(np.float32), "mano_params": mano, "has_mano_params": has_mano,
                "mano_params_is_axis_angle": {"global_orient": True, "hand_pose": True, "betas": False},
                "box_size": np.float32(size), "right": np.float32(self.is_right[i]), "index": i}
