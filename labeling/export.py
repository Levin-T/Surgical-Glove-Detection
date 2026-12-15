import numpy as np
from scipy.spatial.transform import Rotation


class LabelExporter:
    """Steps 5 and 6: keeps the good fits and stores one label per camera image."""

    def __init__(self, session, cameras, max_error=10.0, min_views=2):
        self.session = session
        self.cameras = cameras
        self.max_error = max_error
        self.min_views = min_views
        self.rows = {"image": [], "is_right": [], "hand_pose": [], "global_orient": [], "keypoints_2d": [],
                     "frame": [], "error": [], "joints_3d": []}
        self.dropped = []  # (frame, side, camera or -1 for all cameras, reason) for every label we didn't keep

    def drop(self, frame, side, camera, reason):
        self.dropped.append((frame, side, camera, reason))

    def add(self, frame, side, fit):
        """fit: the HandFitter's result for one hand in one frame."""
        errors = fit["errors"]
        seen = ~errors.isnan()
        if seen.sum() < self.min_views:  # step 5: too few cameras saw this hand
            self.drop(frame, side, -1, "few_views")
            return
        hand_rotation = Rotation.from_rotvec(fit["rotation"].numpy())
        for k, camera in enumerate(self.cameras):
            if not seen[k]:
                self.drop(frame, side, k, "not_seen")
                continue
            if errors[k] > self.max_error:  # step 5: the fit doesn't match this image
                self.drop(frame, side, k, "error")
                continue
            orient = Rotation.from_matrix(camera.R.numpy()) * hand_rotation
            self.rows["image"].append(f"{self.session}/cam{k}/color/{frame:06d}.png")
            self.rows["is_right"].append(side == "right")
            self.rows["hand_pose"].append(fit["pose"].numpy())
            self.rows["global_orient"].append(orient.as_rotvec())
            self.rows["keypoints_2d"].append(camera.project(fit["joints"]).numpy())
            self.rows["frame"].append(frame)
            self.rows["error"].append(float(errors[k]))  # mean pixel error in this camera
            self.rows["joints_3d"].append(fit["joints"].numpy())  # world coordinates, meters

    def save(self, path, shape, subject):
        """Writes all kept labels of the session into one .npz file."""
        np.savez(path, **{name: np.array(values) for name, values in self.rows.items()},
                 shape=np.asarray(shape), subject=np.array(subject),
                 dropped=np.array(self.dropped, dtype=[("frame", int), ("side", "U5"), ("camera", int), ("reason", "U10")]))
