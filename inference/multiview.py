"""Multi-view hand selection for the live rig: decides which detector box is which hand, across all cameras at once.

The single-camera pipeline takes the most confident box per detector class ("left" / "right") in every image. That
fails in two ways (outputs/detector_outlier_analysis/report.md): the detector swaps left and right in the side view,
and it boxes hands of people in the background. Here the class only votes, and geometry decides:

1. Per camera, boxes of both classes that overlap are merged into one candidate with a left and a right score.
2. Candidates of different cameras whose viewing rays meet are one 3D hand (triangulated box centers).
   A candidate seen by one camera only gets its depth from its box size.
3. Hands outside the work volume (the table in front of the subject) are dropped.
4. Each 3D hand is linked to the hands of the previous frames (a track). Its side is the sum of the class votes of
   all cameras, accumulated over the track's past frames, and two hands may not have the same side.

Only the current and past frames are used, so this runs online. Pure numpy, no GPU: it costs well under a
millisecond per frame set and fits between the detector and WiLoR in the fast pipeline.
"""
import itertools
import json
from dataclasses import dataclass

import numpy as np

SIDES = ("left", "right")


@dataclass
class Params:
    min_conf: float = 0.1  # detector threshold for a candidate (max of its left and right score)
    merge_iou: float = 0.5  # boxes of one camera that overlap this much are one candidate
    max_ray_dist: float = 0.06  # m, rays of the same hand pass at most this far from the triangulated point
    hand_size: float = 0.2  # m, physical size of a detector box (median on subjA/subjB), for single-view depth
    view_bonus: float = 0.02  # m, a third camera may add this much mean ray distance and still be preferred
    max_size_ratio: float = 2.0  # a box may be at most this factor too small for its depth (0: no check)
    single_view: bool = True  # accept hands seen by one camera only (depth from box size)
    attach_dist: float = 0.1  # m, a single-view candidate this close to a 3D hand belongs to it
    track_gate: float = 0.15  # m, a hand this close to a track's last position continues it
    track_max_age: int = 8  # frames a track survives without a hand
    track_decay: float = 0.5  # weight of a track's past side votes per frame
    vote_clip: float = 6.0  # cap of the accumulated side vote, so a track can still change its mind
    side_weight: float = 1.0  # side vote vs detection quality when hands compete for the two sides
    geo_weight: float = 0.0  # weight of the layout prior: the right hand lies along `right_direction`


class View:
    """One calibrated camera. R, t map world points into the camera: x_cam = R @ x_world + t (meters)."""

    def __init__(self, K, R, t, dist=None):
        self.K = np.asarray(K, np.float64)
        self.R = np.asarray(R, np.float64)
        self.t = np.asarray(t, np.float64).reshape(3)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64).reshape(-1)
        self.center = -self.R.T @ self.t
        self.focal = float(np.sqrt(self.K[0, 0] * self.K[1, 1]))

    def undistort(self, pixels, iterations=5):
        """Pixels (N, 2) -> normalized image coordinates (N, 2) without lens distortion (OpenCV's model k1 k2 p1 p2
        k3, solved by fixed-point iteration like cv2.undistortPoints)."""
        pixels = np.asarray(pixels, np.float64).reshape(-1, 2)
        k1, k2, p1, p2, k3 = (list(self.dist) + [0.0] * 5)[:5]
        x0 = (pixels[:, 0] - self.K[0, 2]) / self.K[0, 0]
        y0 = (pixels[:, 1] - self.K[1, 2]) / self.K[1, 1]
        x, y = x0.copy(), y0.copy()
        for _ in range(iterations):
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x, y = (x0 - dx) / radial, (y0 - dy) / radial
        return np.stack([x, y], 1)

    def rays(self, pixels):
        """Pixels (N, 2) -> unit viewing directions (N, 3) in the world frame."""
        xy = self.undistort(pixels)
        d = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ self.R  # R.T @ d for every row
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def depth(self, points):
        """Depth of world points (N, 3) along the optical axis."""
        return (np.asarray(points).reshape(-1, 3) @ self.R.T + self.t)[:, 2]

    def project(self, points):
        """World points (N, 3) -> pixels (N, 2), without distortion."""
        cam = np.asarray(points).reshape(-1, 3) @ self.R.T + self.t
        uv = cam @ self.K.T
        return uv[:, :2] / uv[:, 2:3]


def load_views(path):
    """A session's calibration.json (camera capturing/calibrate.py) -> one View per camera, in camera order."""
    with open(path) as f:
        data = json.load(f)
    return [View(c["K"], c["R"], c["t"], c.get("dist")) for c in data["cameras"]]


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Candidate:
    camera: int
    box: np.ndarray  # x1 y1 x2 y2, the most confident box of the group
    left: float  # best "left" score of the group
    right: float  # best "right" score of the group

    @property
    def conf(self):
        return max(self.left, self.right)

    @property
    def vote(self):
        """> 0: the detector says right, < 0: left."""
        return self.right - self.left


def merge_classes(camera, boxes, conf, is_right, min_conf=0.1, merge_iou=0.5):
    """Class-agnostic NMS of one camera's boxes: overlapping left and right boxes become one candidate that keeps
    both scores. Boxes below min_conf only add their score to a candidate, they never start one."""
    order = np.argsort(-np.asarray(conf))
    candidates = []
    for k in order:
        box, c, right = np.asarray(boxes[k], np.float64), float(conf[k]), bool(is_right[k])
        for cand in candidates:
            if iou(cand.box, box) >= merge_iou:
                if right:
                    cand.right = max(cand.right, c)
                else:
                    cand.left = max(cand.left, c)
                break
        else:
            if c >= min_conf:
                candidates.append(Candidate(camera, box, c if not right else 0.0, c if right else 0.0))
    return candidates


def triangulate(origins, dirs):
    """Least-squares point closest to all rays; returns the point and each ray's distance to it."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    X = np.linalg.lstsq(A, b, rcond=None)[0]
    dist = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - o)) for o, d in zip(origins, dirs)]
    return X, np.array(dist)


def pick_groups(groups, view_bonus=0.02):
    """Greedy choice of disjoint groups (no candidate twice), lowest mean ray distance first, where every camera
    beyond two counts as view_bonus meters less. Strictly "largest group first" would join a box of the left hand
    to a 3-camera group of the right hand when both hands are close, and leave the left hand unconfirmed.
    groups: (-size, mean ray distance, members, point)."""
    chosen, used = [], set()
    for g in sorted(groups, key=lambda g: g[1] - view_bonus * (-g[0] - 2)):
        if not any(id(m) in used for m in g[2]):
            chosen.append(g)
            used.update(id(m) for m in g[2])
    return chosen


@dataclass
class Hand:
    """A 3D hand in one frame set: its candidates (at most one per camera), position and side vote."""
    members: list
    position: np.ndarray
    views: int  # cameras whose rays were triangulated (1 = depth from box size)
    vote: float = 0.0  # accumulated side vote (track history + this frame)
    side: str = None
    track: int = None

    @property
    def quality(self):
        return sum(m.conf for m in self.members)

    @property
    def frame_vote(self):
        return sum(m.vote for m in self.members)


@dataclass
class Track:
    id: int
    position: np.ndarray
    vote: float
    side: str
    age: int = 0


class HandSelector:
    """Online multi-view hand selection. Call update() once per synchronized frame set, in time order."""

    def __init__(self, views, workspace, params=None, right_direction=None):
        """views: one View per camera. workspace: (low, high) corners of the axis-aligned work volume in the world
        frame (meters). right_direction: world direction from the subject's left to right hand (for geo_weight)."""
        self.views = views
        self.low, self.high = (np.asarray(w, np.float64) for w in workspace)
        self.params = params or Params()
        self.right_direction = None if right_direction is None else np.asarray(right_direction, np.float64)
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 0

    def in_workspace(self, X):
        return bool(np.all(X >= self.low) and np.all(X <= self.high))

    def size_depth(self, cand):
        """Depth of a candidate from its box size and the typical physical box size."""
        side = np.sqrt((cand.box[2] - cand.box[0]) * (cand.box[3] - cand.box[1]))
        return self.views[cand.camera].focal * self.params.hand_size / max(side, 1.0)

    def size_ok(self, cand, X):
        """The point lies in front of the camera, and the candidate's box is not much too small for its depth: a
        small box on the ray behind a hand is a hand further away (a person in the background). Too large boxes
        are fine (a hand with an instrument or the forearm in the box)."""
        depth = self.views[cand.camera].depth(X)[0]
        if depth <= 0:
            return False
        r = self.params.max_size_ratio
        return r <= 0 or self.size_depth(cand) / depth <= r

    def _rays(self, candidates):
        for c in candidates:
            center = np.array([[(c.box[0] + c.box[2]) / 2, (c.box[1] + c.box[3]) / 2]])
            c.origin = self.views[c.camera].center
            c.dir = self.views[c.camera].rays(center)[0]

    def build_hands(self, candidates):
        """Groups candidates of different cameras into 3D hands. Larger groups first, then lower ray distance."""
        p = self.params
        by_camera = {}
        for c in candidates:
            by_camera.setdefault(c.camera, []).append(c)
        cams = sorted(by_camera)
        groups = []
        for size in range(len(cams), 1, -1):
            for subset in itertools.combinations(cams, size):
                for members in itertools.product(*(by_camera[k] for k in subset)):
                    X, dist = triangulate([m.origin for m in members], [m.dir for m in members])
                    if dist.max() > p.max_ray_dist or not self.in_workspace(X):
                        continue
                    if not all(self.size_ok(m, X) for m in members):
                        continue
                    groups.append((-size, float(dist.mean()), members, X))
        used, hands = set(), []
        for neg_size, _, members, X in pick_groups(groups, p.view_bonus):
            used.update(id(m) for m in members)
            hands.append(Hand(list(members), X, -neg_size))
        # candidates no other camera confirmed
        for c in candidates:
            if id(c) in used:
                continue
            X = self._single_view_position(c, hands)
            if X is None:
                continue
            if not self.size_ok(c, X):
                X = self._size_position(c)  # e.g. a small box far behind a hand on the same ray
            owner = self._nearest_hand(c, X, hands)
            if owner is not None:
                if all(m.camera != c.camera for m in owner.members):
                    owner.members.append(c)  # same hand, its box center was too far off to triangulate
                continue  # else a second box on a hand this camera already has: drop it
            if p.single_view and self.in_workspace(X):
                hands.append(Hand([c], X, 1))
        return hands

    def _single_view_position(self, c, hands):
        """Where a candidate seen by one camera lies: on its ray, at the point closest to a known hand or track it
        passes near, else at the depth implied by its box size."""
        p = self.params
        known = [h.position for h in hands] + [t.position for t in self.tracks]
        best, best_d = None, p.attach_dist
        for Y in known:
            s = float(np.dot(Y - c.origin, c.dir))
            if s <= 0:
                continue
            X = c.origin + s * c.dir
            d = float(np.linalg.norm(X - Y))
            if d < best_d:
                best, best_d = X, d
        if best is not None:
            return best
        return self._size_position(c)

    def _size_position(self, c):
        return c.origin + c.dir * self.size_depth(c) / max(float(np.dot(c.dir, self.views[c.camera].R[2])), 1e-6)

    def _nearest_hand(self, c, X, hands):
        best, best_d = None, self.params.attach_dist
        for h in hands:
            d = float(np.linalg.norm(h.position - X))
            if d < best_d:
                best, best_d = h, d
        return best

    def _link_tracks(self, hands):
        """Greedy nearest-neighbour link of this frame's hands to the tracks; carries the side vote forward."""
        p = self.params
        pairs = sorted(((float(np.linalg.norm(h.position - t.position)), i, j)
                        for i, h in enumerate(hands) for j, t in enumerate(self.tracks)), key=lambda x: x[0])
        taken_h, taken_t = set(), set()
        for d, i, j in pairs:
            if d > p.track_gate or i in taken_h or j in taken_t:
                continue
            taken_h.add(i)
            taken_t.add(j)
            hands[i].track = j
        for i, h in enumerate(hands):
            past = p.track_decay ** (self.tracks[h.track].age + 1) * self.tracks[h.track].vote if h.track is not None else 0.0
            h.vote = float(np.clip(past + h.frame_vote, -p.vote_clip, p.vote_clip))

    def _assign_sides(self, hands):
        """At most one left and one right hand: the pair (or single hand) with the best score."""
        p = self.params
        if not hands:
            return
        best, best_score = (None, None), -np.inf
        options = [(None, None)] + [(i, None) for i in range(len(hands))] + [(None, j) for j in range(len(hands))]
        options += [(i, j) for i in range(len(hands)) for j in range(len(hands)) if i != j]
        for r, lft in options:
            score = 0.0
            if r is not None:
                score += hands[r].quality + p.side_weight * hands[r].vote
            if lft is not None:
                score += hands[lft].quality - p.side_weight * hands[lft].vote
            if r is not None and lft is not None and self.right_direction is not None:
                score += p.geo_weight * float(np.dot(hands[r].position - hands[lft].position, self.right_direction))
            if score > best_score:
                best, best_score = (r, lft), score
        r, lft = best
        if r is not None:
            hands[r].side = "right"
        if lft is not None:
            hands[lft].side = "left"

    def _update_tracks(self, hands):
        p = self.params
        seen = set()
        for h in hands:
            if h.track is not None:
                t = self.tracks[h.track]
                t.position, t.vote, t.age = h.position, h.vote, 0
                t.side = h.side or t.side
                seen.add(h.track)
            else:
                self.tracks.append(Track(self.next_id, h.position, h.vote, h.side))
                self.next_id += 1
                seen.add(len(self.tracks) - 1)
        for j, t in enumerate(self.tracks):
            if j not in seen:
                t.age += 1
        self.tracks = [t for t in self.tracks if t.age <= p.track_max_age]

    def update(self, detections):
        """detections: per camera a tuple (boxes (N, 4), conf (N,), is_right (N,)) from the detector, all classes.
        Returns (per camera {side: (box, conf)}, the 3D hands of this frame set)."""
        p = self.params
        candidates = []
        for camera, (boxes, conf, is_right) in enumerate(detections):
            candidates += merge_classes(camera, boxes, conf, is_right, p.min_conf, p.merge_iou)
        self._rays(candidates)
        hands = self.build_hands(candidates)
        self._link_tracks(hands)
        self._assign_sides(hands)
        self._update_tracks(hands)
        per_camera = [{} for _ in self.views]
        for h in hands:
            if h.side is None:
                continue
            for m in h.members:
                per_camera[m.camera][h.side] = (m.box, m.conf)
        return per_camera, hands


def best_per_class(boxes, conf, is_right, min_conf=0.1):
    """The single-camera rule this replaces: the most confident box per detector class."""
    hands = {}
    for box, c, right in zip(boxes, conf, is_right):
        side = "right" if right else "left"
        if c >= min_conf and (side not in hands or c > hands[side][1]):
            hands[side] = (np.asarray(box), float(c))
    return hands
