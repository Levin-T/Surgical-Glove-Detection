import numpy as np

from inference.multiview import HandSelector, Params, View, best_per_class, merge_classes, pick_groups, triangulate

K = np.array([[640.0, 0, 640], [0, 640, 360], [0, 0, 1]])
WORKSPACE = ([-0.5, -0.4, 0.3], [0.5, 0.4, 1.0])
LEFT_HAND = np.array([-0.15, 0.0, 0.6])
RIGHT_HAND = np.array([0.15, 0.0, 0.6])
HAND = 0.2  # m, box size


def look_at(position, target=(0.0, 0.0, 0.6)):
    z = np.asarray(target) - position
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return View(K, R, -R @ position)


VIEWS = [look_at(np.array([0.0, 0.0, 0.0])), look_at(np.array([-0.6, -0.1, 0.4])), look_at(np.array([0.6, -0.2, 0.9]))]


def box_of(view, point, size=HAND):
    u, v = view.project(point[None])[0]
    half = view.focal * size / view.depth(point[None])[0] / 2
    return [u - half, v - half, u + half, v + half]


def frame(points, labels, conf=0.8):
    """points: 3D hand positions, labels[i][camera]: detector class per hand and camera (True = right, None = unseen)."""
    out = []
    for c, view in enumerate(VIEWS):
        boxes, confs, rights = [], [], []
        for p, lab in zip(points, labels):
            if lab[c] is not None:
                boxes.append(box_of(view, p))
                confs.append(conf)
                rights.append(lab[c])
        out.append((np.array(boxes).reshape(-1, 4), np.array(confs), np.array(rights, bool)))
    return out


def selector(**kw):
    return HandSelector(VIEWS, WORKSPACE, Params(hand_size=HAND, **kw))


def test_undistort_roundtrip():
    view = View(K, np.eye(3), np.zeros(3), [-0.056, 0.066, -0.0003, -0.0002, -0.021])
    xy = np.array([[0.3, -0.2], [-0.5, 0.4], [0.0, 0.0]])
    k1, k2, p1, p2, k3 = view.dist
    r2 = (xy ** 2).sum(1)
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xy[:, 0] * radial + 2 * p1 * xy[:, 0] * xy[:, 1] + p2 * (r2 + 2 * xy[:, 0] ** 2)
    yd = xy[:, 1] * radial + p1 * (r2 + 2 * xy[:, 1] ** 2) + 2 * p2 * xy[:, 0] * xy[:, 1]
    pixels = np.stack([xd * K[0, 0] + K[0, 2], yd * K[1, 1] + K[1, 2]], 1)
    assert np.allclose(view.undistort(pixels, iterations=20), xy, atol=1e-6)


def test_triangulate_exact():
    origins = [v.center for v in VIEWS]
    dirs = [v.rays(v.project(RIGHT_HAND[None]))[0] for v in VIEWS]
    X, dist = triangulate(origins, dirs)
    assert np.allclose(X, RIGHT_HAND, atol=1e-9) and dist.max() < 1e-9


def test_merge_classes_keeps_both_scores():
    boxes = np.array([[100, 100, 200, 200], [105, 102, 203, 198], [400, 400, 500, 500]])
    cands = merge_classes(0, boxes, np.array([0.7, 0.4, 0.05]), np.array([True, False, False]))
    assert len(cands) == 1  # the 0.05 box is below the threshold and overlaps nothing
    assert cands[0].right == 0.7 and cands[0].left == 0.4 and cands[0].vote > 0


def test_swapped_side_view_is_outvoted():
    # camera 2 swaps the two hands, like the side view on subjC
    labels = [[False, False, True], [True, True, False]]
    chosen, hands = selector().update(frame([LEFT_HAND, RIGHT_HAND], labels))
    assert len(hands) == 2 and all(h.views == 3 for h in hands)
    for c, view in enumerate(VIEWS):
        assert np.allclose(chosen[c]["left"][0], box_of(view, LEFT_HAND))
        assert np.allclose(chosen[c]["right"][0], box_of(view, RIGHT_HAND))
    base = best_per_class(*frame([LEFT_HAND, RIGHT_HAND], labels)[2])
    assert np.allclose(base["right"][0], box_of(VIEWS[2], LEFT_HAND))  # the old rule takes the wrong hand


def test_both_boxes_same_class_still_gives_two_sides():
    labels = [[True, True, True], [True, True, True]]  # every camera says "right" for both hands
    sel = selector()
    sel.update(frame([LEFT_HAND, RIGHT_HAND], [[False] * 3, [True] * 3]))  # history: sides known
    chosen, _ = sel.update(frame([LEFT_HAND + 0.01, RIGHT_HAND + 0.01], labels))
    assert np.allclose(chosen[0]["left"][0], box_of(VIEWS[0], LEFT_HAND + 0.01))
    assert np.allclose(chosen[0]["right"][0], box_of(VIEWS[0], RIGHT_HAND + 0.01))


def test_track_keeps_side_when_one_frame_flips():
    sel = selector()
    for k in range(5):
        sel.update(frame([LEFT_HAND + 0.005 * k], [[False, False, False]]))
    chosen, _ = sel.update(frame([LEFT_HAND + 0.03], [[True, True, True]], conf=0.4))
    assert "left" in chosen[0] and "right" not in chosen[0]


def test_hand_outside_workspace_is_dropped():
    person = np.array([0.2, -0.3, 1.8])  # behind the table
    chosen, hands = selector().update(frame([RIGHT_HAND, person], [[True, True, True], [False, False, None]]))
    assert len(hands) == 1
    assert "left" not in chosen[0] and "right" in chosen[0]


def test_single_view_hand_uses_box_size():
    chosen, hands = selector().update(frame([RIGHT_HAND], [[None, None, True]]))
    assert len(hands) == 1 and hands[0].views == 1
    assert np.linalg.norm(hands[0].position - RIGHT_HAND) < 0.01
    far = np.array([0.0, -0.2, 2.5])  # small box far away: outside the work volume
    _, hands = selector().update(frame([far], [[None, True, None]]))
    assert not hands
    _, hands = selector(single_view=False).update(frame([RIGHT_HAND], [[None, None, True]]))
    assert not hands


def test_small_box_behind_hand_is_not_matched():
    # camera 1 sees a far-away hand (small box) right behind the subject's hand on the same ray, and the real hand
    view = VIEWS[1]
    behind = view.center + (RIGHT_HAND - view.center) * 4.0
    dets = frame([RIGHT_HAND], [[True, None, True]])
    small = box_of(view, behind)
    real = np.array(box_of(view, RIGHT_HAND)) + [10, 0, 10, 0]  # a little off: the small box fits the ray better
    dets[1] = (np.array([small, real]), np.array([0.9, 0.5]), np.array([True, True]))
    chosen, hands = selector().update(dets)
    assert np.allclose(chosen[1]["right"][0], real)
    _, hands = selector(max_size_ratio=0).update(dets)
    assert any(np.allclose(m.box, small) for h in hands for m in h.members)  # without the size check it is taken


def test_pick_groups_prefers_confirming_more_boxes():
    a0, a1, a2, b2 = object(), object(), object(), object()  # a: right hand in cams 0, 2; b: left hand in cams 1, 2
    triple = (-3, 0.04, [a0, a1, a2], None)  # the left hand's cam-1 box joined to the right hand
    pair_a = (-2, 0.01, [a0, a2], None)
    pair_b = (-2, 0.02, [a1, b2], None)
    chosen = pick_groups([triple, pair_a, pair_b], view_bonus=0.01)
    assert {id(m) for g in chosen for m in g[2]} == {id(a0), id(a1), id(a2), id(b2)}
    assert triple not in chosen
    assert pick_groups([triple, pair_a, pair_b], view_bonus=1.0) == [triple]  # "largest group first"
