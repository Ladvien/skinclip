"""The crease zone is the body's own: `mannequin_crease_radius_m` in the ratio of the body's limb radius to the
calibration mannequin's. The mannequin gets its 0.15 m back, a body k times as large gets k times as much, and a fold
that the fixed 0.15 m left counting is a crease on a heavy body, while an arm through the torso is not."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from test_intersect import _box

from skinclip.intersect import CheckSettings, clip_cuts, pose_cut
from skinclip.model import (
    MANNEQUIN_LIMB_RADIUS_M,
    Figure,
    Skeleton,
    body_crease_radius_m,
    bone_segments,
    crease_zones,
    limb_radius_m,
    read_figure,
    skin_joint_parents,
    welded_corners,
)
from skinclip.testing import tube_humanoid

SETTINGS = CheckSettings()
MANNEQUIN_CREASE_RADIUS_M = SETTINGS.mannequin_crease_radius_m


def _cylinder(radius_m: float, around: int = 48, along: int = 24, length_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """An open tube about the x axis, every vertex exactly `radius_m` from it."""
    x = np.linspace(0.0, length_m, along)
    angle = 2 * np.pi * np.arange(around) / around
    vertices = np.array([[xi, radius_m * np.cos(a), radius_m * np.sin(a)] for xi in x for a in angle])
    triangles = []
    for i in range(along - 1):
        for k in range(around):
            n = (k + 1) % around
            a, b, c, d = i * around + k, i * around + n, (i + 1) * around + k, (i + 1) * around + n
            triangles += [(a, b, c), (b, d, c)]
    return vertices, np.array(triangles)


ONE_BONE_JOINTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
ONE_BONE = ONE_BONE_JOINTS[None]


def test_the_mannequin_gets_its_crease_radius_back():
    p, t = _cylinder(MANNEQUIN_LIMB_RADIUS_M)
    assert limb_radius_m(p, t, ONE_BONE) == pytest.approx(MANNEQUIN_LIMB_RADIUS_M, rel=1e-12)
    radius = body_crease_radius_m(p, t, ONE_BONE_JOINTS, np.array([-1, 0]), ["root", "tip"], SETTINGS)
    assert radius == pytest.approx(MANNEQUIN_CREASE_RADIUS_M, rel=1e-12)


@pytest.mark.parametrize("scale", [0.5, 1.25, 2.0])
def test_a_body_k_times_as_thick_has_k_times_the_crease_radius(scale):
    p, t = _cylinder(MANNEQUIN_LIMB_RADIUS_M * scale)
    radius = body_crease_radius_m(p, t, ONE_BONE_JOINTS, np.array([-1, 0]), ["root", "tip"], SETTINGS)
    assert radius == pytest.approx(MANNEQUIN_CREASE_RADIUS_M * scale, rel=1e-12)


def test_the_median_ignores_a_small_cap_of_far_skin():
    # A head and a pair of hands are a small share of the skin and sit far from the bones' line here: the median is the limb's.
    p, t = _cylinder(0.07)
    head, head_t = _cylinder(0.9, around=12, along=2, length_m=0.005)  # 6 per cent of the area, 0.9 m from the bone
    assert limb_radius_m(np.concatenate([p, head]), np.concatenate([t, head_t + len(p)]), ONE_BONE) == pytest.approx(0.07, rel=1e-12)


def test_loose_cloth_and_skirt_chains_are_not_the_body():
    # A baggy cloth 0.3 m from the bones, as much of the mesh as the body, would move the median if it counted.
    body, body_t = _cylinder(MANNEQUIN_LIMB_RADIUS_M)
    cloth, cloth_t = _cylinder(0.3)
    p = np.concatenate([body, cloth])
    t = np.concatenate([body_t, cloth_t + len(body)])
    labels = ["Skin:root"] * len(body_t) + ["MI_Robe:root"] * len(cloth_t)
    settings = CheckSettings(cloth_materials=("MI_Robe",))
    args = (p, t, ONE_BONE_JOINTS, np.array([-1, 0]), ["root", "tip"])
    assert body_crease_radius_m(*args, settings, labels) == pytest.approx(MANNEQUIN_CREASE_RADIUS_M, rel=1e-12)
    assert body_crease_radius_m(*args, CheckSettings(), labels) > MANNEQUIN_CREASE_RADIUS_M * 1.5  # the same mesh, cloth counted
    chain = [f"Skin:{name}" for name in ["root"] * len(body_t) + ["skirt_00_a"] * len(cloth_t)]
    # the chain's own bone (root -> skirt_00_a) is not a body bone either
    joints3 = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.5, 0.3, 0.0]])
    skirted = body_crease_radius_m(p, t, joints3, np.array([-1, 0, 0]), ["root", "tip", "skirt_00_a"], settings, chain)
    assert skirted == pytest.approx(MANNEQUIN_CREASE_RADIUS_M, rel=1e-12)


def test_a_figure_with_no_bone_is_refused_by_name():
    p, t = _cylinder(0.05)
    with pytest.raises(ValueError, match="no bone"):
        limb_radius_m(p, t, bone_segments(np.zeros((2, 3)), np.array([-1, 0])))


# ---- a fold on a heavy body ----


def _fold_figure(scale: float) -> tuple[Figure, np.ndarray, np.ndarray, int]:
    """Two thin limbs on two joints, `scale` times the size of test_intersect's (their fold crosses only within
    8 cm x scale of the joint between them), and a pose that folds the second 150 degrees back over the first. At scale
    3 the crossing triangles lie beyond 0.15 m of the joint, so the fixed radius leaves the fold counting."""
    a, b = _box((0.0, -0.02, -0.02), (0.35, 0.02, 0.02)), _box((0.45, -0.02, -0.02), (0.8, 0.02, 0.02))
    p, t = np.concatenate([a[0], b[0]]) * scale, np.concatenate([a[1], b[1] + len(a[0])])
    inverse_bind = np.stack([np.eye(4), np.eye(4)])
    inverse_bind[1, 0, 3] = -0.4 * scale
    n = len(p)
    joint_of = np.zeros((n, 4), int)
    joint_of[len(a[0]):, 0] = 1
    skeleton = Skeleton(("j0", "j1"), np.array([-1, 0]), np.zeros((2, 3)), np.tile([0.0, 0, 0, 1], (2, 1)), np.ones((2, 3)))
    labels = ["A:j0"] * len(a[1]) + ["B:j1"] * len(b[1])
    joints = np.array([[0.0, 0.0, 0.0], [0.4 * scale, 0.0, 0.0]])
    radius = body_crease_radius_m(p, t, joints, np.array([-1, 0]), ["j0", "j1"], SETTINGS, labels)
    figure = Figure(
        name="test", path=Path("test.glb"), skeleton=skeleton, joints=np.array([0, 1]), inverse_bind=inverse_bind, positions=p,
        vertex_joints=joint_of, vertex_weights=np.tile([1.0, 0, 0, 0], (n, 1)), triangles=t, triangle_label=labels, welded=welded_corners(p, t),
        crease=crease_zones(p, t, inverse_bind, ["j0", "j1"], radius, ()), crease_radius_m=radius,
    )
    angle = np.radians(150.0)
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    folded = p.copy()
    folded[len(a[0]):] = (p[len(a[0]):] - [0.4 * scale, 0, 0]) @ turn.T + [0.4 * scale, 0, 0]
    return figure, p, folded, len(a[0])


def test_a_heavy_bodys_fold_is_a_crease_that_the_fixed_radius_counted():
    figure, _, folded, _ = _fold_figure(3.0)
    fixed = dataclasses.replace(
        figure, crease=crease_zones(figure.positions, figure.triangles, figure.inverse_bind, ["j0", "j1"], MANNEQUIN_CREASE_RADIUS_M, ())
    )
    assert figure.crease_radius_m == pytest.approx(3.0 * _fold_figure(1.0)[0].crease_radius_m, rel=1e-6)
    assert pose_cut(fixed, folded, SETTINGS).contour_m > SETTINGS.contour_limit_m  # the 0.15 m that was sized on a mannequin
    assert pose_cut(figure, folded, SETTINGS).contour_m == 0.0


def test_the_same_fold_at_the_mannequins_size_is_unchanged():
    figure, _, folded, _ = _fold_figure(1.0)
    assert figure.crease_radius_m < 1.2 * MANNEQUIN_CREASE_RADIUS_M
    assert pose_cut(figure, folded, SETTINGS).contour_m == 0.0


def test_a_slender_body_gets_a_smaller_crease_than_the_mannequin():
    figure, _, _, _ = _fold_figure(0.5)
    assert figure.crease_radius_m == pytest.approx(0.5 * _fold_figure(1.0)[0].crease_radius_m, rel=1e-6)
    assert figure.crease_radius_m < MANNEQUIN_CREASE_RADIUS_M


# ---- an arm through the torso is still a crossing, on a heavy body too ----


@pytest.mark.parametrize("girth", [1.0, 1.6])
def test_a_hand_through_the_torso_is_still_caught_on_a_heavy_body(tmp_path, girth):
    path = tmp_path / f"hand_{girth}.glb"
    tube_humanoid(path, "ue5", "hand_through_torso", girth=girth)
    figure = read_figure("tube", path, SETTINGS)
    if girth > 1.0:
        assert figure.crease_radius_m > 1.5 * MANNEQUIN_CREASE_RADIUS_M  # the premise: a wide crease zone
    cuts = clip_cuts(figure, [figure.clips["hand_through_torso"]], SETTINGS)
    failing = [c for c in cuts if c.contour_m > SETTINGS.contour_limit_m]
    assert len(failing) >= 30, "the arm swings through the hip and torso from about frame 25 on"
    worst = max(failing, key=lambda c: c.contour_m)
    assert worst.contour_m > 1.0
    named = max(worst.parts.items(), key=lambda kv: kv[1])[0]
    assert any("lowerarm_l" in part or "hand_l" in part for part in named), f"the contour names the arm, got {named}"


def test_a_figure_that_is_all_cloth_is_refused_by_name(tmp_path):
    path = tmp_path / "hand.glb"
    tube_humanoid(path, "ue5", "rest")
    with pytest.raises(ValueError, match="no body triangle"):
        read_figure("tube", path, CheckSettings(cloth_materials=("M_Body",)))


def test_skin_joint_parents_skip_nodes_that_are_not_on_the_skin():
    # nodes: 0 root, 1 helper (no skin joint), 2 hip under the helper, 3 knee under the hip; the skin holds 0, 2, 3
    parent = np.array([-1, 0, 1, 2])
    assert skin_joint_parents(parent, np.array([0, 2, 3])).tolist() == [-1, 0, 1]


def test_a_garments_triangles_and_its_own_bones_are_not_the_body():
    # A body tube, and a garment tube 0.3 m out that is skinned to joints 2-5, cape chain bones that run along the body's
    # skin on four sides. Counting them would pull the body's skin close to a bone and the crease radius down.
    body, body_t = _cylinder(MANNEQUIN_LIMB_RADIUS_M)
    garment, garment_t = _cylinder(0.3)
    p = np.concatenate([body, garment])
    t = np.concatenate([body_t, garment_t + len(body)])
    labels = ["Skin:root"] * len(body_t) + ["garment_0_cape:cape_00"] * len(garment_t)
    r = MANNEQUIN_LIMB_RADIUS_M
    joints = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, r, 0.0], [1.0, 0.0, r], [1.0, -r, 0.0], [1.0, 0.0, -r]])
    parent = np.array([-1, 0, 0, 0, 0, 0])
    slots = np.zeros((len(p), 4), int)
    slots[len(body):, 0] = 2 + (np.arange(len(p) - len(body)) % 4)
    weights = np.zeros((len(p), 4))
    weights[:, 0] = 1.0
    names = ["root", "tip", "cape_00", "cape_01", "cape_02", "cape_03"]
    settings = CheckSettings(garment_materials=("garment_0_cape",))
    radius = body_crease_radius_m(p, t, joints, parent, names, settings, labels, (slots, weights))
    assert radius == pytest.approx(MANNEQUIN_CREASE_RADIUS_M, rel=1e-12)
    # the same mesh with the garment not named as one: its triangles and its bone count, and the radius is not the body's
    assert abs(body_crease_radius_m(p, t, joints, parent, names, CheckSettings(), labels, (slots, weights)) - radius) > 0.01
    # named, but without the skin weights that find its bones: the bone stays and pulls the radius down
    assert body_crease_radius_m(p, t, joints, parent, names, settings, labels) < 0.9 * radius
