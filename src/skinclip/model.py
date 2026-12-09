"""The data a check or a repair works on: a node skeleton, a skinned figure and its clips."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import linalg

if TYPE_CHECKING:  # intersect imports this module; the settings are only read here
    from .intersect import CheckSettings


@dataclass
class Clip:
    name: str
    seconds: float
    # node name -> path -> (times, values, interpolation)
    channels: dict[str, dict[str, tuple[np.ndarray, np.ndarray, str]]]


@dataclass(frozen=True)
class Skeleton:
    """Every node of the glTF (joints and the nodes between them), with its rest transform and parent (-1: a root)."""

    names: tuple[str, ...]
    parent: np.ndarray  # (N,) node index
    rest_t: np.ndarray  # (N, 3)
    rest_r: np.ndarray  # (N, 4) xyzw
    rest_s: np.ndarray  # (N, 3)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(name) from None


@dataclass
class Figure:
    name: str
    path: Path
    skeleton: Skeleton
    joints: np.ndarray  # skin joint -> node index
    inverse_bind: np.ndarray  # (J, 4, 4)
    positions: np.ndarray  # (V, 3) bind pose
    vertex_joints: np.ndarray  # (V, 4) skin joint indices
    vertex_weights: np.ndarray  # (V, 4)
    triangles: np.ndarray  # (T, 3)
    triangle_label: list[str]  # material:dominant joint, for reports
    welded: np.ndarray  # (T, 3) corner ids with coincident bind-pose vertices merged, so split normals still touch
    crease: np.ndarray  # (T, J) bool: the triangle lies within the crease radius of the joint at rest
    crease_radius_m: float  # the body's crease radius: `settings.mannequin_crease_radius_m` scaled by `limb_radius_m`
    clips: dict[str, Clip] = field(default_factory=dict)


def welded_corners(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """(T, 3) corner ids in which vertices that sit within 0.1 mm of each other in the bind pose (split normals, UV
    seams) are one, so triangles that meet across a seam count as touching."""
    _, weld = np.unique(np.round(positions / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    return weld.reshape(-1)[triangles]


# The median limb radius of the calibration mannequin: the Quaternius Universal Animation Library's Unreal-rigged
# mannequin (UAL1_Standard.glb, CC0), 8,546 vertices, measured by `limb_radius_m` (its female sibling, Mannequin_F.glb,
# measures 0.06493 m). `CheckSettings.mannequin_crease_radius_m` (0.15 m, the radius skinclip was first sized
# with, on a mannequin whose armpit lies 15 cm from its shoulder joint) is that mannequin's crease radius, so a body
# of this limb radius has a crease radius of exactly 0.15 m.
MANNEQUIN_LIMB_RADIUS_M = 0.06638680443324324


def skin_joint_parents(node_parent: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """(J,) for each skin joint, the skin-joint index of its nearest ancestor that is on the skin, -1 for a root.
    `node_parent` is the node tree's parent per node (-1 for a root), `joints` the node index of each skin joint."""
    slot = {int(node): i for i, node in enumerate(joints)}
    parent = np.full(len(joints), -1)
    for i, node in enumerate(joints):
        ancestor = int(node_parent[node])
        while ancestor >= 0 and ancestor not in slot:
            ancestor = int(node_parent[ancestor])
        parent[i] = slot.get(ancestor, -1)
    return parent


def bone_segments(joint_positions: np.ndarray, joint_parent: np.ndarray) -> np.ndarray:
    """(B, 2, 3) the bones of a skin: from each skin joint's parent joint (the nearest ancestor that is on the skin) to
    the joint. `joint_parent` is a (J,) skin-joint index, -1 for a root. Joints that sit on their parent give no bone."""
    child = np.flatnonzero(joint_parent >= 0)
    ends = np.stack([joint_positions[joint_parent[child]], joint_positions[child]], 1)
    return ends[np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > 1e-6]


def limb_radius_m(positions: np.ndarray, triangles: np.ndarray, bones: np.ndarray) -> float:
    """How thick the body is, in metres: the median, weighted by the skin's area, of how far a skin point lies from
    its nearest bone (a segment from joint to joint, `bone_segments`). It is the median radius of the limbs and trunk
    around their bones: pose-free (it reads the rest skin), independent of the skin weights, of the bones' names and of
    how finely a region is meshed (each vertex counts for a third of the triangles around it). The median, where a
    mean would follow the head's and the hands' share of the mesh. `triangles` are the body's: a caller leaves out
    loose cloth and skirt chains, whose distance from the bones is the cloth's, not the body's.

    ValueError names a figure with no bone or no triangle to measure."""
    if len(bones) == 0:
        raise ValueError("limb_radius_m: the skin has no bone (every joint sits on its parent), so there is no body to measure")
    corners = positions[triangles]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2.0
    weight = np.zeros(len(positions))
    for corner in range(3):
        np.add.at(weight, triangles[:, corner], area / 3.0)
    if not weight.any():
        raise ValueError("limb_radius_m: no body triangle is left to measure")
    nearest = np.full(len(positions), np.inf)
    for start, end in bones:
        axis = end - start
        along = np.clip((positions - start) @ axis / (axis @ axis), 0.0, 1.0)
        nearest = np.minimum(nearest, np.linalg.norm(positions - (start + along[:, None] * axis), axis=1))
    order = np.argsort(nearest, kind="stable")
    reached = np.cumsum(weight[order])
    return float(nearest[order][np.searchsorted(reached, reached[-1] / 2.0)])


def body_crease_radius_m(
    positions: np.ndarray,
    triangles: np.ndarray,
    joint_positions: np.ndarray,
    joint_parent: np.ndarray,
    joint_names: list[str],
    settings: CheckSettings,
    triangle_label: list[str] | None = None,
    skin: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """The crease radius of a body, in metres: `settings.mannequin_crease_radius_m` in the ratio of the body's
    `limb_radius_m` to the mannequin's, so a heavy body's armpit fold, which lies further from its shoulder joint, is
    inside it and a slight body's is not.

    It is measured on the body's own skin. A triangle of a `garment_materials` or `cloth_materials` material, and one
    of a `non_crease_prefixes` chain (a skirt), is worn over the body: it is as far from the bones as the cloth is,
    not as the body is. Nor are the bones that only such triangles are skinned to (a cape's or a skirt's chain) the
    body's. `triangle_label` is "material:joint" per triangle, as `read_figure` labels them (None: every triangle is
    the body's), and `skin` the (V, 4) joint slots and weights per vertex that find those bones (None: none is
    left out but a `non_crease_prefixes` one). `joint_parent` is the skin-joint index of each skin joint's nearest
    ancestor on the skin, -1 for a root."""
    worn = tuple(f"{m}:" for m in (*settings.cloth_materials, *settings.garment_materials))
    prefixes = settings.non_crease_prefixes
    if triangle_label is None:
        body = np.ones(len(triangles), bool)
    else:
        body = np.array(
            [not label.startswith(worn) and not (prefixes and label.split(":", 1)[1].startswith(prefixes)) for label in triangle_label], bool
        )
    if not body.any():
        raise ValueError(
            "body_crease_radius_m: every triangle is worn cloth (cloth_materials, garment_materials or a non_crease_prefixes chain), "
            "so there is no body triangle to measure"
        )
    excluded = np.array([bool(prefixes) and name.startswith(prefixes) for name in joint_names], bool)
    if skin is not None and not body.all():
        slots, weights = skin
        on_body = np.zeros(len(positions), bool)
        on_body[triangles[body].ravel()] = True
        on_worn = np.zeros(len(positions), bool)
        on_worn[triangles[~body].ravel()] = True

        def carried_by(vertices: np.ndarray) -> np.ndarray:
            return np.bincount(slots[vertices][weights[vertices] > 0], minlength=len(joint_names)) > 0

        excluded |= carried_by(on_worn & ~on_body) & ~carried_by(on_body)
    parent = joint_parent.copy()
    parent[excluded | ((parent >= 0) & excluded[np.maximum(parent, 0)])] = -1
    bones = bone_segments(joint_positions, parent)
    return settings.mannequin_crease_radius_m * limb_radius_m(positions, triangles[body], bones) / MANNEQUIN_LIMB_RADIUS_M


def crease_zones(
    positions: np.ndarray,
    triangles: np.ndarray,
    inverse_bind: np.ndarray,
    joint_names: list[str],
    radius_m: float,
    non_crease_prefixes: tuple[str, ...],
) -> np.ndarray:
    """(T, J): triangle t lies near joint j when the nearest of its three corners and its centroid is within
    `radius_m` of the joint's bind position. Two triangles that share a joint here fold together at it when it
    bends. The columns of joints whose name starts with a `non_crease_prefixes` entry stay False: a skirt chain is
    not a hinge, and a crossing near one is a crossing."""
    joints = linalg.inverse_affine(inverse_bind)[:, :3, 3]
    corners = positions[triangles]
    points = np.concatenate([corners, corners.mean(1, keepdims=True)], 1)  # (T, 4, 3)
    near = np.zeros((len(triangles), len(joints)), bool)
    for start in range(0, len(joints), 8):  # a (T, 4, J, 3) array of the 65-joint figures would be gigabytes
        chunk = joints[start : start + 8]
        near[:, start : start + 8] = np.linalg.norm(points[:, :, None, :] - chunk[None, None], axis=-1).min(1) <= radius_m
    for j, name in enumerate(joint_names):
        if non_crease_prefixes and name.startswith(non_crease_prefixes):
            near[:, j] = False
    return near


def read_figure(name: str, path: Path, settings: CheckSettings) -> Figure:
    """A skinned glTF as a `Figure`: every skinned mesh on the file's one skin, its clips and its crease zones."""
    from . import gltf  # gltf imports Clip from here

    document, data = gltf.read_glb(path)
    nodes = document["nodes"]
    names = [node.get("name", f"node_{i}") for i, node in enumerate(nodes)]
    parent = np.full(len(nodes), -1)
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            parent[child] = i
    if any("matrix" in node for node in nodes):
        raise ValueError(f"{path.name}: a node stores a matrix; this checker reads translation/rotation/scale")
    skeleton = Skeleton(
        tuple(names),
        parent,
        np.array([node.get("translation", [0.0, 0.0, 0.0]) for node in nodes], float),
        np.array([node.get("rotation", [0.0, 0.0, 0.0, 1.0]) for node in nodes], float),
        np.array([node.get("scale", [1.0, 1.0, 1.0]) for node in nodes], float),
    )
    skinned = [node for node in nodes if "mesh" in node and "skin" in node]
    if not skinned or len({node["skin"] for node in skinned}) != 1:
        raise ValueError(f"{path.name}: needs skinned meshes on one skin")
    skin = document["skins"][skinned[0]["skin"]]
    joints = np.array(skin["joints"])
    inverse_bind = gltf.accessor(document, data, skin["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
    joint_names = [names[j] for j in joints]
    positions, vertex_joints, weights, triangles, labels = [], [], [], [], []
    offset = 0
    for node in skinned:
        for primitive in document["meshes"][node["mesh"]]["primitives"]:
            attributes = primitive["attributes"]
            p = gltf.accessor(document, data, attributes["POSITION"]).astype(float)
            j = gltf.accessor(document, data, attributes["JOINTS_0"]).astype(int)
            w = gltf.accessor(document, data, attributes["WEIGHTS_0"]).astype(float)
            tri = gltf.accessor(document, data, primitive["indices"]).astype(int).reshape(-1, 3)
            material = document["materials"][primitive["material"]]["name"] if "material" in primitive else "mesh"
            for corner in tri:
                totals: dict[int, float] = {}
                for v in corner:
                    for k in range(4):
                        totals[j[v, k]] = totals.get(j[v, k], 0.0) + w[v, k]
                labels.append(f"{material}:{joint_names[max(totals, key=totals.__getitem__)]}")
            positions.append(p)
            vertex_joints.append(j)
            weights.append(w)
            triangles.append(tri + offset)
            offset += len(p)
    stacked = np.concatenate(positions)
    all_triangles = np.concatenate(triangles)
    stacked_joints, stacked_weights = np.concatenate(vertex_joints), np.concatenate(weights)
    radius = body_crease_radius_m(
        stacked,
        all_triangles,
        linalg.inverse_affine(inverse_bind)[:, :3, 3],
        skin_joint_parents(parent, joints),
        joint_names,
        settings,
        labels,
        (stacked_joints, stacked_weights),
    )
    return Figure(
        name,
        path,
        skeleton,
        joints,
        inverse_bind,
        stacked,
        stacked_joints,
        stacked_weights,
        all_triangles,
        labels,
        welded_corners(stacked, all_triangles),
        crease_zones(stacked, all_triangles, inverse_bind, joint_names, radius, settings.non_crease_prefixes),
        radius,
        gltf.read_clips(document, data),
    )
