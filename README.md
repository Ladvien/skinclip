# skinclip

Does a skinned character's animation pass its surface through itself? skinclip answers for glTF skins with numpy
alone, and repairs what it finds.

- **Check.** Pose a skinned figure with its clips, frame by frame, and measure where its triangles cross. The relation
  is metamorphic: a surface free of intersections at rest must stay free of them in every pose, measured as the length
  of the intersection contour (Grigorev et al., *ContourCraft*, SIGGRAPH 2024).
- **Repair limbs.** Turn the arms and legs of a humanoid clip off the trunk and off each other, by the smallest
  rotation that clears their capsules.
- **Cloth chains.** A ring skirt of bone chains: layout, skin weights and a baked, collision-aware animation for it.

## The crease radius is the body's own

Two triangles that both lie within a radius of one joint at rest fold together at that joint under linear blend
skinning (a knee in deep flexion, an armpit, a finger curl), so a crossing between them is left out of the contour.
That radius is `CheckSettings.mannequin_crease_radius_m` (0.15 m) scaled to the body:

```
crease radius = mannequin_crease_radius_m x limb_radius_m(body) / MANNEQUIN_LIMB_RADIUS_M
```

- **Limb radius** (`model.limb_radius_m`): the median, weighted by skin area, of the distance from each skin point to
  its nearest bone (a segment from a joint to its parent joint). It reads the rest skin only, so it needs no skin
  weights and no bone names, and works on any skeleton. The median ignores the head's and the hands' share of the
  mesh. One number per body: the radius is the same at every joint.
- **Worn cloth is not the body.** Triangles of `cloth_materials` and `garment_materials` (a dressed character's
  garments, which are skinned over the body) and of a `non_crease_prefixes` chain are left out of the measure, with
  the bones that only they are skinned to. Crossings through them still count.
- **Calibration.** The mannequin is the Quaternius Universal Animation Library's Unreal-rigged mannequin
  (`UAL1_Standard.glb`, CC0). Its limb radius is 0.0663868 m (`MANNEQUIN_LIMB_RADIUS_M`), so its crease radius is
  0.15 m, the radius skinclip was sized with. A body k times as thick has k times the radius.
- **Why.** A heavy body's armpit fold lies further from its shoulder joint. On MPFB's heavy_muscular_male the fold
  between the upper arm and the trunk reaches 0.18 m from the shoulder joint; the fixed 0.15 m counted it as an arm
  through the torso (133 of 181 frames of a retargeted walk). That body's radius is 0.187 m. A thinner body has less
  (a slender body 0.148 m).
- **What it does not hide.** A scaled crease also leaves out the first few degrees of an arm swung in across the
  chest of a heavy body, where its skin only just meets the torso beside the shoulder; an arm through the torso still
  fails, with the contour named.
- `Figure.crease_radius_m` is the radius a figure's creases were cut with. `crease_zones` takes an absolute radius:
  pass it `body_crease_radius_m(...)`, not `mannequin_crease_radius_m`.

## The rule: numpy only

skinclip imports numpy and nothing else outside the standard library: no scipy, no bpy. It runs in Blender 5.2's
Python 3.13 (numpy 2.3), in a Kimodo MCP venv (3.11, numpy 2.4) and in a plain `python3` (3.11, numpy 1.25). The code
uses no numpy-2-only API.

numpy is **not declared** as a dependency, on purpose: blended puts its venv's site-packages ahead of Blender's own,
so a declared numpy wheel would shadow Blender's bundled numpy. Install the extra where there is no numpy yet:

```
python3 -m pip install -e '.[numpy]'    # or '.[numpy,dev]' for pytest
python3 -m pytest -q
```

## API

| Module | What it holds |
|---|---|
| `skinclip.quat` | xyzw quaternions over leading axes: `multiply`, `conjugate`, `rotate`, `exp_map`, `arc`, `from_matrix`, `twist`, `slerp`, `quat_matrix`, `trs_matrix` |
| `skinclip.gltf` | `read_glb`, `accessor`, `read_clips`, `write_glb`, `write_rotations(source, out, animation, keys)` |
| `skinclip.model` | `Clip`, `Skeleton`, `Figure`, `read_figure(name, path, settings)`, `crease_zones`, `welded_corners`, `limb_radius_m`, `body_crease_radius_m`, `bone_segments`, `skin_joint_parents`, `MANNEQUIN_LIMB_RADIUS_M` |
| `skinclip.pose` | `sample`, `node_worlds`, `joint_matrices`, `skin`, `clip_from_frames` |
| `skinclip.intersect` | `CheckSettings`, `pose_cut`, `check_clip`, `clip_cuts`, `ClipCheck`, `closest_points`, `segment_distance`, `contour_lengths`, `candidate_pairs` |
| `skinclip.humanoid` | `ROLES`, `UE5`, `MIXAMO`, `detect(names)` |
| `skinclip.capsules` | `Capsule`, `measure(figure, roles)`, `positions(figure, worlds, capsules)` |
| `skinclip.repair` | `repair(figure, roles, capsules, rot, root_translation, loop, half_spaces)`, `HalfSpace`, `RepairReport` |
| `skinclip.spec` | `RingSkirtSpec` (imports nothing, so a harness without numpy can name it) |
| `skinclip.cloth` | `RingSkirtSpec` (re-exported), `ring_skirt_layout`, `ring_skirt_weights`, `bake`, `chain_nodes` |
| `skinclip.testing` | `tube_humanoid(path, names, clip, girth)`: a skinned tube humanoid with a hand-through-torso clip, for tests (`girth` scales every tube's radius) |

Every array is numpy; quaternions are glTF order (x, y, z, w); lengths are metres.

## License

MIT.
