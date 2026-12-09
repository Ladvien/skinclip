# Changelog

## 0.2.0

Breaking: the crease zone is the body's own.

- **Renamed** `CheckSettings.crease_radius_m` to `mannequin_crease_radius_m` (still 0.15 m). It is the crease radius
  of the calibration mannequin; a body's own is that times its limb radius over the mannequin's. A caller that passed
  `settings.crease_radius_m` to `crease_zones` passes `body_crease_radius_m(...)` now.
- **New measure** `model.limb_radius_m`: the area-weighted median distance from the skin to its nearest bone, read
  from the rest skin. `model.body_crease_radius_m` turns it into the crease radius. The calibration is the Unreal
  mannequin of the Quaternius Universal Animation Library, 0.0663868 m, which gets 0.15 m back
  (`MANNEQUIN_LIMB_RADIUS_M`). One radius per body, the same at every joint; there is no fixed 0.15 m left.
- `read_figure` measures the body and cuts its crease zones with that radius; `Figure.crease_radius_m` holds it
  (a new field of `Figure`, before `clips`).
- **Worn cloth is not the body:** triangles of `cloth_materials`, the new `CheckSettings.garment_materials` and a
  `non_crease_prefixes` chain are left out of the measure, with the bones only they are skinned to
  (`model.skin_joint_parents` and `bone_segments` find the bones). A figure with no body triangle, or no bone, is
  refused by name.
- Effect on MPFB bodies (golem_mcp #373), the radius in metres: heavy_muscular_male 0.187, old_heavy_male 0.185,
  heavy_female 0.175, stocky_male 0.168, default_male 0.153, tall_thin_male 0.148. On heavy_muscular_male's retargeted
  walk, the frames whose upper-arm x trunk contour alone fails go from 133 of 181 to 0.
- `testing.tube_humanoid` takes `girth`, a scale of every tube's radius (1.0 is the figure as before).

## 0.1.2 and earlier

See the git history.
