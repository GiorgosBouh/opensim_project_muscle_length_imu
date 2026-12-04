# NONAN hip coordinate mapping audit

Date: 2026-11-13

## Question

Can the historical NONAN mapping of Noraxon hip abduction and external
rotation into Gait2392 hip adduction and rotation be validated from the
available files?

## Source-export reconstruction

For all six eligible G03/B01 trials from each of the 29 participants, we read
the exported pelvis and right-thigh course, pitch, and roll channels and
constructed segment orientations with SciPy's intrinsic `ZYX` convention.
We formed the pelvis-relative-thigh orientation and decomposed it with SciPy's
extrinsic `zxy` Euler convention. The exported hip channels are reconstructed
as follows, with angles in degrees:

| Noraxon output channel | Reconstructed angle |
|---|---|
| Hip flexion | third (`y`) angle |
| Hip abduction | negative second (`x`) angle |
| Hip external rotation | first (`z`) angle |

Across the 174 trials, the median channel RMSEs were 3.9e-9, 8.1e-9, and
2.3e-8 degrees (flexion, abduction, external rotation); maximum channel RMSEs
were 5.9e-9, 1.3e-8, and 3.1e-8 degrees. The largest absolute residual was
1.1e-7 degrees, correlations were 1.0 in every trial, and median offsets were
below 1.1e-10 degrees. Detailed trial results are in
`nonan_hip_source_mapping_validation_all_174.csv`.

This is a strong numerical reconstruction of the *exported channel convention*
from other exported signals. It is an internal consistency check; it is not an
independent anatomical validation of the sensor frames.

## Target-model pose check

We perturbed each Gait2392 hip coordinate by +/-10 degrees from the model's
default initialized pose and computed the pelvis-relative-femur orientation
using the same extrinsic `zxy` decomposition and channel convention. The
isolated coordinate changes appeared in these reconstructed Noraxon channel
directions:

| Gait2392 coordinate increased by 10 degrees | Reconstructed channel change (flexion, abduction, external rotation) |
|---|---|
| `hip_flexion_r` | (0, 0, +10) degrees |
| `hip_adduction_r` | (0, -10, 0) degrees |
| `hip_rotation_r` | (+10, 0, 0) degrees |

Thus the nominally corresponding scalar labels do not line up by direct
transfer under this frame comparison. The NONAN release does not provide the
fixed orientation registration from the Noraxon sensor/anatomical frames to
the Gait2392 pelvis and femur frames, nor a paired known-pose trial that would
estimate it. A reliable transformation of the full three-dimensional
trajectory therefore cannot be identified from the available files alone.

## Decision for the revision

- Keep NONAN sagittal repeatability results as already analyzed.
- Do not use historical NONAN hip3D values as validated 3D inputs.
- Report the source-side decomposition reconstruction and its validation
  scope in Methods and the response to Referees 1.1 and 2.A.3.
- State that the source-to-Gait2392 frame registration is unavailable and
  leave the inferential 3D analyses excluded.

## Reproduction

The analysis scripts used for the 174-trial reconstruction and OpenSim
coordinate perturbation check are `check_nonan_hip_source_mapping_all_trials.py`
and `check_opensim_hip_pose.py` in this folder. The numerical output table is
also retained here. These scripts use the local data and OpenSim model paths
noted inside each script.
