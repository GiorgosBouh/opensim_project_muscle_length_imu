# Analysis methods and reproducibility notes

This note describes the revised analyses represented in this directory. The NONAN and GAITEX reanalyses are retrospective. The Nordez protocol was written before its Gait2392 benchmark calculations, but is not a prospective clinical preregistration.

## NONAN expanded repeated-day analysis

The release trial-characteristics table was screened using the data owner's `healthy`, `full_trial`, `contacts`, and `lower_body` flags. A participant was retained only when all six requested G03/B01 trials (T01–T03 on D01 and D02) passed. This yielded 29 of 41 release participants. The six target CSV members per participant were selectively retrieved; the included manifest documents those downloads and checks. The analysis used corrected right-leg sagittal Gait2392 kinematics, ten right lower-limb MTUs, three trial-mean waveforms per day, and contact-defined gait cycles. Participant is the inferential unit; cycles and trials are repeated observations. Summary uncertainty was estimated by participant-cluster bootstrap.

The positive-flexion Noraxon knee channel was sign-reversed for Gait2392. The hip source-channel decomposition was checked against exported segment orientations. That verifies reconstruction of the source channels only. Because the fixed frame registration needed to transfer the three-dimensional angles into Gait2392 is not released, the manuscript excludes the historical NONAN hip3D mapping from inferential claims.

## GAITEX paired-modality and coordinate diagnostics

The complete-cycle comparison uses marker-derived heel-strike intervals from 53 of the 54 natural-gait bouts, applied to the synchronized inertial and optical streams and resampled to 101 phase points. These are kinematic events, not force-plate-validated events. The fixed 1.5-second comparison is retained as a sensitivity analysis and is reaggregated with the same participant-level hierarchy. The right knee sign is converted to the Gait2392 flexion convention. That sign conversion does not make the source three-coordinate oblique knee geometrically equivalent to Gait2392's one-coordinate knee.

Coordinate substitutions change one optical-derived hip coordinate while holding the other paired inputs fixed, then recompute the model-based MTU estimates. This is an input-sensitivity diagnostic; optical substitutions are not an IMU-only correction or a validated mapping. Participant-cluster summaries and paired contrasts are in `outputs/gaitex/`.

## Nordez static Gait2392 benchmark

The benchmark covers 14 participants and 83 available static records across the released posture set. The unchanged generic Gait2392 muscle paths are evaluated after transferring the released marker-based body scale factors. No ultrasound fitting is used. Outcomes include signed and absolute length differences, within-participant posture ordering, and GAS1-referenced change error. The analysis is limited to medial and lateral gastrocnemius in the measured static poses; it does not test dynamic gait accuracy or the remaining modeled muscles. The detailed analysis protocol is in `plans/Nordez_Gait2392_protocol.md`.

## Consistent aggregation and timing

GAITEX fixed-window and complete-cycle metrics are summarized first within participant and muscle, then pooled across participants. Participant-cluster bootstrap intervals preserve participant as the resampling unit. Residual lag is scanned over the range and step size reported in the analysis script. The outputs in this folder are the results used for the revised reporting; raw recordings and large intermediate trajectories are intentionally not included.
