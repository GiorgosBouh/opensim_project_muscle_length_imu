# Retrospective Gait2392 external static geometry benchmark

Written 2026-10-01, before the new Gait2392 length calculations. This is a
retrospective analysis plan, not a prospective preregistration. Earlier analyses
of these data with Raabe–Chaudhari models were already known.

## Scope

Test the unchanged Gait2392 muscle geometry used by the manuscript against
released 3D-ultrasound whole-MTU measurements. Primary muscle: right medial
gastrocnemius (`med_gas_r`); secondary anatomical control: lateral gastrocnemius
(`lat_gas_r`). Do not generalize to the other manuscript muscles. Include all
available GAS1/GAS2a/GAS2b/GAS3/GAS4/GAS5 postures for S01–S14. Document missing
measurements; do not exclude participants or postures based on observed agreement.

## Models and kinematics

Use the exact generic `gait2392_simbody.osim` from the existing gait analyses
(SHA256 234aa32be39f53a155165b20509f7365fc406a5c52e579babb5c40a244870c56).
Transfer the released generic Nordez models' three body scale factors per body
through OpenSim Model.scale, retaining Gait2392 attachments, paths, and joint
definitions. These factors come from marker-based scaling, not ultrasound
length fitting. Preserve all three factors because Nordez scaling is anisotropic;
the previous GAITEX donor scales were applied isotropically. This is the same
Gait2392 geometry, with a separately documented external scaling procedure.

Regenerate marker-only IK using the released scaled Nordez skeletal model and
the available intersection of the 20 previously selected markers, with equal
weights. Record marker errors, units, time range, and missing markers. Convert
angular degrees to radians explicitly. Audit knee, ankle, and subtalar coordinate
axes, and numerically compare tibia/talus/calcaneus transforms relative to the
femur between the scaled Gait2392 and donor model at the observed poses. If this
fails, resolve the mapping before interpreting lengths. Compute frame-wise
getLength values and average within each static recording. Ultrasound is used
only as an evaluation reference, with no parameter, offset, scale or lag fitting.

## Outcomes

Report signed bias and absolute error in millimeters and percentage of measured
length; within-participant across-posture correlation; and error in length
changes relative to the prespecified GAS1 reference (GAS1 omitted from change
error summaries). A change score removes a constant offset algebraically but
does not constitute independent evidence about absolute length. Show all
participant and posture results. Report measured/model across-posture ROM.

Use each participant's mean absolute error across available postures as a
participant outcome, then summarize by the median across participants. Compute
20,000 participant bootstrap resamples (seed 20261001) of that same estimand.
Also retain pooled observation summaries as clearly labeled descriptive metrics.
Compare the unchanged existing Nordez result as a software/data provenance check,
not as a competing model to be selected according to favorable performance.

## Relationship to GAITEX

Use the existing 54 paired natural-gait segments, 18 participants, resampled to
the same 101 points as the manuscript. Assess two-dimensional combinations of
knee flexion and ankle dorsiflexion. Report the fraction of IMU and optical
samples within the pooled convex hull of the 83 static configurations and the
distance to the nearest sampled configuration in angular degrees. Also report
coverage separately for each Nordez participant's hull. Hull inclusion is a
descriptive measure of angular overlap, not proof of validity inside a continuous
region, dynamic validation, or participant-matched validation. Keep explicit the
unmeasured effects of loading, contraction and tissue deformation.

## Manuscript constraints

Preserve main_11.tex structure, style and existing content. Add only concise
methods/results/interpretation and required data/ethics statements, with local
corrections where existing text would contradict the added analysis. Preserve
the seven existing figures. Keep source data, scripts and extended outputs in
reproducibility files, not an unsolicited supplementary manuscript.

## Amendment: coordinate convention audit, 2026-10-01

During the first angular-overlap check, after the static benchmark was computed,
we discovered that the existing GAITEX-to-Gait2392 pipeline copied the positive
flexion `knee_angle` values of GAITEX's walker knee into Gait2392, where flexion
is negative. A neutral-pose perturbation audit confirms the mismatch: +30 degrees
in the GAITEX model displaces the ankle posteriorly, while +30 degrees in
Gait2392 displaces it anteriorly; -30 degrees in Gait2392 restores flexion.
The prior natural-gait MTU metrics therefore require recalculation with explicit
knee sign conversion. This is a correction of a coordinate convention, not a
fit to ultrasound or selection based on improved agreement. The unchanged
Nordez static analysis already uses the correct negative-flexion convention.
Angular overlap will use anatomical flexion-positive angles in both datasets.
Correct affected manuscript numbers and figure values locally while preserving
the existing narrative and structure. Keep old results for traceability.

## Amendment: GAITEX phase-aligned sensitivity analysis, 2026-10-03

The fixed 1.5 s GAITEX windows begin at the start of each of the first three
labeled speed bouts and are not gait-phase aligned. To check whether the
IMU--optical waveform comparison depends on that choice, use all available
samples in the same bouts and define right gait cycles from heel-strike to the
next heel-strike. Estimate heel strike from a local maximum of the calcaneal
marker relative to the available posterior iliac marker midpoint in the global
anterior--posterior axis (50 mm prominence, 0.55 s minimum separation). Use the
mean of two forefoot markers to estimate toe-off as its relative anterior
minimum between 40% and 80% of the cycle. This is a kinematic estimate; no
force-plate event reference is available. Apply each event interval identically
to synchronized IMU and marker-only optical-IK outputs, resample to 101 points,
and calculate muscle-specific paired errors. Retain cycles of 0.55--2.0 s only
when required markers are present and missing samples do not exceed 1%. Exclude
a bout with fewer than three detectable heel strikes; do not tune events or
model parameters to improve waveform agreement. Summarize cycle metrics first
within each participant and muscle, then use participant-cluster bootstrap
intervals so repeated cycles do not act as independent participants. Scripts,
event audit, cycle metrics and summaries are in
`scripts/gaitex_cycle_analysis.py`, `scripts/summarize_gaitex_cycles.py`, and
`outputs/gaitex_cycle_analysis/`. This analysis tests sensitivity to event
alignment, not anatomical MTU accuracy.
