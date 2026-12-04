# Retrospective reliability extension

Analysis specified before computing the expanded results on 29 September 2026.
This is a retrospective analysis plan, not prospective preregistration.

NONAN: include all ten locally available participants with three G03/B01 trials
on both days (S135, S136, S138, S140, S142, S143, S145, S146, S154, S156).
This availability sample is not the entire released cohort. Use all contact-defined
cycles accepted by the existing pipeline, without outcome-based exclusions.
Compute full-frame lengths with the same generic model, separately using the
sagittal mapping and the retained historical hip3D mapping. The latter directly
assigns exported hip abduction to model adduction and external rotation to model
rotation; it is a sensitivity condition, not independently validated anatomy.
Average cycles within trials and weight the three trial averages equally per day.
Report pooled participant-muscle medians and participant-cluster bootstrap intervals
for exactly that same estimand (20,000 draws). Report absolute RMSE as well as
correlation and NRMSE, and all muscle results.

GAITEX: reproduce the existing 54 natural-gait comparisons first. Then replace
individual right-hip coordinates in the IMU stream with the optical counterparts,
and all three together. These hybrid inputs diagnose coordinate dependence and
are not usable as an IMU-only method. Also set frontal/transverse hip coordinates
to zero in both streams as a restricted-model diagnostic. Use unchanged time
alignment and fixed original IMU ROM denominators for comparable errors. Report
all conditions and muscles, without selecting a best mapping for validation.

Do not interpret NONAN repeated-day repeatability as independent accuracy or clinical validation.
