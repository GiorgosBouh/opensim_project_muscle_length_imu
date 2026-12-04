# Revised analysis reproducibility files

This directory contains code, analysis plans, and compact participant-level outputs supporting the revised manuscript analyses. It supplements the original workflow and two-participant NONAN examples already present at the repository root.

## Included analyses

1. **Expanded NONAN repeated-day analysis:** eligibility screening, selective retrieval manifest, corrected sagittal Gait2392 analysis for 29 eligible participants, participant-level repeated-day and single-trial reliability summaries, and the hip-coordinate convention audit.
2. **GAITEX paired-modality and coordinate diagnostics:** complete-cycle and fixed-window participant-level comparisons, muscle-level errors and ranges, the coordinate-substitution diagnostic, and residual-lag analysis.
3. **Nordez static Gait2392 benchmark:** the retrospective protocol and participant/posture outputs for the 14-participant, 83-recording static 3D-ultrasound comparison.

The original raw NONAN, GAITEX, and Nordez data are not redistributed here. Obtain them from the public sources listed in [`DATA_SOURCES.md`](DATA_SOURCES.md), and check their terms before use. Derived outputs in `outputs/` are included so the reported summaries can be inspected without downloading the raw datasets.

## Layout

```text
revised_analyses/
├── README.md
├── DATA_SOURCES.md
├── METHODS.md
├── inputs/
├── plans/
├── scripts/
└── outputs/{nonan,gaitex,nordez}/
```

For GitHub distribution, the complete directory is also supplied as
`reproducibility_bundle.zip.base64`. Decode and extract it from the repository
root with:

```bash
base64 --decode revised_analyses/reproducibility_bundle.zip.base64 > revised_analyses/reproducibility_bundle.zip
unzip -o revised_analyses/reproducibility_bundle.zip -d revised_analyses
```

The compact archive omits only `outputs/nordez/coverage_by_sample.csv`, a
large per-sample angular-coverage table; the participant and hull-level
coverage summaries are included.

## Software

- Python 3.10 or later
- OpenSim Python API 4.5 for model-based calculations
- NumPy, pandas, SciPy, and Matplotlib for processing and summaries

The original repository's `environment.yml` and `requirements.txt` describe the baseline workflow. OpenSim is distributed separately from the PyPI packages.

## Reproduction order

1. Download the source datasets and arrange them as described in `DATA_SOURCES.md`.
2. Run `scripts/screen_nonan_release.py` against the NONAN trial-characteristics file to reproduce the eligible-participant screen.
3. Run `scripts/fetch_eligible_nonan_trials.py` with the Figshare article metadata and target data directory to retrieve the six required trial CSV members per eligible participant. Verify the archive checksums/ZIP CRCs before analysis.
4. Run `scripts/recompute_nonan_29.py` with the public trial files and Gait2392 model. The script generates daily waveforms and the principal repeated-day summary. Run the two `check_nonan_hip_source_mapping_*.py` audits separately; they test source-channel reconstruction and do not validate the transfer into Gait2392.
5. Run `scripts/recompute_gaitex.py` for the paired GAITEX kinematic streams and coordinate conditions, then `scripts/summarize_gaitex.py`. The corrected knee sign is applied; source and target knee geometries remain different. `scripts/analyze_gaitex_residual_lag.py` reproduces the residual timing check.
6. Run `scripts/prepare_inputs.py`, `scripts/compute_benchmark.py`, and `scripts/summarize_benchmark.py` for the Nordez static benchmark. Keep the public inputs in the paths specified in `METHODS.md` or edit the input-root constants before running.
7. `scripts/summarize_reviewer_requested_metrics.py` creates the consistent participant-level reaggregation tables. It requires the already generated GAITEX and NONAN analysis outputs described in its header.

Some scripts retain project-relative input assumptions from the analysis workspace. Set the documented input paths in each script to the locations where the public datasets were downloaded. No script should be interpreted as producing direct in-vivo muscle length measurements.

## Scope and limits

NONAN hip-channel source decomposition is numerically reproducible, but the released documentation does not identify the fixed registration between the Noraxon sensor/anatomical frames and Gait2392 pelvis/femur frames. Accordingly, no validated NONAN three-dimensional hip transfer is asserted. The Nordez comparison is static and covers medial and lateral gastrocnemius only. GAITEX is paired-modality model-output agreement, not direct dynamic anatomical ground truth.

`plans/Retrospective_reliability_extension_protocol.md` records the earlier ten-participant analysis plan, written before the 29-participant expansion. Its original availability-sample scope and historical hip3D sensitivity condition are superseded by the NONAN eligibility expansion and hip-mapping audit included here. `plans/Nordez_Gait2392_protocol.md` documents the static benchmark plan.

## Historical materials

The existing repository root retains the original processing workflow and its two-participant NONAN examples. This `revised_analyses/` directory records the later analyses and corrections; results from the earlier work should not be mixed with the revised estimates without checking the analysis version and coordinate convention.
