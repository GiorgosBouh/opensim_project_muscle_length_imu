"""Reaggregate the saved GAITEX and NONAN outputs for the reviewer requests.

This script operates on saved, corrected outputs from manuscript version -3.
It does not recompute OpenSim trajectories. GAITEX window and event-cycle
metrics are summarized with the same participant/segment hierarchy so that
the sampling comparison does not mix aggregation estimands.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(
    "/home/ilab/venv/"
    "OpenSim_Based_Estimation_of_Muscle_Tendon_Length_Trajectories_from_"
    "Commercial_IMU_Derived_Gait_Kinematics-3/analysis"
)
OUT = ROOT / "revision_reviewers_20261113"
SEED = 20261113
DRAWS = 20000


def summarize_gaitex():
    base = SOURCE / "nordez_gait2392/outputs"
    windows = pd.read_csv(base / "gaitex_corrected/gaitex_same_subject_mtu_metrics.csv")
    windows = windows.rename(columns={
        "rmse_m": "rmse_mm", "nrmse_pct_of_imu_rom": "nrmse_imu_pct",
        "corr": "correlation", "imu_rom_m": "imu_rom_mm",
        "omc_rom_m": "optical_rom_mm", "mean_bias_m": "bias_mm",
    })
    for c in ["rmse_mm", "imu_rom_mm", "optical_rom_mm", "bias_mm"]:
        windows[c] *= 1000
    cycles = pd.read_csv(base / "gaitex_cycle_analysis/cycle_metrics.csv")
    # First summarize cycle observations within each labeled segment; then use
    # the same segment -> participant -> participant/muscle hierarchy as windows.
    cycle_segment = cycles.groupby(
        ["subject", "segment_label", "muscle"], as_index=False
    ).agg(
        rmse_mm=("rmse_mm", "median"), nrmse_imu_pct=("nrmse_pct_of_imu_rom", "median"),
        correlation=("correlation", "median"), imu_rom_mm=("imu_rom_mm", "median"),
        optical_rom_mm=("optical_rom_mm", "median"), bias_mm=("mean_bias_mm", "median"),
        centered_rmse_mm=("centered_rmse_mm", "median"), n_cycles=("cycle_index", "count"),
    )
    windows["centered_rmse_mm"] = np.sqrt(np.maximum(windows.rmse_mm**2 - windows.bias_mm**2, 0))
    windows["n_cycles"] = np.nan
    rows = []
    for name, frame in [("fixed_1p5s", windows), ("complete_cycles", cycle_segment)]:
        frame = frame.copy()
        frame["nrmse_optical_pct"] = 100 * frame.rmse_mm / frame.optical_rom_mm
        frame["nrmse_mean_rom_pct"] = 100 * frame.rmse_mm / ((frame.imu_rom_mm + frame.optical_rom_mm) / 2)
        participant = frame.groupby(["subject", "muscle"], as_index=False).agg(
            **{c: (c, "median") for c in ["rmse_mm", "nrmse_imu_pct", "nrmse_optical_pct",
                "nrmse_mean_rom_pct", "correlation", "imu_rom_mm", "optical_rom_mm",
                "bias_mm", "centered_rmse_mm"]}
        )
        participant["sampling"] = name
        participant.to_csv(OUT / f"gaitex_{name}_participant_muscle.csv", index=False)
        # Participant-cluster percentile intervals; the pooled point estimand is
        # the median of participant-by-muscle medians.
        rng = np.random.default_rng(SEED)
        subjects = participant.subject.unique()
        boot_idx = rng.integers(0, len(subjects), size=(DRAWS, len(subjects)))
        for metric in ["rmse_mm", "nrmse_imu_pct", "nrmse_optical_pct", "nrmse_mean_rom_pct",
                       "correlation", "imu_rom_mm", "optical_rom_mm", "bias_mm", "centered_rmse_mm"]:
            values = participant[metric].to_numpy().reshape(len(subjects), -1)
            boot = np.median(values[boot_idx], axis=(1, 2))
            rows.append(dict(sampling=name, muscle="ALL", metric=metric,
                median=float(np.median(values)), ci_low=float(np.quantile(boot, .025)),
                ci_high=float(np.quantile(boot, .975)), n_participants=len(subjects)))
        for muscle, group in participant.groupby("muscle"):
            vals = group.set_index("subject").reindex(subjects)
            for metric in ["rmse_mm", "nrmse_imu_pct", "nrmse_optical_pct", "nrmse_mean_rom_pct",
                           "correlation", "imu_rom_mm", "optical_rom_mm", "bias_mm", "centered_rmse_mm"]:
                x = vals[metric].to_numpy(float)
                boot = np.median(x[boot_idx], axis=1)
                rows.append(dict(sampling=name, muscle=muscle, metric=metric,
                    median=float(np.median(x)), ci_low=float(np.quantile(boot, .025)),
                    ci_high=float(np.quantile(boot, .975)), n_participants=len(x)))
    pd.DataFrame(rows).to_csv(OUT / "gaitex_consistent_aggregation_summary.csv", index=False)
    # Participant-distribution and muscle ordering diagnostics.
    p = pd.concat([
        pd.read_csv(OUT / "gaitex_fixed_1p5s_participant_muscle.csv"),
        pd.read_csv(OUT / "gaitex_complete_cycles_participant_muscle.csv")
    ], ignore_index=True)
    p.to_csv(OUT / "gaitex_participant_muscle_comparison.csv", index=False)
    by = p.groupby(["sampling", "muscle"], as_index=False).agg(
        rmse_mm_median=("rmse_mm", "median"), rmse_mm_q1=("rmse_mm", lambda x: x.quantile(.25)),
        rmse_mm_q3=("rmse_mm", lambda x: x.quantile(.75)),
        imu_rom_mm_median=("imu_rom_mm", "median"), optical_rom_mm_median=("optical_rom_mm", "median"),
        nrmse_imu_median=("nrmse_imu_pct", "median"), nrmse_optical_median=("nrmse_optical_pct", "median"),
        nrmse_mean_rom_median=("nrmse_mean_rom_pct", "median"),
        correlation_median=("correlation", "median"), centered_rmse_median=("centered_rmse_mm", "median"),
        n_participants=("subject", "nunique"))
    by.to_csv(OUT / "gaitex_by_muscle_metrics.csv", index=False)
    return {"fixed_window_rows": len(windows), "cycle_rows": len(cycles),
            "cycle_segment_rows": len(cycle_segment), "n_participants": int(windows.subject.nunique()),
            "n_muscles": int(windows.muscle.nunique()), "bootstrap_draws": DRAWS,
            "estimand": "participant-level median across segment summaries, pooled as median participant-muscle; participant-cluster bootstrap"}


def icc_a1(x):
    """Two-way random-effects absolute-agreement single-measure ICC(A,1)."""
    x = np.asarray(x, float)
    n, k = x.shape
    grand = x.mean()
    row_means, col_means = x.mean(axis=1), x.mean(axis=0)
    ssr = k * np.sum((row_means - grand) ** 2)
    ssc = n * np.sum((col_means - grand) ** 2)
    sse = np.sum((x - row_means[:, None] - col_means[None, :] + grand) ** 2)
    msr, msc, mse = ssr/(n-1), ssc/(k-1), sse/((n-1)*(k-1))
    icc = (msr-mse) / (msr + (k-1)*mse + k*(msc-mse)/n)
    sem = np.sqrt(max(mse, 0.0))
    return float(icc), float(sem), float(sem * 1.96 * np.sqrt(2))


def icc_1_1(x):
    """One-way random absolute-agreement ICC for single trial observations."""
    x = np.asarray(x, float)
    n, k = x.shape
    row_means = x.mean(axis=1)
    grand = x.mean()
    msb = k * np.sum((row_means - grand) ** 2) / (n - 1)
    msw = np.sum((x - row_means[:, None]) ** 2) / (n * (k - 1))
    icc = (msb - msw) / (msb + (k - 1) * msw)
    sem = np.sqrt(max(msw, 0.0))
    return float(icc), float(sem), float(sem * 1.96 * np.sqrt(2))


def summarize_nonan():
    daily = pd.read_csv(SOURCE / "nonan_corrected/outputs/daily_waveforms.csv")
    daily = daily[daily.condition.eq("sagittal")]
    metrics = []
    participant_rows = []
    for (subject, day, muscle), g in daily.groupby(["subject", "day", "muscle"]):
        g = g.sort_values("phase")
        y = g.length_m.to_numpy() * 1000
        peak_i = int(np.argmax(y))
        metrics.append(dict(subject=subject, day=day, muscle=muscle, rom_mm=float(np.ptp(y)),
            peak_length_mm=float(np.max(y)), peak_timing_pct=float(g.phase.iloc[peak_i])))
    m = pd.DataFrame(metrics)
    m.to_csv(OUT / "nonan_daily_summary_metrics.csv", index=False)
    boot_rng = np.random.default_rng(SEED + 1)
    out = []
    for muscle, g in m.groupby("muscle"):
        ids = np.sort(g.subject.unique())
        wide_by_metric = {}
        for metric in ["rom_mm", "peak_length_mm", "peak_timing_pct"]:
            w = g.pivot(index="subject", columns="day", values=metric).reindex(ids)
            x = w[["D01", "D02"]].to_numpy(float)
            icc, sem, mdc = icc_a1(x)
            differences = x[:, 1] - x[:, 0]
            person_mean = x.mean(axis=1)
            idx = boot_rng.integers(0, len(ids), size=(DRAWS, len(ids)))
            boot_icc = np.array([icc_a1(x[ii])[0] for ii in idx])
            boot_sem = np.array([icc_a1(x[ii])[1] for ii in idx])
            boot_mdc = 1.96*np.sqrt(2)*boot_sem
            out.append(dict(muscle=muscle, metric=metric, n_participants=len(ids),
                icc_a_1=icc, icc_ci_low=float(np.nanquantile(boot_icc,.025)),
                icc_ci_high=float(np.nanquantile(boot_icc,.975)), sem=sem,
                sem_ci_low=float(np.nanquantile(boot_sem,.025)), sem_ci_high=float(np.nanquantile(boot_sem,.975)),
                mdc95=mdc, mdc95_ci_low=float(np.nanquantile(boot_mdc,.025)),
                mdc95_ci_high=float(np.nanquantile(boot_mdc,.975)),
                mean_day_difference=float(np.mean(differences)),
                median_absolute_day_difference=float(np.median(np.abs(differences))),
                absolute_difference_q1=float(np.quantile(np.abs(differences),.25)),
                absolute_difference_q3=float(np.quantile(np.abs(differences),.75)),
                between_participant_sd=float(np.std(person_mean,ddof=1)),
                median_abs_day_diff_over_between_person_sd=float(np.median(np.abs(differences))/np.std(person_mean,ddof=1))))
            for i, sid in enumerate(ids):
                participant_rows.append(dict(subject=sid, muscle=muscle, metric=metric,
                    day1=float(x[i,0]), day2=float(x[i,1]), difference=float(differences[i]),
                    absolute_difference=float(abs(differences[i])), participant_mean=float(person_mean[i])))
    pd.DataFrame(out).to_csv(OUT / "nonan_repeatability_icc_sem_mdc_by_muscle.csv", index=False)
    pd.DataFrame(participant_rows).to_csv(OUT / "nonan_repeatability_participant_distributions.csv", index=False)
    trial = pd.read_csv(SOURCE / "nonan_corrected/outputs/trial_rom.csv")
    trial.to_csv(OUT / "nonan_single_trial_rom_source.csv", index=False)
    # Reconstruct six single-trial cycle-mean waveforms per participant and
    # muscle from versioned caches; order is six repeat occasions (3 days x 2).
    muscles = ["glut_med1_r", "rect_fem_r", "vas_lat_r", "tib_ant_r", "soleus_r",
               "med_gas_r", "semimem_r", "semiten_r", "bifemlh_r", "bifemsh_r"]
    cache_dir = SOURCE / "nonan_corrected/outputs/cache"
    trial_metrics = []
    for path in sorted(cache_dir.glob("S*_D0[12]_[123].npz")):
        stem = path.stem
        subject, day, trial_id = stem.split("_")
        with np.load(path) as cache:
            waves = cache["waves"][0] * 1000.0  # sagittal trial-mean cycles, mm
        for j, muscle in enumerate(muscles):
            y = waves[:, j]
            trial_metrics.append(dict(subject=subject, day=day, trial=int(trial_id),
                muscle=muscle, rom_mm=float(np.ptp(y)), peak_length_mm=float(np.max(y)),
                peak_timing_pct=float(np.argmax(y))))
    tm = pd.DataFrame(trial_metrics)
    tm.to_csv(OUT / "nonan_single_trial_metrics.csv", index=False)
    trial_repeatability = []
    participant_trial_rows = []
    for muscle, g in tm.groupby("muscle"):
        ids = np.sort(g.subject.unique())
        for metric in ["rom_mm", "peak_length_mm", "peak_timing_pct"]:
            wide = g.pivot(index="subject", columns=["day", "trial"], values=metric).reindex(ids)
            wide = wide.reindex(columns=[(d, t) for d in ["D01", "D02"] for t in [1, 2, 3]])
            x = wide.to_numpy(float)
            icc, sem, mdc = icc_1_1(x)
            boot_idx = boot_rng.integers(0, len(ids), size=(DRAWS, len(ids)))
            boot_vals = np.asarray([icc_1_1(x[ii]) for ii in boot_idx])
            within, between = [], []
            for i, sid in enumerate(ids):
                d1, d2 = x[i, :3], x[i, 3:]
                within.append(np.mean([abs(d1[a]-d1[b]) for a in range(3) for b in range(a+1,3)] +
                                      [abs(d2[a]-d2[b]) for a in range(3) for b in range(a+1,3)]))
                between.append(float(np.mean(np.abs(d2[:,None] - d1[None,:]))))
                participant_trial_rows.append(dict(subject=sid, muscle=muscle, metric=metric,
                    within_day_mean_pairwise_abs_difference=within[-1],
                    between_day_mean_cross_trial_abs_difference=between[-1],
                    day1_trial_mean=float(d1.mean()), day2_trial_mean=float(d2.mean())))
            trial_repeatability.append(dict(muscle=muscle, metric=metric, n_participants=len(ids),
                icc_1_1=icc, icc_ci_low=float(np.nanquantile(boot_vals[:,0],.025)),
                icc_ci_high=float(np.nanquantile(boot_vals[:,0],.975)), sem=sem,
                sem_ci_low=float(np.nanquantile(boot_vals[:,1],.025)),
                sem_ci_high=float(np.nanquantile(boot_vals[:,1],.975)), mdc95=mdc,
                mdc95_ci_low=float(np.nanquantile(boot_vals[:,2],.025)),
                mdc95_ci_high=float(np.nanquantile(boot_vals[:,2],.975)),
                median_within_day_abs_difference=float(np.median(within)),
                median_between_day_cross_trial_abs_difference=float(np.median(between)),
                participant_cluster_ci_within_low=float(np.quantile([np.median(np.asarray(within)[ii]) for ii in boot_idx],.025)),
                participant_cluster_ci_within_high=float(np.quantile([np.median(np.asarray(within)[ii]) for ii in boot_idx],.975)),
                participant_cluster_ci_between_low=float(np.quantile([np.median(np.asarray(between)[ii]) for ii in boot_idx],.025)),
                participant_cluster_ci_between_high=float(np.quantile([np.median(np.asarray(between)[ii]) for ii in boot_idx],.975))))
    pd.DataFrame(trial_repeatability).to_csv(OUT / "nonan_single_trial_icc_sem_mdc_by_muscle.csv", index=False)
    pd.DataFrame(participant_trial_rows).to_csv(OUT / "nonan_single_trial_participant_distributions.csv", index=False)
    return {"n_participants": int(m.subject.nunique()), "n_muscles": int(m.muscle.nunique()),
        "daily_metric_rows": len(m), "icc": "two-way random absolute agreement, single measure, computed on 3-trial daily mean waveforms; participant-cluster percentile bootstrap",
        "sem": "sqrt(ICC(A,1) ANOVA residual mean square)", "mdc95": "1.96*sqrt(2)*SEM",
        "single_trial_rom_source_rows": len(trial), "single_trial_waveform_metrics": len(tm),
        "single_trial_icc": "one-way random, absolute-agreement ICC(1,1) over six single-trial mean-cycle waveforms per participant; participant-cluster percentile bootstrap"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"gaitex": summarize_gaitex(), "nonan": summarize_nonan(),
               "source_project": str(SOURCE), "seed": SEED}
    (OUT / "reviewer_metric_reaggregation_summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
