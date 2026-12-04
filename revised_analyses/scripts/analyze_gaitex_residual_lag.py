from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/gaitex"
OPT = Path(os.environ.get("GAITEX_OPTICAL_IK_DIR", ROOT / "inputs/gaitex/optical_ik"))
IMU_ROOT = Path(os.environ.get("GAITEX_DATA_DIR", ROOT / "data/gaitex"))

def read_mot(path):
    lines = path.read_text(errors="replace").splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    return pd.read_csv(path, sep=r"\s+", skiprows=end + 1, engine="python")

def corr(a, b):
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])

rows = []
for op in sorted(OPT.glob("*_optical_ik.mot")):
    parts = op.name.split("_")
    subject, task, variant = parts[0], parts[1], parts[2]
    imu_path = IMU_ROOT / subject / "ng/ik_imus/results_imu_ik" / f"ik_segment_registered_imu_data_{subject}_ng.mot"
    optical = read_mot(op)
    imu = read_mot(imu_path)
    t = optical["time"].to_numpy(float)
    ti = imu["time"].to_numpy(float)
    for joint, opt_col, imu_col, sign in [
        ("hip_flexion", "hip_flexion_r", "hip_flexion_r", 1),
        ("knee_flexion", "knee_angle_r", "knee_angle_r", -1),
        ("ankle", "ankle_angle_r", "ankle_angle_r", 1),
    ]:
        y = sign * optical[opt_col].to_numpy(float)
        x = sign * imu[imu_col].to_numpy(float)
        x0 = np.interp(t, ti, x)
        r0 = corr(x0, y)
        best = (r0, 0.0)
        for lag in np.arange(-0.20, 0.2001, 0.01):
            valid = (t + lag >= ti[0]) & (t + lag <= ti[-1])
            if valid.sum() < 50:
                continue
            shifted = np.interp(t[valid] + lag, ti, x)
            score = corr(shifted, y[valid])
            if np.isfinite(score) and (not np.isfinite(best[0]) or score > best[0]):
                best = (score, float(lag))
        rows.append({"subject": subject, "segment": variant, "joint": joint,
                     "lag_applied_to_imu_s": best[1], "corr_zero_lag": r0,
                     "corr_best_lag": best[0], "corr_gain": best[0] - r0})

out = pd.DataFrame(rows)
out.to_csv(OUT / "gaitex_residual_lag_by_segment.csv", index=False)
summary = out.groupby("joint").agg(
    n=("lag_applied_to_imu_s", "count"),
    median_lag_s=("lag_applied_to_imu_s", "median"),
    median_abs_lag_s=("lag_applied_to_imu_s", lambda x: float(np.median(np.abs(x)))),
    median_zero_lag_corr=("corr_zero_lag", "median"),
    median_best_lag_corr=("corr_best_lag", "median"),
    median_corr_gain=("corr_gain", "median"),
).reset_index()
summary.to_csv(OUT / "gaitex_residual_lag_summary.csv", index=False)
print(summary.to_string(index=False))
