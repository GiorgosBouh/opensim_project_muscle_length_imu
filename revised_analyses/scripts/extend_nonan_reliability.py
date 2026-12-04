"""Expand NONAN to all ten locally available paired-day participants."""
from __future__ import annotations
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import analyze_nonan_between_day as old

OUT = Path(__file__).resolve().parents[1] / "outputs"
SUBJECTS = ["S135", "S136", "S138", "S140", "S142", "S143", "S145", "S146", "S154", "S156"]
CONDITIONS = ["sagittal", "legacy_hip3d"]

def process(key):
    from recompute_nonan import process as corrected_process
    return corrected_process(key)

def estimate(frame, column, rng):
    # Resample complete participants; retain all their muscle observations.
    groups = [g[column].to_numpy() for _,g in frame.groupby("subject", sort=True)]
    values = np.stack(groups)
    indices = rng.integers(0,len(values),size=(20000,len(values)))
    draws = np.median(values[indices].reshape(20000,-1),axis=1)
    return {"median": float(np.median(values)),
            "ci95": np.quantile(draws,[.025,.975]).tolist()}

def summarize():
    scope, trials, daily, pairs = [], [], [], []
    for subject in SUBJECTS:
        daymeans = {}
        for day in ["D01","D02"]:
            arrays = []
            for trial in [1,2,3]:
                with np.load(OUT/"cache"/f"{subject}_{day}_{trial}.npz") as data:
                    wave = data["waves"]
                    arrays.append(wave)
                    scope.append(dict(subject=subject,day=day,trial=trial,
                                      frames=int(data["frames"]),cycles=int(data["cycles"])))
                    for c,condition in enumerate(CONDITIONS):
                        for j,muscle in enumerate(old.base.ALL_MUSCLES):
                            trials.append(dict(subject=subject,day=day,trial=trial,
                                condition=condition,muscle=muscle,rom_m=float(np.ptp(wave[c,:,j]))))
            daymeans[day] = np.mean(arrays,axis=0)
            for c,condition in enumerate(CONDITIONS):
                for j,muscle in enumerate(old.base.ALL_MUSCLES):
                    for k,length in enumerate(daymeans[day][c,:,j]):
                        daily.append(dict(subject=subject,day=day,condition=condition,
                                          muscle=muscle,phase=k,length_m=length))
        for c,condition in enumerate(CONDITIONS):
            for j,muscle in enumerate(old.base.ALL_MUSCLES):
                a,b = daymeans["D01"][c,:,j],daymeans["D02"][c,:,j]
                rmse = np.sqrt(np.mean((b-a)**2))
                pairs.append(dict(subject=subject,condition=condition,muscle=muscle,
                    absolute_rom_difference_pct=abs(np.ptp(b)-np.ptp(a))/np.ptp(a)*100,
                    correlation=np.corrcoef(a,b)[0,1],nrmse_pct=rmse/np.ptp(a)*100,
                    rmse_mm=rmse*1000))
    paired = pd.DataFrame(pairs)
    trialdf = pd.DataFrame(trials)
    cv = trialdf.groupby(["subject","day","condition","muscle"]).rom_m.agg(["mean","std"]).reset_index()
    cv["cv_pct"] = cv["std"]/cv["mean"]*100
    rng=np.random.default_rng(20260929)
    summaries={}
    bymuscle=[]
    for condition in CONDITIONS:
        frame=paired.loc[paired.condition==condition]
        summaries[condition] = {col:estimate(frame,col,rng) for col in
            ["absolute_rom_difference_pct","correlation","nrmse_pct","rmse_mm"]}
        summaries[condition]["within_day_cv_pct"] = {
            day:estimate(cv.loc[(cv.condition==condition)&(cv.day==day)],"cv_pct",rng)
            for day in ["D01","D02"]}
        for muscle,g in frame.groupby("muscle"):
            for col in ["absolute_rom_difference_pct","correlation","nrmse_pct","rmse_mm"]:
                est=estimate(g,col,rng)
                bymuscle.append(dict(condition=condition,muscle=muscle,metric=col,
                    median=est["median"],low=est["ci95"][0],high=est["ci95"][1]))
    pd.DataFrame(scope).to_csv(OUT/"trial_scope.csv",index=False)
    trialdf.to_csv(OUT/"trial_rom.csv",index=False)
    cv.to_csv(OUT/"within_day_cv.csv",index=False)
    paired.to_csv(OUT/"between_day.csv",index=False)
    pd.DataFrame(daily).to_csv(OUT/"daily_waveforms.csv",index=False)
    pd.DataFrame(bymuscle).to_csv(OUT/"by_muscle.csv",index=False)
    result=dict(participants=SUBJECTS,trials=len(scope),
                cycles=sum(r["cycles"] for r in scope),frames=sum(r["frames"] for r in scope),
                estimand="Pooled median of participant-muscle observations; complete participant cluster bootstrap",
                results=summaries)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)

def main():
    from recompute_nonan import main as corrected_main
    corrected_main()

if __name__ == "__main__":
    main()
