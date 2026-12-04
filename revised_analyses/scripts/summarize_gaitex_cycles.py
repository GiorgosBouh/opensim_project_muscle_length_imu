"""Participant-cluster summaries of marker-event-defined gait-cycle agreement."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/gaitex_cycle_analysis'
SEED=20261003
DRAWS=20000

def bootstrap_median(values,rng):
    values=np.asarray(values,float)
    idx=rng.integers(0,len(values),size=(DRAWS,len(values)))
    estimates=np.median(values[idx],axis=1)
    return [float(x) for x in np.quantile(estimates,[.025,.975])]

def main():
    raw=pd.read_csv(OUT/'cycle_metrics.csv')
    quality=pd.read_csv(OUT/'event_detection_quality.csv')
    cycles=raw.drop_duplicates(['subject','segment_label','cycle_index'])
    participants=raw.groupby(['subject','muscle'],as_index=False).agg(
        n_cycles=('cycle_index','count'),median_rmse_mm=('rmse_mm','median'),
        median_nrmse_pct=('nrmse_pct_of_imu_rom','median'),
        median_correlation=('correlation','median'),
        median_centered_rmse_mm=('centered_rmse_mm','median'),
        median_bias_mm=('mean_bias_mm','median'),
        median_imu_rom_mm=('imu_rom_mm','median'))
    participants.to_csv(OUT/'participant_metrics.csv',index=False)
    rng=np.random.default_rng(SEED)
    summaries=[]
    for muscle,g in participants.groupby('muscle',sort=True):
        row={'muscle':muscle,'n_participants':int(g.subject.nunique()),
             'n_cycles':int(g.n_cycles.sum())}
        for metric in ['median_rmse_mm','median_nrmse_pct','median_correlation',
                       'median_centered_rmse_mm','median_bias_mm','median_imu_rom_mm']:
            vals=g[metric].dropna().to_numpy()
            row[metric]=float(np.median(vals))
            row[metric+'_ci95']=bootstrap_median(vals,rng)
        summaries.append(row)
    overall={}
    for metric in ['median_rmse_mm','median_nrmse_pct','median_correlation',
                   'median_centered_rmse_mm','median_bias_mm','median_imu_rom_mm']:
        wide=participants.pivot(index='subject',columns='muscle',values=metric).sort_index()
        vals=wide.to_numpy()
        idx=rng.integers(0,len(wide),size=(DRAWS,len(wide)))
        boot=np.median(vals[idx].reshape(DRAWS,-1),axis=1)
        overall[metric]=dict(median=float(np.median(vals)),
            ci95=[float(x) for x in np.quantile(boot,[.025,.975])],
            n_participants=int(len(wide)),n_participant_muscle_summaries=int(vals.size),
            estimand='Median across participant-by-muscle medians; bootstrap resamples participants as clusters.')
    valid_cycles=cycles.merge(quality[['subject','segment_label','status']],on=['subject','segment_label'])
    event_summary=dict(n_bouts=len(quality),n_bouts_with_events=int((quality.status=='ok').sum()),
        n_bouts_excluded=int((quality.status!='ok').sum()),n_participants=int(quality.subject.nunique()),
        detected_cycles=int(len(cycles)),median_cycle_duration_s=float(cycles.cycle_duration_s.median()),
        cycle_duration_iqr_s=[float(x) for x in cycles.cycle_duration_s.quantile([.25,.75])],
        median_toe_off_pct=float(cycles.toe_off_pct.median()),
        toe_off_phase_iqr_pct=[float(x) for x in cycles.toe_off_pct.quantile([.25,.75])],
        marker_missing_max={m:float(max(eval(v).get(m,0) for v in quality.marker_missing_fraction))
                            for m in ['R_FCC','R_TOE1','R_TOE2','R_IPS','L_IPS','pelvis_reference']})
    output=dict(events=event_summary,n_cycles_with_metrics=int(len(cycles)),
        n_cycle_muscle_waveforms=int(len(raw)),bootstrap_draws=DRAWS,bootstrap_seed=SEED,
        participant_level_overall=overall,by_muscle=summaries,
        estimand='Median of participant-level medians; participants equally weighted. Cycles are repeated observations, not independent participants.',
        limitation='Marker-derived heel strikes and forefoot-cluster toe-off are kinematic estimates; no force-plate event reference. One GAITEX bout with fewer than three detectable heel strikes is excluded.')
    (OUT/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
