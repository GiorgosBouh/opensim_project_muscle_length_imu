"""Recompute all NONAN trials from raw CSV with explicit knee sign conversion.

Run with the OpenSim Python environment. Historical files are read-only controls.
The 60 new caches have a separate directory and a mapping-version identifier.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import opensim as osim
import top_tier_experiments as base
import extend_nonan_reliability as ext
import validation_scaling_reproducibility as scaling

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
VERSION='noraxon-knee-flexion-negative-gait2392-v1'

def lengths(df, condition, perturb=0., model_path=None, correct=True):
    model=osim.Model(str(model_path or base.MODEL_PATH)); state=model.initSystem()
    mapping=base.available_mapping(df, condition)
    q=[]; cs=[]
    for col,name in mapping.items():
        val=df[col].to_numpy(dtype=float).copy()
        if col in base.SAGITTAL_MAP:
            val+=perturb
        if name=='knee_angle_r' and correct:
            val=-val
        q.append(np.deg2rad(val)); cs.append(model.updCoordinateSet().get(name))
    angles=np.column_stack(q)
    muscles=[model.getMuscles().get(m) for m in base.ALL_MUSCLES]
    out=np.empty((len(df),len(muscles)))
    for i,(t,a) in enumerate(zip(df.time.to_numpy(),angles)):
        state.setTime(float(t))
        for coord,value in zip(cs,a):
            coord.setValue(state,float(value),False)
        model.realizePosition(state)
        for j,m in enumerate(muscles):
            out[i,j]=m.getLength(state)
    if not np.isfinite(out).all() or (out<=0).any():
        raise ValueError('Invalid lengths')
    return out

def trial_mean(values, intervals):
    phase=np.linspace(0,1,101)
    return np.mean([np.column_stack([np.interp(phase,np.linspace(0,1,b-a+1),values[a:b+1,j])
                     for j in range(10)]) for a,b in intervals],axis=0)

def process(key):
    subject,day,trial=key[:3]
    force=bool(key[3]) if len(key)>3 else False
    start=time.perf_counter()
    osim.Logger.setLevelString('error')
    path=OUT/'cache'/f'{subject}_{day}_{trial}.npz'
    if path.exists() and not force:
        with np.load(path) as d:
            if str(d['mapping_version'])!=VERSION:
                raise ValueError('Stale cache '+str(path))
        return
    ext.old.USECOLS=list(dict.fromkeys(ext.old.USECOLS+list(base.LEGACY_HIP3D_EXTRA_MAP)+list(base.EXPANDED_3D_EXTRA_MAP)))
    df=ext.old.read_trial(subject,day,trial)
    if not np.isfinite(df.to_numpy()).all() or not (np.diff(df.time)>0).all():
        raise ValueError('Invalid raw input')
    hs=base.detect_heel_strikes(df)
    intervals=[(a,b) for a,b in zip(hs[:-1],hs[1:]) if b>a+5]
    waves=[]; full={}
    for c in ext.CONDITIONS:
        full[c]=lengths(df,c)
        waves.append(trial_mean(full[c],intervals))
    scope=dict(subject=subject,day=day,trial=trial,
        selected_numeric_input_sha256=hashlib.sha256(df.to_numpy(dtype=np.float64).tobytes()).hexdigest(),
        columns=df.columns.tolist(),frames=len(df),cycles=len(intervals),
        contact_values=np.unique(df['Contact RT']).tolist(),
        cycle_duration_s_range=[float(min(df.time.iloc[b]-df.time.iloc[a] for a,b in intervals)),
                                float(max(df.time.iloc[b]-df.time.iloc[a] for a,b in intervals))],
        knee_input_deg_range=[float(df['Knee Flexion RT (deg)'].min()),float(df['Knee Flexion RT (deg)'].max())])
    extras={}
    if subject in base.TRIALS and day=='D01':
        extras['expanded_3d']=trial_mean(lengths(df,'expanded_3d'),intervals)
        for offset in [-5.,-2.,2.,5.]:
            extras[f'offset_{offset:g}']=trial_mean(lengths(df,'sagittal',offset),intervals)
        scaled=ROOT/'inputs/models'/f'{subject}_gait2392_anthro_scaled.osim'
        extras['scaled_legacy_hip3d']=trial_mean(lengths(df,'legacy_hip3d',model_path=scaled),intervals)
        # Verify historic data/software provenance without treating old-sign results as valid anatomy.
        raw_old=lengths(df,'legacy_hip3d',correct=False)
        oldfile=base.BASE_DIR/f'{subject}_G03_D01_B01_T{trial:02d}_muscles.csv'
        if oldfile.exists():
            prev=pd.read_csv(oldfile)
            err=raw_old[:,:6]-prev[[m+'_length' for m in base.PRIMARY_MUSCLES]].to_numpy()
            scope['historical_reproduction_max_rmse_mm']=float(np.sqrt(np.mean(err**2,axis=0)).max()*1000)
        scope['corrected_vs_historical_max_rmse_mm']=float(np.sqrt(np.mean((full['legacy_hip3d']-raw_old)**2,axis=0)).max()*1000)
        extras['historical_legacy_hip3d']=trial_mean(raw_old,intervals)
        np.savez_compressed(OUT/'illustrative'/f'{subject}_{trial}.npz',**extras)
    np.savez_compressed(path,waves=np.array(waves),frames=len(df),cycles=len(intervals),mapping_version=VERSION)
    (OUT/'provenance'/f'{subject}_{day}_{trial}.json').write_text(json.dumps(scope,indent=2)+'\n')
    print(f'{subject} {day} T{trial}: {len(intervals)} cycles, {time.perf_counter()-start:.1f}s',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--force',action='store_true',help='Recompute raw inputs even when versioned caches exist')
    args=parser.parse_args()
    for name in ['cache','illustrative','provenance']:
        (OUT/name).mkdir(exist_ok=True)
    # Use the same anthropometric scaling recipe; change only the coordinate mapping.
    meta=pd.read_csv(scaling.NONAN_META)
    scaling.MODEL_DIR=ROOT/'inputs/models'
    for subject in base.TRIALS:
        row=meta.loc[meta.id==subject].iloc[0]
        scaling.build_scaled_model(subject,row)
    keys=[(s,d,t,args.force) for s in ext.SUBJECTS for d in ['D01','D02'] for t in [1,2,3]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process,keys))
    ext.summarize()

if __name__=='__main__':
    main()
