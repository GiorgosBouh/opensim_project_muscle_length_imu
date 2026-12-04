from pathlib import Path
from zipfile import ZipFile
import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import io

root=Path(os.environ.get('NONAN_DATA_ROOT','data/nonan')).resolve()
project=Path(__file__).resolve().parents[1]
eligible=pd.read_csv(project/'outputs/nonan/nonan_eligibility_screen.csv')
subjects=sorted(eligible.loc[eligible.eligible.astype(bool),'subject'].tolist())
cols=['Pelvis course (deg)','Pelvis pitch (deg)','Pelvis roll (deg)',
      'Thigh course RT (deg)','Thigh pitch RT (deg)','Thigh roll RT (deg)',
      'Hip Flexion RT (deg)','Hip Abduction RT (deg)','Hip Rotation Ext RT (deg)']
rows=[]
for i,subject in enumerate(subjects,1):
    name=f'{subject}_G03_D01_B01_T01.csv'
    direct=root/subject/name
    if direct.exists():
        d=pd.read_csv(direct,usecols=cols)
        source='csv'
    else:
        archive=root/f'{subject}.zip'
        with ZipFile(archive) as zf, zf.open(f'{subject}/{name}') as stream:
            d=pd.read_csv(stream,usecols=cols)
        source='zip'
    p=Rotation.from_euler('ZYX',d[cols[:3]].to_numpy(),degrees=True)
    t=Rotation.from_euler('ZYX',d[cols[3:6]].to_numpy(),degrees=True)
    rel=p.inv()*t
    zxy=np.rad2deg(np.unwrap(rel.as_euler('zxy',degrees=False),axis=0))
    # Candidate convention selected by the initial three-trial check:
    # flexion = third Z-X-Y angle, abduction = negative second, rotation = first.
    pred=np.column_stack((zxy[:,2],-zxy[:,1],zxy[:,0]))
    obs=d[cols[6:]].to_numpy()
    offsets=np.nanmedian(pred-obs,axis=0)
    err=pred-obs-offsets
    rmse=np.sqrt(np.nanmean(err**2,axis=0))
    maxabs=np.nanmax(np.abs(err),axis=0)
    corr=[np.corrcoef(pred[:,j],obs[:,j])[0,1] for j in range(3)]
    rows.append((subject,source,len(d),*rmse,*maxabs,*corr,*offsets))
    print(f'{i}/{len(subjects)} {subject} ({source}): RMSE={np.round(rmse,8)} max={np.round(maxabs,8)} corr={np.round(corr,8)} offset={np.round(offsets,8)}',flush=True)
if rows:
    a=np.array([r[3:6] for r in rows],float)
    print('COHORT n=',len(rows),'median channel RMSE deg=',np.median(a,axis=0),'max among participants=',np.max(a,axis=0))
    import csv
    out=project/'revision_reviewers_20261113/nonan_hip_source_mapping_validation_29.csv'
    with out.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['subject','source','frames','hip_flexion_rmse_deg','hip_abduction_rmse_deg','hip_external_rotation_rmse_deg','max_abs_flexion_error_deg','max_abs_abduction_error_deg','max_abs_external_rotation_error_deg','flexion_corr','abduction_corr','external_rotation_corr','offset_flexion_deg','offset_abduction_deg','offset_external_rotation_deg']); w.writerows(rows)
    print('WROTE',out)
