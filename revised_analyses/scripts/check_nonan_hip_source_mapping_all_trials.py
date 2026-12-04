from pathlib import Path
from zipfile import ZipFile
import csv
import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

root = Path(os.environ.get('NONAN_DATA_ROOT','data/nonan')).resolve()
results = Path(__file__).resolve().parents[1]/'outputs/nonan'
eligible = pd.read_csv(results/'nonan_eligibility_screen.csv')
subjects = sorted(eligible.loc[eligible.eligible.astype(bool), 'subject'].tolist())
cols = ['Pelvis course (deg)', 'Pelvis pitch (deg)', 'Pelvis roll (deg)',
        'Thigh course RT (deg)', 'Thigh pitch RT (deg)', 'Thigh roll RT (deg)',
        'Hip Flexion RT (deg)', 'Hip Abduction RT (deg)', 'Hip Rotation Ext RT (deg)']
out = results/'nonan_hip_source_mapping_validation_all_174.csv'
fields = ['subject','day','trial','source','frames',
          'hip_flexion_rmse_deg','hip_abduction_rmse_deg','hip_external_rotation_rmse_deg',
          'max_abs_flexion_error_deg','max_abs_abduction_error_deg','max_abs_external_rotation_error_deg',
          'flexion_corr','abduction_corr','external_rotation_corr',
          'offset_flexion_deg','offset_abduction_deg','offset_external_rotation_deg']
rows=[]
for i, subject in enumerate(subjects, 1):
    for day in ('D01','D02'):
        for trial in ('T01','T02','T03'):
            name=f'{subject}_G03_{day}_B01_{trial}.csv'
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
            pred=np.column_stack((zxy[:,2],-zxy[:,1],zxy[:,0]))
            obs=d[cols[6:]].to_numpy()
            offsets=np.nanmedian(pred-obs,axis=0)
            err=pred-obs-offsets
            rmse=np.sqrt(np.nanmean(err**2,axis=0))
            maxabs=np.nanmax(np.abs(err),axis=0)
            corr=[np.corrcoef(pred[:,j],obs[:,j])[0,1] for j in range(3)]
            rows.append([subject,day,trial,source,len(d),*rmse,*maxabs,*corr,*offsets])
    print(f'{i}/{len(subjects)} {subject}: done',flush=True)
with out.open('w',newline='') as f:
    w=csv.writer(f); w.writerow(fields); w.writerows(rows)
a=np.array([r[5:8] for r in rows],float)
print(f'TRIALS n={len(rows)} median RMSE={np.median(a,axis=0)} max={np.max(a,axis=0)}')
print('WROTE',out)
