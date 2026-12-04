"""Copy provenance inputs, convert C3D, and extract paired GAITEX angle samples.

Run with Python containing ezc3d, pandas and numpy. OpenSim is not needed here.
The prepared inputs make the numerical benchmark independent of the old project.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import ezc3d
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKERS = ['rEIAS','lEIAS','rEIPS','lEIPS','rPICrest','rAICrest','lPICrest',
           'lAICrest','rMedCond','rLatCond','rMedMall','rLatMall','rLatMeta',
           'rMedMeta','rMidMeta','rHip','lHip','rKnee','rAnkle','rCalcan']
POSTURES = {'GAS1':'Static','GAS2a':'APF','GAS2b':'KF','GAS3':'ADF',
            'GAS4':'KF_ADF','GAS5':'Stand'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_mot(path):
    with path.open() as handle:
        for number, line in enumerate(handle):
            if line.strip() == 'endheader':
                return pd.read_csv(path, sep=r'\s+', skiprows=number+1)
    raise ValueError(path)


def trc_from_c3d(path, target):
    c=ezc3d.c3d(str(path))
    point=c['parameters']['POINT']
    labels=[str(x).strip() for x in point['LABELS']['value']]
    units=str(point['UNITS']['value'][0]).lower()
    scale={'mm':0.001,'m':1.0}[units]
    rate=float(point['RATE']['value'][0])
    selected=[m for m in MARKERS if m in labels]
    coords=c['data']['points'][:3,[labels.index(m) for m in selected],:]*scale
    # Negative residuals identify missing C3D points, including zero-filled data.
    residuals=np.asarray(c['data']['meta_points']['residuals'])[0]
    invalid=residuals[[labels.index(m) for m in selected],:] < 0
    invalid |= ~np.isfinite(coords).all(axis=0)
    coords[:,invalid]=np.nan
    count=coords.shape[2]
    tab=lambda row:'\t'.join(str(v) for v in row)
    lines=[tab(['PathFileType',4,'(X/Y/Z)',target.name]),
           tab(['DataRate','CameraRate','NumFrames','NumMarkers','Units',
                'OrigDataRate','OrigDataStartFrame','OrigNumFrames']),
           tab([rate,rate,count,len(selected),'m',rate,1,count]),
           tab(['Frame#','Time']+sum(([m,'',''] for m in selected),[])),
           tab(['','']+sum(([f'X{i}',f'Y{i}',f'Z{i}'] for i in range(1,len(selected)+1)),[])),
           '']
    for i in range(count):
        lines.append(tab([i+1,i/rate]+coords[:,:,i].T.ravel().tolist()))
    target.write_text('\n'.join(lines)+'\n')
    return dict(frames=count,rate_hz=rate,source_units=units,markers=selected,
                unavailable_markers=sorted(set(MARKERS)-set(selected)),
                missing_point_frames=int(invalid.sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-project',required=True,type=Path)
    parser.add_argument('--gaitex-raw',required=True,type=Path)
    args=parser.parse_args()
    data=args.source_project/'ultrasound_validation/nordez_mtu'
    out=ROOT/'inputs/nordez'
    records=[]; missing=[]; provenance=[]
    def copy(source,folder):
        destination=folder/source.name
        shutil.copy2(source,destination)
        provenance.append(dict(source=str(source),copy=str(destination.relative_to(ROOT)),sha256=sha(source)))
        return destination
    copy(data/'README_MTU_length_dataset.txt',out)
    copy(data/'nordez_direct_mtu_multi_subject_detail.csv',out)
    for i in range(1,15):
        subject=f'S{i:02d}'
        model=copy(data/f'Model_RaabeetChaudari_OS_v44_{subject}.osim',out)
        for posture,label in POSTURES.items():
            source=data/f'{subject}_{posture}_{label}.c3d'
            measure=[data/f'{subject}_{posture}_{muscle}_MTU.mrk.json' for muscle in ['GM','GL']]
            absent=[str(p.name) for p in [source,*measure] if not p.exists()]
            if absent:
                missing.append(dict(subject=subject,posture=posture,missing=absent)); continue
            c3d=copy(source,out)
            measurements={}
            for path,muscle in zip(measure,['med_gas_r','lat_gas_r']):
                copied=copy(path,out)
                markup=json.loads(copied.read_text())['markups'][0]
                length=next(x for x in markup['measurements'] if x['name']=='length')
                if length.get('units')!='mm' and not length.get('printFormat','').endswith('mm'):
                    raise ValueError(f'Unexpected ultrasound units: {path}: {length}')
                measurements[muscle]=float(length['value'])
            trc=ROOT/'outputs/trc'/f'{source.stem}.trc'
            info=trc_from_c3d(c3d,trc)
            records.append(dict(subject=subject,posture=posture,stem=source.stem,
                source_model=str(model.relative_to(ROOT)),c3d=str(c3d.relative_to(ROOT)),
                trc=str(trc.relative_to(ROOT)),direct_mm=measurements,**info))
    (ROOT/'inputs/nordez_records.json').write_text(json.dumps(dict(records=records,missing=missing),indent=2)+'\n')

    status_path=args.source_project/'gaitex_validation/gaitex_marker_ik_status.csv'
    status=pd.read_csv(status_path)
    status=status.loc[status.status=='ok'].copy()
    rows=[]
    used_raw={}
    for _,r in status.iterrows():
        imu_path=args.gaitex_raw/r.subject/'ng/ik_imus/results_imu_ik'/f'ik_segment_registered_imu_data_{r.subject}_ng.mot'
        if r.subject not in used_raw:
            used_raw[r.subject]=read_mot(imu_path)
            provenance.append(dict(source=str(imu_path),sha256=sha(imu_path),use='GAITEX IMU angle extraction'))
        imu=used_raw[r.subject]
        omc_path=args.source_project/'gaitex_validation/marker_ik'/Path(r.marker_ik).name
        omc=read_mot(omc_path)
        provenance.append(dict(source=str(omc_path),sha256=sha(omc_path),use='GAITEX optical angle extraction'))
        if not(imu.time.min() <= omc.time.min() and imu.time.max() >= omc.time.max()):
            raise ValueError('IMU time support insufficient')
        phase=np.linspace(0,100,101)
        phase_old=np.linspace(0,100,len(omc))
        aligned={name:np.interp(omc.time,imu.time,imu[name]) for name in ['knee_angle_r','ankle_angle_r']}
        for modality,frame in [('imu',aligned),('optical',omc)]:
            # GAITEX's walker knee uses positive flexion, whereas Nordez and
            # Gait2392 use negative knee_angle for flexion. Report anatomical
            # flexion-positive values for both datasets in this overlap table.
            knee=np.interp(phase,phase_old,frame['knee_angle_r'])
            ankle=np.interp(phase,phase_old,frame['ankle_angle_r'])
            for j in range(101):
                rows.append(dict(subject=r.subject,segment_label=r.segment_label,
                    modality=modality,phase_pct=float(phase[j]),
                    knee_flexion_deg=float(knee[j]),ankle_dorsiflexion_deg=float(ankle[j])))
    angles=pd.DataFrame(rows)
    angles.to_csv(ROOT/'inputs/gaitex/paired_angles.csv',index=False)
    status[['subject','segment_label','start_s','end_s','velocity_kmh']].to_csv(ROOT/'inputs/gaitex/segments.csv',index=False)
    (ROOT/'inputs/provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(dict(nordez_records=len(records),nordez_subjects=len(set(r['subject'] for r in records)),
                         missing=missing,gaitex_rows=len(angles),gaitex_subjects=angles.subject.nunique(),
                         gaitex_segments=len(status),c3d_missing_points=sum(r['missing_point_frames'] for r in records)),indent=2))


if __name__=='__main__':
    main()
