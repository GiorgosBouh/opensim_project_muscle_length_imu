"""Marker-event-defined, paired IMU/optical GAITEX cycle analysis.

Heel strike uses the AP maximum of the calcaneal marker relative to the pelvis.
Toe-off is an internal cycle event estimated from the forefoot marker-cluster
AP minimum relative to the pelvis. Both events are kinematic estimates, not
force-plate ground truth. Every accepted heel-strike-to-heel-strike cycle is
applied identically to the synchronized IMU and optical streams.
"""
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import opensim as osim

from compute_benchmark import ROOT, read_mot, set_frame

SOURCE=Path('/home/ilab/project3/Project_3.0/data')
MUSCLES=['glut_med1_r','rect_fem_r','vas_lat_r','tib_ant_r','soleus_r',
         'med_gas_r','semimem_r','semiten_r','bifemlh_r','bifemsh_r']
LOWER_BODY_MARKERS=['R_IAS','L_IAS','R_IPS','L_IPS','R_FLE','R_FME','R_FAX',
 'R_FAL','R_FCC','R_TTC','R_TAM','R_FOOT1','R_FOOT2','L_FLE','L_FME','L_FAX',
 'L_FAL','L_FCC','L_TTC','L_TAM','L_FOOT1','L_FOOT2','SGL','SJN','MAI']
EVENT_MARKERS=['R_FCC','R_TOE1','R_TOE2','R_IPS','L_IPS']
FS=100.0
N_BOOT=20000
SEED=20261003

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_trc(path):
    lines=path.read_text().splitlines()
    labels=[x for x in lines[3].split('\t')[2:] if x]
    values=np.loadtxt(path,skiprows=6)
    if values.shape[1] != 2+3*len(labels):
        raise ValueError(f'TRC header/data mismatch: {path}')
    times=values[:,1]
    coords={name:values[:,2+3*i:5+3*i] for i,name in enumerate(labels)}
    return lines,times,coords

def missing_mask(points):
    return ~np.isfinite(points).all(axis=1) | (np.abs(points).sum(axis=1)<1e-8)

def interpolate_gaps(values,bad):
    good=~bad
    if good.sum()<10:raise ValueError('Insufficient valid gait-event marker samples')
    result=values.copy()
    if values.ndim==1:
        return np.interp(np.arange(len(values)),np.flatnonzero(good),values[good])
    for axis in range(values.shape[1]):result[:,axis]=np.interp(np.arange(len(values)),np.flatnonzero(good),values[good,axis])
    return result

def smooth9(values):
    return np.convolve(values,np.ones(9)/9.,mode='same')

def local_peaks(values,min_distance,prominence):
    candidates=[]
    radius=max(1,min_distance//2)
    for i in range(1,len(values)-1):
        if values[i]<values[i-1] or values[i]<=values[i+1]:continue
        left=values[max(0,i-radius):i+1]
        right=values[i:min(len(values),i+radius+1)]
        prom=values[i]-max(float(np.min(left)),float(np.min(right)))
        if prom>=prominence:candidates.append(i)
    selected=[]
    for i in sorted(candidates,key=lambda j:values[j],reverse=True):
        if all(abs(i-j)>=min_distance for j in selected):selected.append(i)
    return np.array(sorted(selected),dtype=int)

def detect_events(times,coords,start,end):
    if any(n not in coords for n in EVENT_MARKERS):
        return [],dict(status='missing_event_marker')
    ips_r,ips_l=coords['R_IPS'],coords['L_IPS']
    heel,toe1,toe2=coords['R_FCC'],coords['R_TOE1'],coords['R_TOE2']
    points={'R_FCC':heel,'R_TOE1':toe1,'R_TOE2':toe2,'R_IPS':ips_r,'L_IPS':ips_l}
    bad={name:missing_mask(value) for name,value in points.items()}
    pelvis_bad=bad['R_IPS']&bad['L_IPS']
    heel_bad=bad['R_FCC']|pelvis_bad
    toe_bad=bad['R_TOE1']|bad['R_TOE2']|pelvis_bad
    pelvis=np.zeros_like(ips_r)
    both=~bad['R_IPS']&~bad['L_IPS']
    r_only=~bad['R_IPS']&bad['L_IPS']
    l_only=bad['R_IPS']&~bad['L_IPS']
    pelvis[both]=(ips_r[both]+ips_l[both])/2
    pelvis[r_only]=ips_r[r_only]
    pelvis[l_only]=ips_l[l_only]
    neither=bad['R_IPS']&bad['L_IPS']
    pelvis=interpolate_gaps(pelvis,neither)
    heel_rel=(heel-pelvis)/1000.
    toe_rel=((toe1+toe2)/2-pelvis)/1000.
    def smooth(signal,mask):
        filled=interpolate_gaps(signal,mask)
        return smooth9(filled)
    heel_ap=smooth(heel_rel[:,0],heel_bad)
    toe_ap=smooth(toe_rel[:,0],toe_bad)
    peaks=local_peaks(heel_ap,int(.55*FS),.05)
    peaks=peaks[(times[peaks]>=start)&(times[peaks]<=end)]
    if len(peaks)<3:
        completeness={k:float(np.mean(v[(times>=start)&(times<=end)])) for k,v in bad.items()}
        completeness['pelvis_reference']=float(np.mean(pelvis_bad[(times>=start)&(times<=end)]))
        return [],dict(status='insufficient_heel_strikes',n_heel_strikes=int(len(peaks)),
            n_cycles=0,n_cycles_excluded=0,marker_missing_fraction=completeness)
    cycles=[];excluded=0
    for h0,h1 in zip(peaks[:-1],peaks[1:]):
        duration=float(times[h1]-times[h0])
        if not(.55<=duration<=2.0):excluded+=1;continue
        sl=slice(h0,h1+1)
        if np.mean(heel_bad[sl])>.01 or np.mean(toe_bad[sl])>.01:excluded+=1;continue
        left=h0+int(.40*(h1-h0));right=h0+int(.80*(h1-h0))
        if right<=left:excluded+=1;continue
        toe_idx=left+int(np.argmin(toe_ap[left:right]))
        toe_pct=float(100*(times[toe_idx]-times[h0])/duration)
        cycles.append(dict(heel_strike_s=float(times[h0]),toe_off_s=float(times[toe_idx]),
                           next_heel_strike_s=float(times[h1]),duration_s=duration,
                           toe_off_pct=toe_pct))
    completeness={k:float(np.mean(v[(times>=start)&(times<=end)])) for k,v in bad.items()}
    completeness['pelvis_reference'] = float(np.mean(pelvis_bad[(times>=start)&(times<=end)]))
    status='ok' if cycles else 'no_eligible_cycles'
    return cycles,dict(status=status,n_heel_strikes=int(len(peaks)),n_cycles=int(len(cycles)),
        n_cycles_excluded=int(excluded),marker_missing_fraction=completeness)

def crop_trc(lines,times,coords,start,end,target):
    original_names=[x for x in lines[3].split('\t')[2:] if x]
    selected=[n for n in LOWER_BODY_MARKERS if n in coords]
    indices=[original_names.index(name) for name in selected]
    kept=np.flatnonzero((times>=start-1e-9)&(times<=end+1e-9))
    header=lines[:5]
    row2=lines[2].split('\t');row2[2]=str(len(kept));row2[3]=str(len(selected))
    header[2]='\t'.join(row2)
    header[3]='\t'.join(['Frame#','Time']+sum(([n,'',''] for n in selected),[]))
    header[4]='\t'.join(['','']+sum(([f'X{i+1}',f'Y{i+1}',f'Z{i+1}'] for i in range(len(selected))),[]))
    # Use parsed source rows so that only required optical marker trajectories
    # enter the IK; retain original marker values and timestamps.
    with target.open('w') as f:
        f.write('\n'.join(header)+'\n\n')
        for j in kept:
            t=times[j]
            row=[str(j+1),f'{t:.8f}']
            for i in indices:row.extend(lines[6+j].split()[2+3*i:5+3*i])
            f.write('\t'.join(row)+'\n')
    return len(kept),selected

def run_ik(model_path,trc_path,start,end,out):
    model=osim.Model(str(model_path));tasks=osim.IKTaskSet()
    for name in LOWER_BODY_MARKERS:
        if model.getMarkerSet().contains(name):
            task=osim.IKMarkerTask();task.setName(name);task.setApply(True);task.setWeight(1.)
            tasks.cloneAndAppend(task)
    if tasks.getSize()<10:raise ValueError(f'Too few optical marker tasks: {tasks.getSize()}')
    tool=osim.InverseKinematicsTool();tool.setName(out.stem)
    tool.set_model_file(str(model_path));tool.set_marker_file(str(trc_path))
    tool.set_output_motion_file(str(out));tool.set_results_directory(str(out.parent))
    tool.set_IKTaskSet(tasks);tool.set_accuracy(1e-4);tool.set_report_errors(True)
    tool.set_time_range(0,float(start));tool.set_time_range(1,float(end))
    if not tool.run():raise RuntimeError(f'Optical IK failed: {out}')

def cycle_motion(mot,t0,t1):
    time=np.linspace(t0,t1,101)
    result=pd.DataFrame({'time':time})
    for column in mot.columns:
        if column=='time':continue
        result[column]=np.interp(time,mot.time,mot[column])
    for name in ['knee_angle_r','knee_angle_l']:
        if name in result:result[name]=-result[name]
    return result

def cycle_lengths(model,motion):
    state=model.initSystem();values=[]
    for _,frame in motion.iterrows():
        set_frame(model,state,frame)
        values.append([model.getMuscles().get(name).getLength(state)*1000 for name in MUSCLES])
    return np.asarray(values)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--detect-only',action='store_true')
    parser.add_argument('--source-data',type=Path,default=SOURCE,
                        help='Root of the released GAITEX data tree')
    args=parser.parse_args()
    osim.Logger.setLevelString('error')
    out=ROOT/'outputs/gaitex_cycle_analysis';out.mkdir(parents=True,exist_ok=True)
    trcdir=ROOT/'inputs/gaitex/cycle_analysis/trc';trcdir.mkdir(parents=True,exist_ok=True)
    ikdir=out/'optical_ik';ikdir.mkdir(exist_ok=True)
    status=pd.read_csv(ROOT/'inputs/gaitex/segments.csv')
    if 'status' in status:status=status.loc[status.status=='ok'].copy()
    if len(status)!=54:raise ValueError('Expected 54 GAITEX bouts')
    event_rows=[];quality=[];metric_rows=[];prov=[];imu_cache={};model_cache={}
    bounds={}
    for subject in status.subject.unique():
        tab=pd.read_csv(args.source_data/subject/'ng'/f'timestamps_{subject}_ng.csv')
        for _,r in tab.iterrows():bounds[(subject,str(r.label))]=(float(r['temporal_segment_start_[s]']),float(r['temporal_segment_end_[s]']))
    for subject,group in status.groupby('subject',sort=False):
        trc_source=args.source_data/subject/'ng/ik_imus'/f'marker_data_osim_format_{subject}_ng.trc'
        lines,times,coords=load_trc(trc_source)
        prov.append(dict(subject=subject,source_TRc=str(trc_source),sha256=sha(trc_source)))
        imu_source=args.source_data/subject/'ng/ik_imus/results_imu_ik'/f'ik_segment_registered_imu_data_{subject}_ng.mot'
        imu=read_mot(imu_source);imu_cache[subject]=imu
        prov.append(dict(subject=subject,source_IMU_MOT=str(imu_source),sha256=sha(imu_source)))
        for _,row in group.iterrows():
            label=row.segment_label;start,end=bounds[(subject,label)]
            cycle_list,audit=detect_events(times,coords,start,end)
            quality.append(dict(subject=subject,segment_label=label,start_s=start,end_s=end,
                bout_duration_s=end-start,**audit))
            for cycle in cycle_list:
                event_rows.append(dict(subject=subject,segment_label=label,**cycle))
            if args.detect_only:
                continue
            stem=f'{subject}_{label}_{start:.2f}_{end:.2f}'
            crop=trcdir/f'{stem}_cycle_events.trc'
            nframes,selected=crop_trc(lines,times,coords,start,end,crop)
            ik_model=ROOT/'inputs/gaitex/source_models'/f'scaled_model_{subject}_ng.osim'
            muscle_model=ROOT/'inputs/gaitex/models'/f'{subject}_ng_subject_scaled_gait2392_muscles.osim'
            if subject not in model_cache:model_cache[subject]=osim.Model(str(muscle_model))
            mot=ikdir/f'{stem}_optical_ik.mot'
            if not mot.exists():run_ik(ik_model,crop,start,end,mot)
            omc=read_mot(mot)
            if len(omc)<len(cycle_list):raise ValueError('IK shorter than detected cycle list')
            if subject not in model_cache:raise AssertionError('Model cache failure')
            for idx,cycle in enumerate(cycle_list):
                t0,t1=cycle['heel_strike_s'],cycle['next_heel_strike_s']
                if t0<float(omc.time.min()) or t1>float(omc.time.max()):continue
                a=cycle_motion(imu,t0,t1);b=cycle_motion(omc,t0,t1)
                common=[c for c in a.columns if c!='time' and c in b.columns]
                a=a[['time']+common];b=b[['time']+common]
                x=cycle_lengths(model_cache[subject],a);y=cycle_lengths(model_cache[subject],b)
                for j,muscle in enumerate(MUSCLES):
                    err=y[:,j]-x[:,j];rmse=float(np.sqrt(np.mean(err**2)));rom=float(np.ptp(x[:,j]))
                    metric_rows.append(dict(subject=subject,segment_label=label,cycle_index=idx,
                        heel_strike_s=t0,toe_off_s=cycle['toe_off_s'],
                        next_heel_strike_s=t1,cycle_duration_s=cycle['duration_s'],
                        toe_off_pct=cycle['toe_off_pct'],muscle=muscle,rmse_mm=rmse,
                        nrmse_pct_of_imu_rom=100*rmse/rom if rom>0 else np.nan,
                        correlation=float(np.corrcoef(x[:,j],y[:,j])[0,1]) if np.std(x[:,j])>1e-12 and np.std(y[:,j])>1e-12 else np.nan,
                        imu_rom_mm=rom,optical_rom_mm=float(np.ptp(y[:,j])),
                        mean_bias_mm=float(err.mean()),
                        centered_rmse_mm=float(np.sqrt(np.mean((err-err.mean())**2)))))
            print(f'{subject}/{label}: {nframes} marker frames; {len(cycle_list)} cycles; {audit.get("n_cycles_excluded",0)} excluded',flush=True)
        del lines,coords
    events=pd.DataFrame(event_rows)
    metrics=pd.DataFrame(metric_rows)
    pd.DataFrame(quality).to_csv(out/'event_detection_quality.csv',index=False)
    pd.DataFrame(events).to_csv(out/'events.csv',index=False)
    if args.detect_only:
        valid=[x for x in quality if x.get('status')=='ok']
        print(json.dumps(dict(n_bouts=len(quality),n_participants=len(set(x['subject'] for x in quality)),
            status_counts=pd.Series([x.get('status') for x in quality]).value_counts().to_dict(),
            detected_cycles=int(sum(x.get('n_cycles',0) for x in quality)),
            median_cycle_duration_s=float(events.duration_s.median()) if len(events) else None,
            median_toe_off_pct=float(events.toe_off_pct.median()) if len(events) else None,
            max_marker_missing_fraction={m:float(max((x.get('marker_missing_fraction') or {}).get(m,0) for x in valid)) for m in EVENT_MARKERS},
            quality_file=str(out/'event_detection_quality.csv')),indent=2))
        return
    metrics.to_csv(out/'cycle_metrics.csv',index=False)
    (out/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    print(json.dumps(dict(n_bouts=len(quality),n_participants=len(set(x['subject'] for x in quality)),
        detected_cycles=int(sum(x.get('n_cycles',0) for x in quality)),
        valid_cycle_metrics=len(metrics),median_cycle_s=float(metrics.drop_duplicates(['subject','segment_label','cycle_index']).cycle_duration_s.median()),
        median_toe_off_pct=float(metrics.drop_duplicates(['subject','segment_label','cycle_index']).toe_off_pct.median()),
        median_marker_missing_fraction={m:float(np.median([x['marker_missing_fraction'].get(m,1) for x in quality if x.get('status')=='ok'])) for m in EVENT_MARKERS},
        results_directory=str(out)),indent=2))

if __name__=='__main__':main()
