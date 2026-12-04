"""Correct GAITEX knee signs before Gait2392; preserve paired inputs and models.

The previous numerical results are reproduced first as a regression/provenance
check. Correction is based on joint axes, with no fitting to ultrasound outcomes.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import opensim as osim

from compute_benchmark import ROOT, read_mot, set_frame, body_pose

MUSCLES=['glut_med1_r','rect_fem_r','vas_lat_r','tib_ant_r','soleus_r',
         'med_gas_r','semimem_r','semiten_r','bifemlh_r','bifemsh_r']
HIP=['hip_flexion_r','hip_adduction_r','hip_rotation_r']


def lengths(motion,model):
    state=model.initSystem();rows=[]
    for _,r in motion.iterrows():
        set_frame(model,state,r)
        rows.append([model.getMuscles().get(name).getLength(state) for name in MUSCLES])
    return np.asarray(rows)


def relative_rotation(model,state,parent,child):
    return body_pose(model,state,parent)[1].T@body_pose(model,state,child)[1]


def rotation_axis(model,coordinate,parent,child):
    state=model.initSystem();cs=model.updCoordinateSet()
    for i in range(cs.getSize()):
        cs.get(i).setValue(state,0.,False)
    model.realizePosition(state)
    R0=relative_rotation(model,state,parent,child)
    eps=1e-5
    cs.get(coordinate).setValue(state,eps,False);model.realizePosition(state)
    Rp=relative_rotation(model,state,parent,child)
    cs.get(coordinate).setValue(state,-eps,False);model.realizePosition(state)
    Rm=relative_rotation(model,state,parent,child)
    W=((Rp-Rm)/(2*eps))@R0.T
    axis=np.array([W[2,1]-W[1,2],W[0,2]-W[2,0],W[1,0]-W[0,1]])/2
    return axis/np.linalg.norm(axis)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source-project',type=Path)
    parser.add_argument('--gaitex-raw',type=Path)
    parser.add_argument('--prepared',action='store_true',help='Re-run using only the saved inputs in this folder')
    args=parser.parse_args()
    osim.Logger.setLevelString('error')
    out=ROOT/'outputs/gaitex_corrected';out.mkdir(exist_ok=True)
    models=ROOT/'inputs/gaitex/models';models.mkdir(exist_ok=True)
    source_models=ROOT/'inputs/gaitex/source_models';source_models.mkdir(exist_ok=True)
    motions=ROOT/'inputs/gaitex/motion';motions.mkdir(exist_ok=True)
    if args.prepared:
        status=pd.read_csv(ROOT/'inputs/gaitex/segments.csv');status['status']='ok'
    else:
        if args.source_project is None or args.gaitex_raw is None:
            parser.error('Provide both source paths, or --prepared')
        validation=args.source_project/'gaitex_validation'
        status=pd.read_csv(validation/'gaitex_marker_ik_status.csv')
        shutil.copy2(validation/'gaitex_same_subject_mtu_metrics.csv',ROOT/'inputs/gaitex/archived_mtu_metrics.csv')
        shutil.copy2(args.source_project/'reliability_extension/gaitex_coordinates/segment_metrics.csv',ROOT/'inputs/gaitex/archived_coordinate_metrics.csv')
    old=pd.read_csv(ROOT/'inputs/gaitex/archived_mtu_metrics.csv')
    old_coords=pd.read_csv(ROOT/'inputs/gaitex/archived_coordinate_metrics.csv')
    baseline_rows=[];diagnostic_rows=[];axis_rows=[];max_reproduction=0.;max_glute_difference=0.
    motions_cache={};model_cache={};provenance=[]
    axis_defs=[('hip_flexion_r','pelvis','femur_r'),('hip_adduction_r','pelvis','femur_r'),
               ('hip_rotation_r','pelvis','femur_r'),('knee_angle_r','femur_r','tibia_r'),
               ('ankle_angle_r','tibia_r','talus_r')]
    generic=osim.Model(str(ROOT/'inputs/models/gait2392_simbody.osim'))
    for _,s in status.iterrows():
        if s.status!='ok':
            raise ValueError('Incomplete paired segment')
        if s.subject not in model_cache:
            model_name=f'{s.subject}_ng_subject_scaled_gait2392_muscles.osim'
            source_name=f'scaled_model_{s.subject}_ng.osim'
            if args.prepared:
                srcmodel=models/model_name
                source_path=source_models/source_name
            else:
                raw=args.gaitex_raw/s.subject/'ng/ik_imus/results_imu_ik'/f'ik_segment_registered_imu_data_{s.subject}_ng.mot'
                motions_cache[s.subject]=read_mot(raw)
                srcmodel=validation/'subject_scaled_muscle_models'/model_name
                shutil.copy2(srcmodel,models/srcmodel.name)
                source_path=args.gaitex_raw/s.subject/'ng/ik_imus/models'/source_name
                shutil.copy2(source_path,source_models/source_name)
            model_cache[s.subject]=osim.Model(str(models/srcmodel.name))
            source=osim.Model(str(source_path))
            for coordinate,parent,child in axis_defs:
                a=rotation_axis(source,coordinate,parent,child);b=rotation_axis(generic,coordinate,parent,child)
                dot=float(np.dot(a,b))
                if coordinate=='knee_angle_r' and dot>-.9:
                    raise ValueError('Unexpected knee convention')
                if coordinate!='knee_angle_r' and dot<.999:
                    raise ValueError('Another coordinate needs conversion')
                axis_rows.append(dict(subject=s.subject,coordinate=coordinate,source_axis=a.tolist(),
                    target_axis=b.tolist(),dot_product=dot,mapping_sign=-1 if coordinate=='knee_angle_r' else 1))
            provenance.append(dict(subject=s.subject,source_model=str(source_path),
                source_model_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                gait2392_model_sha256=hashlib.sha256(srcmodel.read_bytes()).hexdigest()))
        model=model_cache[s.subject]
        if args.prepared:
            a=pd.read_csv(motions/f'{s.subject}_{s.segment_label}_imu.csv')
            b=pd.read_csv(motions/f'{s.subject}_{s.segment_label}_optical.csv')
        else:
            imu=motions_cache[s.subject]
            omc=read_mot(validation/'marker_ik'/Path(s.marker_ik).name)
            phase=np.linspace(0,100,101);oldphase=np.linspace(0,100,len(omc))
            a=pd.DataFrame({'time':np.interp(phase,oldphase,omc.time)})
            b=a.copy()
            for column in omc.columns:
                if column=='time' or column not in imu:
                    continue
                a[column]=np.interp(phase,oldphase,np.interp(omc.time,imu.time,imu[column]))
                b[column]=np.interp(phase,oldphase,omc[column])
            for label,frame in [('imu',a),('optical',b)]:
                frame.to_csv(motions/f'{s.subject}_{s.segment_label}_{label}.csv',index=False)
        # Exact old mapping, checked before correcting the knee convention.
        original_a,original_b=lengths(a,model),lengths(b,model)
        rmse=np.sqrt(np.mean((original_a-original_b)**2,axis=0))
        for i,muscle in enumerate(MUSCLES):
            ref=old.loc[(old.subject==s.subject)&(old.segment_label==s.segment_label)&(old.muscle==muscle)].iloc[0]
            diff=abs(float(rmse[i])-ref.rmse_m);max_reproduction=max(max_reproduction,diff)
            if diff>1e-9:
                raise ValueError(f'Old output not reproduced: {s.subject} {muscle} {diff}')
        for frame in [a,b]:
            for coordinate in ['knee_angle_r','knee_angle_l']:
                if coordinate in frame:
                    frame[coordinate]=-frame[coordinate]
        aa,bb=lengths(a,model),lengths(b,model)
        variants={'baseline':(aa,bb)}
        for name,columns in [(h,[h]) for h in HIP]+[('all_hip',HIP)]:
            hybrid=a.copy();hybrid[columns]=b[columns]
            variants['optical_'+name]=(lengths(hybrid,model),bb)
        sa,sb=a.copy(),b.copy();sa[HIP[1:]]=0.;sb[HIP[1:]]=0.
        variants['both_sagittal_hip']=(lengths(sa,model),lengths(sb,model))
        for condition,(x,y) in variants.items():
            for i,muscle in enumerate(MUSCLES):
                xv,yv=x[:,i],y[:,i];error=yv-xv
                rms=float(np.sqrt(np.mean(error**2)));rom=float(np.ptp(aa[:,i]));corr=float(np.corrcoef(xv,yv)[0,1])
                nrmse=100*rms/rom
                diagnostic_rows.append(dict(subject=s.subject,segment_label=s.segment_label,condition=condition,
                    muscle=muscle,rmse_mm=rms*1000,nrmse_pct_fixed_original_imu_rom=nrmse,
                    correlation=corr,mean_bias_mm=float(error.mean()*1000),
                    centered_rmse_mm=float(np.sqrt(np.mean((error-error.mean())**2))*1000)))
                if muscle=='glut_med1_r':
                    ref=old_coords.loc[(old_coords.subject==s.subject)&(old_coords.segment_label==s.segment_label)&
                        (old_coords.condition==condition)&(old_coords.muscle==muscle)].iloc[0]
                    max_glute_difference=max(max_glute_difference,abs(rms*1000-ref.rmse_mm))
                if condition=='baseline':
                    baseline_rows.append(dict(subject=s.subject,segment_label=s.segment_label,muscle=muscle,
                        rmse_m=rms,nrmse_pct_of_imu_rom=nrmse,corr=corr,imu_rom_m=rom,
                        omc_rom_m=float(np.ptp(yv)),mean_bias_m=float(error.mean())))
        print(f'Corrected {s.subject} {s.segment_label}',flush=True)
    pd.DataFrame(baseline_rows).to_csv(out/'gaitex_same_subject_mtu_metrics.csv',index=False)
    pd.DataFrame(diagnostic_rows).to_csv(out/'coordinate_segment_metrics.csv',index=False)
    pd.DataFrame(axis_rows).to_csv(out/'coordinate_axes.csv',index=False)
    (out/'verification.json').write_text(json.dumps(dict(participants=len(model_cache),segments=len(status),
        maximum_original_rmse_reproduction_difference_m=max_reproduction,
        maximum_gluteus_coordinate_diagnostic_difference_mm=max_glute_difference,
        correction='Negate GAITEX knee_angle_r and knee_angle_l before assignment to Gait2392. Hip and ankle signs retained following rotation-axis audit.',
        remaining_limitation='GAITEX knee axis is oblique and has extra coordinates; sagittal sign conversion does not make the joint models identical.',
        provenance=provenance),indent=2)+'\n')

if __name__=='__main__':
    main()
