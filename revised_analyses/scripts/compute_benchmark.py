"""Regenerate marker IK and evaluate the manuscript's Gait2392 muscle paths.

Run using OpenSim 4.5 Python with numpy and pandas. Prepared C3D-to-TRC inputs
are produced by prepare_inputs.py in the separate ezc3d environment.
"""
import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import opensim as osim

ROOT=Path(__file__).resolve().parents[1]
MUSCLES=['med_gas_r','lat_gas_r']
DONOR_MUSCLES=['gasmed_r','gaslat_r']
BODIES=['pelvis','femur_r','tibia_r','talus_r','calcn_r','toes_r',
        'femur_l','tibia_l','talus_l','calcn_l','toes_l']
EXPECTED_SHA='234aa32be39f53a155165b20509f7365fc406a5c52e579babb5c40a244870c56'


def read_mot(path):
    lines=path.read_text().splitlines()
    end=next(i for i,line in enumerate(lines) if line.strip()=='endheader')
    angular_degrees=any('indegrees=yes' in line.replace(' ','').lower() for line in lines[:end])
    if not angular_degrees:
        raise ValueError('Expected inDegrees=yes: '+str(path))
    return pd.read_csv(path,sep=r'\s+',skiprows=end+1)


def scale_model(source_path,subject):
    target=ROOT/'inputs/models/gait2392_simbody.osim'
    if hashlib.sha256(target.read_bytes()).hexdigest()!=EXPECTED_SHA:
        raise ValueError('Unexpected Gait2392 source')
    source=ET.parse(source_path).getroot()
    model=osim.Model(str(target)); state=model.initSystem()
    scales=osim.ScaleSet(); values={}
    for name in BODIES:
        node=source.find('.//Body[@name="'+name+'"]')
        if node is None:
            continue
        mesh=node.find('./attached_geometry/Mesh/scale_factors')
        if mesh is None:
            raise ValueError('No released scale factors: '+name)
        xyz=[float(x) for x in mesh.text.split()]
        if len(xyz)!=3 or min(xyz)<=0:
            raise ValueError('Invalid scale factors')
        scale=osim.Scale();scale.setSegmentName(name)
        scale.setScaleFactors(osim.Vec3(*xyz));scales.cloneAndAppend(scale)
        values[name]=xyz
    if not model.scale(state,scales,False,75.1646):
        raise RuntimeError('Scaling failed: '+subject)
    model.finalizeConnections()
    if model.getMuscles().getSize()!=92:
        raise ValueError('Unexpected actuator count')
    output=ROOT/'outputs/models'/f'{subject}_scaled_gait2392.osim'
    model.printToXML(str(output))
    return output,values


def make_state(model,frame):
    state=model.initSystem()
    names={model.getCoordinateSet().get(i).getName() for i in range(model.getCoordinateSet().getSize())}
    for name,value in frame.items():
        if name not in names:
            continue
        if not math.isfinite(float(value)):
            raise ValueError('Nonfinite IK coordinate: '+name)
        coord=model.updCoordinateSet().get(name)
        # OpenSim: Rotational=1, Translational=2; the only translations here are pelvis xyz.
        v=float(value) if name in ['pelvis_tx','pelvis_ty','pelvis_tz'] else math.radians(float(value))
        coord.setValue(state,v,False)
    model.realizePosition(state)
    return state


def set_frame(model,state,frame):
    coordinates=model.updCoordinateSet()
    for i in range(coordinates.getSize()):
        coord=coordinates.get(i); name=coord.getName()
        if name in frame:
            v=float(frame[name])
            if name not in ['pelvis_tx','pelvis_ty','pelvis_tz']:
                v=math.radians(v)
            coord.setValue(state,v,False)
    state.setTime(float(frame['time']))
    model.realizePosition(state)


def body_pose(model,state,name):
    transform=model.getBodySet().get(name).getTransformInGround(state)
    p=np.array([transform.p().get(i) for i in range(3)])
    rotation=transform.R().asMat33()
    R=np.array([[rotation.get(i,j) for j in range(3)] for i in range(3)])
    return p,R


def relative_poses(model,state):
    pf,Rf=body_pose(model,state,'femur_r')
    result={}
    for body in ['tibia_r','talus_r','calcn_r']:
        p,R=body_pose(model,state,body)
        result[body]=(Rf.T@(p-pf),Rf.T@R)
    return result


def run_ik(record,force):
    output=ROOT/'outputs/ik'/f"{record['stem']}_gait2392_benchmark_ik.mot"
    if output.exists() and not force:
        return output
    tasks=osim.IKTaskSet()
    for marker in record['markers']:
        task=osim.IKMarkerTask();task.setName(marker);task.setApply(True);task.setWeight(1.)
        tasks.cloneAndAppend(task)
    tool=osim.InverseKinematicsTool()
    tool.setName(record['stem'])
    tool.set_model_file(str(ROOT/record['source_model']))
    tool.set_marker_file(str(ROOT/record['trc']))
    tool.set_output_motion_file(str(output))
    tool.set_results_directory(str(ROOT/'outputs/ik'))
    tool.set_IKTaskSet(tasks)
    tool.set_accuracy(1e-5)
    tool.set_report_errors(True)
    tool.set_time_range(0,0.)
    tool.set_time_range(1,(record['frames']-1)/record['rate_hz'])
    tool.printToXML(str(ROOT/'outputs/ik'/f"{record['stem']}_setup.xml"))
    if not tool.run():
        raise RuntimeError('IK failed: '+record['stem'])
    return output


def trc_markers(path):
    lines=path.read_text().splitlines()
    names=[s for s in lines[3].split('\t')[2:] if s]
    values=np.loadtxt(path,skiprows=6)
    return names,values[:,1],values[:,2:].reshape(len(values),len(names),3)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--subjects',nargs='*')
    parser.add_argument('--force-ik',action='store_true');args=parser.parse_args()
    osim.Logger.setLevelString('error')
    manifest=json.loads((ROOT/'inputs/nordez_records.json').read_text())
    records=manifest['records']
    if args.subjects:
        records=[r for r in records if r['subject'] in args.subjects]
    rows=[];audits=[];scaling={};frames_rows=[]
    for subject in sorted(set(r['subject'] for r in records)):
        selected=[r for r in records if r['subject']==subject]
        source_path=ROOT/selected[0]['source_model']
        target_path,scaling[subject]=scale_model(source_path,subject)
        target=osim.Model(str(target_path));source=osim.Model(str(source_path))
        for record in selected:
            mot=run_ik(record,args.force_ik)
            motion=read_mot(mot)
            if len(motion)!=record['frames']:
                raise ValueError('IK did not cover all frames')
            target_state=target.initSystem();source_state=source.initSystem()
            marker_names,marker_times,marker_coords=trc_markers(ROOT/record['trc'])
            if not np.allclose(motion.time,marker_times,atol=1e-6):
                raise ValueError('Time mismatch')
            lengths=[];source_lengths=[];rms_errors=[];max_errors=[];point_error_sum=0.;point_count=0
            position_diff=[];rotation_diff=[]
            for index,frame in motion.iterrows():
                set_frame(target,target_state,frame);set_frame(source,source_state,frame)
                values=[target.getMuscles().get(m).getLength(target_state)*1000 for m in MUSCLES]
                donor_values=[source.getMuscles().get(m).getLength(source_state)*1000 for m in DONOR_MUSCLES]
                lengths.append(values);source_lengths.append(donor_values)
                distances=[]
                for j,name in enumerate(marker_names):
                    measured=marker_coords[index,j]
                    if not np.isfinite(measured).all():
                        continue
                    predicted=source.getMarkerSet().get(name).getLocationInGround(source_state)
                    pred=np.array([predicted.get(k) for k in range(3)])
                    distances.append(float(np.linalg.norm(pred-measured)*1000))
                rms_errors.append(float(np.sqrt(np.mean(np.square(distances)))))
                max_errors.append(max(distances));point_error_sum+=sum(np.square(distances));point_count+=len(distances)
                # Every frame is audited; gastrocnemius only depends on the relative lower-leg geometry.
                a,b=relative_poses(target,target_state),relative_poses(source,source_state)
                for body in a:
                    position_diff.append(float(np.linalg.norm(a[body][0]-b[body][0])*1000))
                    R=a[body][1].T@b[body][1]
                    rotation_diff.append(float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1)))))
                frames_rows.append(dict(subject=subject,posture=record['posture'],time_s=frame.time,
                    med_gas_mm=values[0],lat_gas_mm=values[1],knee_flexion_deg=-frame.knee_angle_r,
                    ankle_dorsiflexion_deg=frame.ankle_angle_r,subtalar_deg=frame.subtalar_angle_r))
            max_pos=max(position_diff);max_rot=max(rotation_diff)
            if max_pos>0.02 or max_rot>0.001:
                raise ValueError(f'Incompatible lower-limb geometry: {subject} {record["posture"]} {max_pos} mm {max_rot} deg')
            lengths=np.asarray(lengths);source_lengths=np.asarray(source_lengths)
            for j,muscle in enumerate(MUSCLES):
                measured=record['direct_mm'][muscle];predicted=float(lengths[:,j].mean())
                rows.append(dict(subject=subject,posture=record['posture'],muscle=muscle,
                    direct_mm=measured,gait2392_mm=predicted,error_mm=predicted-measured,
                    error_pct=100*(predicted-measured)/measured,
                    donor_model_mm=float(source_lengths[:,j].mean()),
                    knee_flexion_deg=float(-motion.knee_angle_r.mean()),
                    ankle_dorsiflexion_deg=float(motion.ankle_angle_r.mean()),
                    subtalar_deg=float(motion.subtalar_angle_r.mean()),n_frames=len(motion),
                    within_recording_length_range_mm=float(np.ptp(lengths[:,j]))))
            audits.append(dict(subject=subject,posture=record['posture'],n_frames=len(motion),
                n_markers=len(marker_names),marker_rmse_mm=math.sqrt(point_error_sum/point_count),
                marker_max_error_mm=max(max_errors),max_skeleton_position_difference_mm=max_pos,
                max_skeleton_rotation_difference_deg=max_rot))
            print(f'{subject} {record["posture"]}: {len(motion)} frames; marker RMS {audits[-1]["marker_rmse_mm"]:.2f} mm; skeletal difference {max_pos:.6f} mm',flush=True)
    suffix='_'+('_'.join(args.subjects)) if args.subjects else ''
    pd.DataFrame(rows).to_csv(ROOT/'outputs'/f'posture_results{suffix}.csv',index=False)
    pd.DataFrame(audits).to_csv(ROOT/'outputs'/f'kinematic_audit{suffix}.csv',index=False)
    pd.DataFrame(frames_rows).to_csv(ROOT/'outputs'/f'frame_lengths{suffix}.csv',index=False)
    (ROOT/'outputs'/f'scale_factors{suffix}.json').write_text(json.dumps(scaling,indent=2)+'\n')
    (ROOT/'outputs'/f'computation_metadata{suffix}.json').write_text(json.dumps(dict(
        opensim_version=osim.GetVersion(),model_sha256=EXPECTED_SHA,subjects=sorted(scaling),
        recordings=len(audits),muscles=MUSCLES,ultrasound_fitting=False,
        coordinate_convention='OpenSim knee flexion negative, ankle dorsiflexion positive; degrees converted to radians'),indent=2)+'\n')


if __name__=='__main__':
    main()
