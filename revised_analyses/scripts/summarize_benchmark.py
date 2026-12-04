"""Participant summaries, uncertainty and angular overlap; no model fitting."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, distance_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
SEED=20261001
DRAWS=20000


def interval(values,statistic='median'):
    a=np.asarray(values,dtype=float)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite participant outcomes')
    rng=np.random.default_rng(SEED)
    samples=a[rng.integers(0,len(a),size=(DRAWS,len(a)))]
    fn=np.median if statistic=='median' else np.mean
    estimates=fn(samples,axis=1)
    lo,hi=np.quantile(estimates,[.025,.975])
    return dict(estimate=float(fn(a)),low=float(lo),high=float(hi),n_participants=len(a),statistic=statistic)


def inside(hull,points):
    return (points@hull.equations[:,:2].T+hull.equations[:,2]<=1e-9).all(axis=1)


def main():
    detail=pd.read_csv(OUT/'posture_results.csv')
    audit=pd.read_csv(OUT/'kinematic_audit.csv')
    assert len(detail)==166 and detail.subject.nunique()==14
    assert not detail.duplicated(['subject','posture','muscle']).any()
    participants=[];change_rows=[]
    for (subject,muscle),g in detail.groupby(['subject','muscle']):
        base=g.loc[g.posture=='GAS1'].iloc[0]
        contrast=g.loc[g.posture!='GAS1'].copy()
        contrast['direct_change_mm']=contrast.direct_mm-base.direct_mm
        contrast['model_change_mm']=contrast.gait2392_mm-base.gait2392_mm
        contrast['change_error_mm']=contrast.model_change_mm-contrast.direct_change_mm
        change_rows.append(contrast)
        measured_rom=float(np.ptp(g.direct_mm))
        model_rom=float(np.ptp(g.gait2392_mm))
        participants.append(dict(subject=subject,muscle=muscle,n_postures=len(g),
            mean_bias_mm=float(g.error_mm.mean()),mean_bias_pct=float(g.error_pct.mean()),
            mean_absolute_error_mm=float(g.error_mm.abs().mean()),
            mean_absolute_error_pct=float(g.error_pct.abs().mean()),
            across_posture_correlation=float(np.corrcoef(g.direct_mm,g.gait2392_mm)[0,1]),
            change_mae_mm=float(contrast.change_error_mm.abs().mean()),
            change_rmse_mm=float(np.sqrt(np.mean(contrast.change_error_mm**2))),
            change_mae_pct_measured_rom=float(100*contrast.change_error_mm.abs().mean()/measured_rom),
            measured_rom_mm=measured_rom,model_rom_mm=model_rom,
            rom_signed_error_pct=float(100*(model_rom-measured_rom)/measured_rom),
            rom_absolute_error_pct=float(100*abs(model_rom-measured_rom)/measured_rom)))
    participants=pd.DataFrame(participants)
    changes=pd.concat(change_rows,ignore_index=True)
    participants.to_csv(OUT/'participant_metrics.csv',index=False)
    changes.to_csv(OUT/'change_results.csv',index=False)
    summaries=[];summary={}
    for muscle,g in participants.groupby('muscle'):
        summary[muscle]={}
        for metric in participants.columns[3:]:
            result=interval(g[metric]);summary[muscle][metric]=result
            summaries.append(dict(muscle=muscle,metric=metric,**result))
    pd.DataFrame(summaries).to_csv(OUT/'participant_summary.csv',index=False)
    detail.groupby(['muscle','posture']).agg(n=('subject','nunique'),
        mean_bias_mm=('error_mm','mean'),median_bias_mm=('error_mm','median'),
        median_absolute_error_mm=('error_mm',lambda v:np.median(np.abs(v))),
        median_bias_pct=('error_pct','median')).reset_index().to_csv(OUT/'posture_summary.csv',index=False)

    # Cross-check source-model lengths against the archived analysis. No old
    # values are used to fit, shift, rescale, or select the new model predictions.
    prior=pd.read_csv(ROOT/'inputs/nordez/nordez_direct_mtu_multi_subject_detail.csv')
    prior['muscle']=prior.muscle.map({'gasmed_r':'med_gas_r','gaslat_r':'lat_gas_r'})
    paired=detail.merge(prior[['subject','posture','muscle','direct_mm','opensim_mm']],
        on=['subject','posture','muscle'],suffixes=('','_archived'),validate='one_to_one')
    comparison=dict(n_records=len(paired),
        max_ultrasound_difference_mm=float(np.max(np.abs(paired.direct_mm-paired.direct_mm_archived))),
        max_source_model_difference_mm=float(np.max(np.abs(paired.donor_model_mm-paired.opensim_mm))))
    paired['donor_reproduction_difference_mm']=paired.donor_model_mm-paired.opensim_mm
    paired[['subject','posture','muscle','donor_reproduction_difference_mm']].to_csv(OUT/'source_reproduction.csv',index=False)

    angles=pd.read_csv(ROOT/'inputs/gaitex/paired_angles.csv')
    static=detail.loc[detail.muscle=='med_gas_r',['subject','posture','knee_flexion_deg','ankle_dorsiflexion_deg']].copy()
    xy=static[['knee_flexion_deg','ankle_dorsiflexion_deg']].to_numpy()
    gaitxy=angles[['knee_flexion_deg','ankle_dorsiflexion_deg']].to_numpy()
    hull=ConvexHull(xy)
    angles['inside_pooled_hull']=inside(hull,gaitxy)
    angles['nearest_static_distance_deg']=distance_matrix(gaitxy,xy).min(axis=1)
    # Store per-Nordez-participant hull results, showing the influence of pooling
    # different people. There is no participant matching across these cohorts.
    individual=[]
    for subject,g in static.groupby('subject'):
        local=ConvexHull(g[['knee_flexion_deg','ankle_dorsiflexion_deg']].to_numpy())
        mask=inside(local,gaitxy)
        for modality in ['imu','optical']:
            select=angles.modality.to_numpy()==modality
            individual.append(dict(nordez_subject=subject,modality=modality,
                gaitex_samples_inside_pct=float(100*np.mean(mask[select]))))
    individual=pd.DataFrame(individual)
    individual.to_csv(OUT/'coverage_by_nordez_hull.csv',index=False)
    coverage=angles.groupby(['subject','modality']).agg(
        inside_fraction=('inside_pooled_hull','mean'),
        median_nearest_distance_deg=('nearest_static_distance_deg','median'),
        p95_nearest_distance_deg=('nearest_static_distance_deg',lambda x:np.quantile(x,.95))).reset_index()
    coverage['inside_pct']=100*coverage.inside_fraction
    coverage.to_csv(OUT/'coverage_by_gaitex_participant.csv',index=False)
    angles.to_csv(OUT/'coverage_by_sample.csv',index=False)
    static.to_csv(OUT/'static_joint_configurations.csv',index=False)
    cov_summary={}
    for modality,g in coverage.groupby('modality'):
        raw=angles.loc[angles.modality==modality]
        per_hull=individual.loc[individual.modality==modality,'gaitex_samples_inside_pct']
        cov_summary[modality]=dict(n_samples=len(raw),
            mean_participant_inside_pct=interval(g.inside_pct,'mean'),
            median_participant_inside_pct=interval(g.inside_pct),
            median_participant_nearest_distance_deg=interval(g.median_nearest_distance_deg),
            pooled_nearest_distance_median_deg=float(raw.nearest_static_distance_deg.median()),
            pooled_nearest_distance_p95_deg=float(raw.nearest_static_distance_deg.quantile(.95)),
            individual_nordez_hull_coverage_median_pct=float(per_hull.median()),
            individual_nordez_hull_coverage_range_pct=[float(per_hull.min()),float(per_hull.max())])

    summary_out=dict(n_participants=detail.subject.nunique(),n_postures=len(audit),
        n_lengths=len(detail),n_change_scores=len(changes),reference_posture='GAS1',
        bootstrap_draws=DRAWS,bootstrap_seed=SEED,
        estimand='Median of participant-level outcomes; participants are equally weighted.',
        muscles=summary,coverage=cov_summary,provenance_check=comparison,
        quality=dict(marker_rmse_median_mm=float(audit.marker_rmse_mm.median()),
            marker_rmse_range_mm=[float(audit.marker_rmse_mm.min()),float(audit.marker_rmse_mm.max())],
            marker_max_error_mm=float(audit.marker_max_error_mm.max()),
            max_skeleton_position_difference_mm=float(audit.max_skeleton_position_difference_mm.max()),
            max_skeleton_rotation_difference_deg=float(audit.max_skeleton_rotation_difference_deg.max())),
        interpretation='Static external geometry benchmark with marker-derived kinematics and independently measured ultrasound lengths. No ultrasound parameter fitting. Does not establish dynamic or IMU anatomical accuracy; angular hull inclusion is descriptive only.')
    (OUT/'summary.json').write_text(json.dumps(summary_out,indent=2)+'\n')

    # Review figure only; the manuscript's seven existing figures are preserved.
    fig,axes=plt.subplots(2,2,figsize=(10,8.2),layout='constrained')
    colors=plt.get_cmap('tab20')(np.linspace(0,1,14))
    for color,subject in zip(colors,sorted(detail.subject.unique())):
        g=detail.loc[(detail.subject==subject)&(detail.muscle=='med_gas_r')]
        d=changes.loc[(changes.subject==subject)&(changes.muscle=='med_gas_r')]
        axes[0,0].scatter(g.direct_mm,g.gait2392_mm,s=24,color=color)
        axes[0,1].scatter(d.direct_change_mm,d.model_change_mm,s=24,color=color)
    for ax in axes[0]:
        limits=[min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1])]
        ax.plot(limits,limits,'k--',lw=1);ax.set_xlim(limits);ax.set_ylim(limits)
        ax.grid(alpha=.15)
    axes[0,0].set(xlabel='3D-ultrasound MTU length (mm)',ylabel='Gait2392 MTU length (mm)',title='A  Medial gastrocnemius: absolute length')
    axes[0,1].set(xlabel='3D-ultrasound change from GAS1 (mm)',ylabel='Gait2392 change from GAS1 (mm)',title='B  Medial gastrocnemius: length changes')
    pm=participants.loc[participants.muscle=='med_gas_r']
    axes[1,0].bar(np.arange(14)-.18,pm.mean_absolute_error_mm,width=.36,label='Absolute-length MAE',color='#2166ac')
    axes[1,0].bar(np.arange(14)+.18,pm.change_mae_mm,width=.36,label='Change MAE',color='#d6604d')
    axes[1,0].set(xticks=np.arange(14),xticklabels=pm.subject, ylabel='Participant mean absolute error (mm)',title='C  Participant heterogeneity')
    axes[1,0].tick_params(axis='x',rotation=60);axes[1,0].legend(frameon=False,fontsize=8)
    omc=angles.loc[angles.modality=='optical']
    axes[1,1].scatter(omc.knee_flexion_deg,omc.ankle_dorsiflexion_deg,s=1,alpha=.15,label='GAITEX optical samples',color='#2166ac')
    axes[1,1].scatter(xy[:,0],xy[:,1],s=20,color='#b2182b',label='Nordez static poses')
    closed=np.r_[hull.vertices,hull.vertices[0]]
    axes[1,1].plot(xy[closed,0],xy[closed,1],color='#b2182b',lw=1)
    axes[1,1].set(xlabel='Knee flexion (degrees)',ylabel='Ankle dorsiflexion (degrees)',title='D  Angular overlap; hull is not validation')
    axes[1,1].legend(frameon=False,fontsize=8)
    for ext in ['png','pdf']:
        fig.savefig(OUT/'figures'/f'static_geometry_review.{ext}',dpi=220)
    print(json.dumps(summary_out,indent=2))


if __name__=='__main__':
    main()
