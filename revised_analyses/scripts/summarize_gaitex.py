"""Apply the manuscript's existing participant-bootstrap estimands after correction."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/gaitex_corrected'
N_BOOT=20000;SEED=20260929
LABELS={'glut_med1_r':'Gluteus medius','rect_fem_r':'Rectus femoris','vas_lat_r':'Vastus lateralis',
 'tib_ant_r':'Tibialis anterior','soleus_r':'Soleus','med_gas_r':'Medial gastrocnemius',
 'semimem_r':'Semimembranosus','semiten_r':'Semitendinosus','bifemlh_r':'Biceps femoris LH','bifemsh_r':'Biceps femoris SH'}

def cluster_median_ci(frame,metric,rng):
    blocks=np.stack([g[metric].to_numpy() for _,g in frame.groupby('subject',sort=True)])
    draws=rng.integers(0,len(blocks),size=(N_BOOT,len(blocks)))
    boot=np.median(blocks[draws].reshape(N_BOOT,-1),axis=1)
    return np.quantile(boot,[.025,.975]).tolist()

def main():
    ng=pd.read_csv(OUT/'gaitex_same_subject_mtu_metrics.csv')
    assert len(ng)==540 and ng.subject.nunique()==18
    rng=np.random.default_rng(SEED)
    summary={'participants':18,'muscle_segments':540,'bootstrap_resamples':N_BOOT}
    for metric in ['corr','nrmse_pct_of_imu_rom']:
        summary[metric]=dict(median=float(ng[metric].median()),
            participant_cluster_95pct_ci=cluster_median_ci(ng,metric,rng),
            iqr=ng[metric].quantile([.25,.75]).tolist())
    summary['natural_nrmse_above_50pct']=dict(count=int((ng.nrmse_pct_of_imu_rom>50).sum()),denominator=len(ng))
    rows=[]
    for muscle,g in ng.groupby('muscle',sort=True):
        rows.append(dict(muscle=muscle,n=len(g),median_corr=float(g['corr'].median()),
            corr_95pct_ci=cluster_median_ci(g,'corr',rng),
            median_nrmse_pct=float(g.nrmse_pct_of_imu_rom.median()),
            nrmse_95pct_ci=cluster_median_ci(g,'nrmse_pct_of_imu_rom',rng)))
    agreement=pd.DataFrame(rows)
    agreement.to_csv(OUT/'natural_agreement_by_muscle.csv',index=False)
    summary['by_muscle']=rows
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

    # Match the prior coordinate diagnostic's common participant resamples.
    seg=pd.read_csv(OUT/'coordinate_segment_metrics.csv')
    people=sorted(seg.subject.unique())
    rng=np.random.default_rng(SEED);indices=rng.integers(0,len(people),size=(N_BOOT,len(people)))
    metrics=[];contrasts=[]
    for (condition,muscle),g in seg.groupby(['condition','muscle']):
        for metric in ['rmse_mm','nrmse_pct_fixed_original_imu_rom','correlation','centered_rmse_mm']:
            values=np.stack([g.loc[g.subject==s,metric].to_numpy() for s in people])
            draws=np.median(values[indices].reshape(N_BOOT,-1),axis=1)
            lo,hi=np.quantile(draws,[.025,.975])
            metrics.append(dict(condition=condition,muscle=muscle,metric=metric,median=float(np.median(values)),low=float(lo),high=float(hi)))
    for muscle,g in seg.groupby('muscle'):
        for metric in ['rmse_mm','nrmse_pct_fixed_original_imu_rom','correlation']:
            paired=g.groupby(['subject','condition'])[metric].median().unstack()
            for condition in paired.columns.drop('baseline'):
                delta=(paired[condition]-paired.baseline).to_numpy()
                lo,hi=np.quantile(np.median(delta[indices],axis=1),[.025,.975])
                contrasts.append(dict(muscle=muscle,condition=condition,metric=metric,
                    paired_median_difference=float(np.median(delta)),low=float(lo),high=float(hi)))
    pd.DataFrame(metrics).to_csv(OUT/'coordinate_muscle_summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'coordinate_paired_differences.csv',index=False)

    # Preserve Figure 6's original design, labels, colors, and resolution.
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    g=agreement.sort_values('median_nrmse_pct')
    fig,axes=plt.subplots(1,2,figsize=(9,5),sharey=True)
    y=np.arange(len(g))
    for ax,col,ci,title in zip(axes,['median_corr','median_nrmse_pct'],
                             ['corr_95pct_ci','nrmse_95pct_ci'],
                             ['A  Waveform correlation','B  NRMSE (% of IMU range)']):
        vals=g[col].to_numpy();bounds=np.asarray(g[ci].tolist())
        ax.errorbar(vals,y,xerr=[vals-bounds[:,0],bounds[:,1]-vals],fmt='o',color='#32678b',capsize=3)
        ax.set_title(title,loc='left');ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(y,g.muscle.map(LABELS));axes[0].invert_yaxis()
    axes[0].set_xlim(.4,1);axes[1].set_xlim(0,120)
    fig.suptitle('GAITEX natural gait: muscle medians and 95% participant-bootstrap intervals')
    fig.tight_layout();fig.savefig(OUT/'Figure_6.png',dpi=300)
    plt.close(fig)
    diagnostic=pd.DataFrame(metrics)
    g=diagnostic.loc[(diagnostic.muscle=='glut_med1_r')&(diagnostic.metric=='rmse_mm')].set_index('condition')
    conditions=['baseline','optical_hip_flexion_r','optical_hip_adduction_r','optical_hip_rotation_r','both_sagittal_hip']
    labels=['Original comparison','Optical hip flexion substituted','Optical hip adduction substituted',
            'Optical hip rotation substituted','Frontal/transverse hip fixed to zero\nin both streams']
    g=g.loc[conditions]
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.errorbar(g['median'],np.arange(5),xerr=[g['median']-g.low,g.high-g['median']],fmt='o',capsize=4,color='#32678b')
    ax.set_yticks(np.arange(5),labels);ax.invert_yaxis();ax.set_xlim(left=0)
    ax.set_xlabel('Gluteus medius MTU RMSE (mm)')
    ax.set_title('Coordinate diagnostic: 18 participants, 54 paired gait segments')
    fig.text(.5,.01,'Substituted optical inputs diagnose disagreement; they do not validate an IMU-only correction.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(OUT/'Figure_7.png',dpi=300);plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
