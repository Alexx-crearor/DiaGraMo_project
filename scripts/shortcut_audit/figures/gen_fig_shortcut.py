"""Plot existing shortcut CSV outputs only; no fit, tuning or participant data."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ..core import OUT


def render():
    folder=OUT/'figures';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    labels={'M0':'M0\nBaseline','M1':'M1\nQuality only','M2':'M2\nMotor groups','M3':'M3\nSpatially normalized'}
    colors={'M0':'#777777','M1':'#E69F00','M2':'#0072B2','M3':'#009E73'}
    metrics=pd.read_csv(OUT/'MODEL_METRICS.csv');f=metrics[metrics.f1_macro.notna()]
    fig,ax=plt.subplots(figsize=(8.6,5.3));x=np.arange(len(f))
    bars=ax.bar(x,f.f1_macro,color=[colors[n] for n in f.model],width=.60,zorder=3)
    ax.set_xticks(x,[labels[n] for n in f.model]);ax.set_ylim(0,1);ax.set_ylabel('Participant-level pooled OOF Macro-F1')
    ax.set_title('Shortcut audit: same 258 participants and six folds',pad=16)
    ax.grid(axis='y',alpha=.18,zorder=0)
    for bar,value in zip(bars,f.f1_macro):ax.text(bar.get_x()+bar.get_width()/2,value+.018,f'{value:.4f}',ha='center',va='bottom')
    fig.text(.5,.025,'Fixed LightGBM / Train-only preprocessing / seed42 / exploratory sensitivity analyses',ha='center',fontsize=9,color='#444444')
    fig.tight_layout(rect=[0,.055,1,1])
    for suffix in ['png','svg','pdf']:fig.savefig(folder/f'model_comparison.{suffix}')
    plt.close(fig)
    paired=pd.read_csv(OUT/'PAIRED_COMPARISON.csv');p=paired[paired.status=='COMPLETE']
    fig,ax=plt.subplots(figsize=(8.6,4.9));yy=np.arange(len(p))
    ax.axvline(0,color='#555555',ls='--',lw=1.2,zorder=1)
    for y,row in zip(yy,p.itertuples()):
        ax.hlines(y,row.ci95_low,row.ci95_high,color=colors[row.model],lw=3,zorder=2)
        ax.scatter(row.delta_f1_macro,y,color=colors[row.model],s=65,zorder=3)
        ax.text(.99,y,f'{row.delta_f1_macro:+.4f} [{row.ci95_low:+.4f}, {row.ci95_high:+.4f}]',transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=9)
    ax.set_yticks(yy,[f'{n} − M0' for n in p.model]);ax.invert_yaxis()
    if len(p):
        lo=min(0.,p.ci95_low.min());hi=max(0.,p.ci95_high.max());padding=max(.025,(hi-lo)*.15)
        ax.set_xlim(lo-padding,hi+padding);ax.set_ylim(len(p)-.5,-.65)
    ax.set_xlabel('Δ Macro-F1 versus protected Kinematic LightGBM (M0)')
    ax.set_title('Paired participant bootstrap: point estimate and 95% CI',pad=16)
    ax.grid(axis='x',alpha=.18)
    fig.text(.5,.025,'2,000 matched IID OOF resamples; fixed models. CI does not establish source invariance.',ha='center',fontsize=9,color='#444444')
    fig.tight_layout(rect=[0,.06,1,1])
    for suffix in ['png','svg','pdf']:fig.savefig(folder/f'paired_ci.{suffix}')
    plt.close(fig)


if __name__=='__main__':render()
