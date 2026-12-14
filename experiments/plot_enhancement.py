"""Vector figures for paired original fits and the supplementary length study."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from experiments.plot_results import STYLE, format_ax, save
from experiments.analyze import MODELS


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def pairs(root,out,preview):
    stats=records(root/'confirmatory'/'paired_statistics.csv')
    raw=records(root/'confirmatory'/'paired_seed_effects.csv')
    fig,axes=plt.subplots(2,3,figsize=(8.05,4.2),layout='constrained')
    specs=[('quality','f1','Positive F1 (percentage points)',100),('train','seconds','Fit time (s)',1),
           ('train','soc_j','Fit SoC energy (J)',1),('evaluate','seconds','Inference time (s/pass)',1),
           ('evaluate','soc_j','Inference SoC energy (J/pass)',1),
           ('evaluate','joules_per_correct','Inference (J/correct review)',1)]
    for ax,(phase,metric,title,scale) in zip(axes.flat,specs,strict=True):
        ax.axvline(0,color='#7f8992',lw=.8,ls='--')
        for y,model in enumerate(('albert','distilbert')):
            color,marker=STYLE[model]
            row=next(r for r in stats if (r['variant'],r['phase'],r['metric'])==(model,phase,metric))
            center,lo,hi=(float(row[k])*scale for k in ('paired_mean_difference','t95_low','t95_high'))
            seeds=[float(s['difference'])*scale for s in raw if (s['variant'],s['phase'],s['metric'])==(model,phase,metric)]
            ax.scatter(seeds,np.linspace(y-.13,y+.13,len(seeds)),color=color,alpha=.30,s=15,zorder=3)
            ax.errorbar(center,y,xerr=[[center-lo],[hi-center]],marker=marker,color=color,lw=1.6,capsize=3,zorder=4)
        ax.set_ylim(-.38,1.38); ax.set_yticks([0,1],['ALBERT','DistilBERT'] if ax in axes[:,0] else [])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel(title); ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0); ax.grid(axis='x',color='#e0e4e7',lw=.55)
    fig.supxlabel('Paired differences versus BERT at n = 2,048. Bars show conditional 95% t intervals.',fontsize=9)
    save(fig,'paired_core_effects',out,preview)


def sequence(root,out,preview):
    table=records(root/'sequence'/'summary.csv')
    scores=records(root/'sequence'/'runs.csv')
    phases=records(root/'sequence'/'phases.csv')
    sizes=(96,128,256)
    specs=[('quality','f1','Positive F1',1),('quality','evaluate_fraction_tokens_retained','Test tokens retained (%)',100),
           ('train','seconds','Fit time (s)',1),('evaluate','reviews_per_second','Inference reviews/s',1),
           ('train','soc_j','Fit SoC energy (J)',1),('evaluate','soc_j','Inference SoC energy (J/pass)',1)]
    fig,axes=plt.subplots(2,3,figsize=(8.15,4.65),layout='constrained')
    for ax,(phase,metric,label,scale) in zip(axes.flat,specs,strict=True):
        datasets=scores if phase=='quality' else [r for r in phases if r['phase']==phase]
        for model,(color,marker) in STYLE.items():
            summary=sorted([r for r in table if (r['model'],r['phase'],r['metric'])==(model,phase,metric)],key=lambda r:int(r['length']))
            for seed in (11,37,71):
                points=sorted([r for r in datasets if r['model']==model and int(r['seed'])==seed],key=lambda r:int(r['length']))
                if points: ax.plot([int(r['length']) for r in points],[float(r[metric])*scale for r in points],color=color,alpha=.21,lw=.6,zorder=2)
            ax.errorbar([int(r['length']) for r in summary],[float(r['mean'])*scale for r in summary],
                        yerr=[float(r['sd'] or 0)*scale for r in summary],marker=marker,color=color,lw=1.4,capsize=2.5,label=MODELS[model])
        ax.set_xticks(sizes); format_ax(ax,label)
        ax.set_ylim(bottom=0,top=1 if metric=='f1' else 100 if 'retained' in metric else None)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
    fig.supxlabel('Padded token positions. Lines show seeds, points and bars show mean ± sample SD.',fontsize=9)
    save(fig,'sequence_quality_cost',out,preview)

    fig,axes=plt.subplots(1,3,figsize=(8.3,2.75),layout='constrained')
    for ax,phase in zip(axes[:2],('train','evaluate'),strict=True):
        for model,(color,marker) in STYLE.items():
            values={int(r['length']):float(r['mean']) for r in table if (r['model'],r['phase'],r['metric'])==(model,phase,'seconds')}
            theoretical={int(r['length']):float(r['dense_macs_per_review']) for r in scores if r['model']==model}
            ax.plot(sizes,[values[x]/values[96] for x in sizes],color=color,marker=marker,lw=1.35)
            ax.plot(sizes,[theoretical[x]/theoretical[96] for x in sizes],color=color,ls=':',lw=1.2,alpha=.8)
        ax.set_title('Fit' if phase=='train' else 'Inference')
        ax.set_xlabel('Padded positions'); ax.set_xticks(sizes); format_ax(ax,'Ratio to 96 positions')
    for model,(color,marker) in STYLE.items():
        selected=[r for r in table if (r['model'],r['phase'],r['metric'])==(model,'train','mps_tensor_gib')]
        memory=[r for r in phases if r['phase']=='train' and r['model']==model]
        for seed in (11,37,71):
            points=sorted([r for r in memory if int(r['seed'])==seed],key=lambda r:int(r['length']))
            axes[2].plot([int(r['length']) for r in points],[float(r['mps_tensor_gib']) for r in points],
                         color=color,alpha=.25,lw=.7)
        axes[2].plot([int(r['length']) for r in selected],[float(r['mean']) for r in selected],
                     color=color,marker=marker,lw=1.35)
    axes[2].set_xlabel('Padded positions'); axes[2].set_xticks(sizes); format_ax(axes[2],'Fit tensor peak (GiB)'); axes[2].set_ylim(bottom=0)
    keys=[Line2D([],[],color=color,marker=marker,label=MODELS[m]) for m,(color,marker) in STYLE.items()]
    keys.extend([Line2D([],[],color='#515962',label='Measured time'),Line2D([],[],color='#515962',ls=':',label='Dense MACs')])
    fig.legend(handles=keys,loc='outside upper center',ncol=5,frameon=False,fontsize=8)
    save(fig,'sequence_theory_memory',out,preview)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed',type=Path,default=Path('results/processed/v2'))
    parser.add_argument('--out',type=Path,default=Path('figures/v2'))
    parser.add_argument('--preview',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.preview: args.preview.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    pairs(args.processed,args.out,args.preview)
    if (args.processed/'sequence'/'summary.csv').exists():
        sequence(args.processed,args.out,args.preview)


if __name__=='__main__':
    main()
