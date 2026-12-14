from pathlib import Path
import csv,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.linewidth':.6,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.labelpad':2})
data={n:list(csv.DictReader(open('results/processed/'+n+'.csv'))) for n in ['runs','phases']}
models=[('bert','BERT','#205596','o'),('distilbert','DistilBERT','#b6460a','s'),('albert','ALBERT','#08725b','^')]
def values(m,n,k,p):
 a=[float(x[k]) for x in data['runs' if k=='f1' else 'phases'] if x['model']==m and int(x['n'])==n and x.get('phase')==p]
 assert len(a)==5
 return st.mean(a),st.stdev(a)
def prep(ax,label,xlabel):
 ax.grid(axis='y',lw=.45,color='#ccd5dd')
 ax.set_axisbelow(True)
 ax.set_ylabel(label)
 ax.set_xlabel(xlabel)
 ax.tick_params(length=2.5,pad=2)
 ax.yaxis.set_major_locator(MaxNLocator(5))
def save(fig,name):
 h,l=fig.axes[0].get_legend_handles_labels()
 fig.legend(h,l,ncol=3,loc='upper center',frameon=False,borderaxespad=.1)
 fig.savefig(Path('paper')/(name+'.pdf'))
for train in [True,False]:
 fig,axes=plt.subplots(1,4,figsize=(7.12,2.36))
 fig.subplots_adjust(top=.84,bottom=.21,left=.064,right=.986,wspace=.58)
 for ax,(k,y) in zip(axes,([('f1','Positive F1'),('seconds','Fit time (s)'),('soc_j','Chip energy (J)'),('rss_gib','Peak RSS (GiB)')] if train else [('seconds','Pass time (s)'),('soc_j','Chip energy (J)'),('rss_gib','Peak RSS (GiB)'),('mps_driver_gib','Metal driver (GiB)')])):
  xx=[512,1024,2048] if train else [256,512,1024,2048]
  for m,label,c,mark in models:
   pts=[values(m,n if train else 2048,k,None if k=='f1' else 'train' if train else 'evaluate' if n==2048 else 'inference_'+str(n)) for n in xx]
   ax.errorbar(range(len(xx)),[v for v,s in pts],yerr=[s for v,s in pts],color=c,marker=mark,lw=1,ms=3.2,capsize=1.7,label=label)
  ax.set_xticks(range(len(xx)),xx,fontsize=6.7)
  ax.set_xlim(-.18,len(xx)-.82)
  ax.set_ylim(bottom=0 if k not in ['f1','rss_gib'] else .35 if k=='f1' else .55)
  if k=='mps_driver_gib':ax.set_ylim(0,1.18)
  prep(ax,y,'Training reviews' if train else 'Reviews per pass')
 save(fig,'fit' if train else 'predict')
fig,axes=plt.subplots(1,2,figsize=(7.12,2.60))
fig.subplots_adjust(top=.85,bottom=.20,left=.085,right=.984,wspace=.25)
for ax,p in zip(axes,['train','evaluate']):
 for m,label,c,mark in models:
  x,xerr=values(m,2048,'soc_j',p)
  y,yerr=values(m,2048,'f1',None)
  ax.errorbar(x,y,xerr=xerr,yerr=yerr,fmt=mark,ms=4,capsize=2,color=c,label=label)
 ax.set_ylim(.75,.855)
 prep(ax,'Positive F1' if p=='train' else '','Chip energy per fit (J)' if p=='train' else 'Chip energy per 2048 predictions (J)')
save(fig,'tradeoff')
