"""Regenerate manuscript tables from an independently audited complete cohort only."""
from pathlib import Path
import csv,sys,json,statistics as st,math
base=Path(sys.argv[1])
target=Path('paper')
models={'bert':'BERT','distilbert':'DistilBERT','albert':'ALBERT'}
sizes=[512,1024,2048]
seeds=[11,23,37,53,71]
cells={}
for f in sorted(base.glob('*/result.json')):
    r=json.loads(f.read_text())
    if r['status']!='complete':continue
    key=(r['model'],r['size'],r['seed'])
    assert key not in cells
    row=dict(r['metrics'])
    for name,v in r['phases'].items():
        k=v.get('repeats_in_window',1)
        for field,value in [('s',v['seconds']/k),('J',v['soc_energy']['estimate_j']/k),('GPU',v['soc_energy']['gpu_j']/k),('RSS',v['peak_sampled_rss_bytes']/2**30),('MPS',v['peak_sampled_mps_tensor_bytes']/2**30),('W',v['soc_energy']['estimate_j']/v['seconds'])]:
            row[name+field]=value
    cells[key]=row
assert len(cells)==45
def vector(m,n,k):return [cells[m,n,s][k] for s in seeds]
def pair(v,places):
    return ('$%.*f\\pm%.*f$'%(places,st.mean(v),places,st.stdev(v)))
def table(keys,labels,caption,label,places,scale):
    lines=[r'\begin{table*}[t]',r'\caption{'+caption+r'}\label{'+label+'}',r'\centering\footnotesize',r'\begin{tabular}{lr'+'r'*len(keys)+'}',r'\toprule','Model & $n$ & '+' & '.join(labels)+r'\\',r'\midrule']
    for m,display in models.items():
        for n in sizes:
            lines.append((display if n==512 else '')+' & '+str(n)+' & '+' & '.join(pair([scale*x for x in vector(m,n,k)],p) for k,p in zip(keys,places))+r'\\')
        lines.append(r'\midrule')
    lines[-1]=r'\bottomrule'
    return '\n'.join(lines+[r'\end{tabular}',r'\end{table*}'])+'\n'
t=table(['accuracy','precision','recall','f1'],['Accuracy','Precision','Recall','F1'],'Performance on the same 2048 test reviews. Means and sample standard deviations in percent over five paired seeds. Precision, recall and F1 refer to positive sentiment.','tab:quality',[2]*4,100)
for name,phase in [('train','Fine-tuning for one epoch'),('evaluate','Prediction per 2048-review pass')]:
    t+=table([name+k for k in ['s','J','GPU','RSS','MPS']],['Time (s)','Chip (J)','GPU (J)','RSS (GiB)','MPS (GiB)'],phase+r'. Mean $\pm$ sample SD over five fits. Chip energy includes the GPU. RSS and Metal tensor memory are separate sampled peaks.','tab:'+name,[2,1,1,2,2],1)
(target/'tables.tex').write_text(t.replace(r'$\pm$','±').replace(r'\pm',' ± ').replace('$',''))
for m in models:
    for n in sizes:
        print(m,n,' '.join('%s=%.4f'%(k,st.mean(vector(m,n,k))) for k in ['accuracy','f1','trains','trainJ','trainW','evaluates','evaluateJ','evaluateW','trainRSS','trainMPS']))
    for key in ['f1','trains','trainJ','evaluates','evaluateJ']:
        values=vector(m,2048,key)
        ref=vector('bert',2048,key)
        diff=[a-b for a,b in zip(values,ref)]
        print(key,'diff,sd,min,max,ratio',*(round(x,5) for x in [st.mean(diff),st.stdev(diff),min(diff),max(diff),st.mean(values)/st.mean(ref)]))
    print('relative growth',[(k,round(st.mean(vector(m,2048,k))/st.mean(vector(m,512,k)),3)) for k in ['trains','trainJ','evaluates','evaluateJ']])
