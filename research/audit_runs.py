"""Independent raw-result checks. Run with .venv/bin/python research/audit_runs.py results/raw/NAME."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,hashlib,math
import numpy as np
import pyarrow.parquet as pq
base=Path(sys.argv[1])
pilot=base.name not in ('core','core_ac')
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assets=read(Path('configs/assets.json'))
cfg=read(base/'config.json')
def split(which):
    p,=Path('.cache/assets/imdb/plain_text').glob(which+'-*.parquet')
    t=pq.read_table(p,use_threads=False)
    return np.array([hashlib.sha256(x.as_py().encode()).digest() for x in t['text']],dtype='V32'),t['label'].to_numpy()
tr,y=split('train')
te,z=(tr,y) if pilot else split('test')
held=set() if pilot else set(te.tolist())
records={}
members={}
tests=set()
counts=Counter()
power=[]
change=[]
if not pilot:
    eligible=np.array(sorted(i for i in np.unique(tr,return_index=True)[1] if bytes(tr[i]) not in held))
    def sample(pool,lab,seed,count):
        rng=np.random.default_rng(seed)
        return np.stack([rng.permutation(pool[lab[pool]==k])[:count//2] for k in [0,1]],axis=1).reshape(-1)
    keep=np.setdiff1d(eligible,sample(eligible,y,cfg['split_seed'],cfg['heldout_size']))
    official=sample(np.arange(len(te)),z,cfg['split_seed'],cfg['eval_count'])
    assert len(eligible)==24781 and len(set(te[official].tolist()))==2047
failures=list(base.glob('*/failure.txt'))
print('failed attempts',len(failures),Counter(x.read_text().splitlines()[-1] for x in failures))
for file in sorted(base.glob('*/result.json')):
    r=read(file)
    if r['status']!='complete': continue
    p=file.parent
    c=r['config']
    assert c==cfg
    key=m,n,s=r['model'],r['size'],r['seed']
    assert key not in records and m in c['models'] and n in c['sizes'] and s in c['seeds']
    prov=read(p/'provenance.json')
    assert prov['checkpoint']==assets[m] and prov['dataset']==assets['imdb'] and prov['config_sha256']==sha(base/'config.json')
    assert r['parameters']==r['trainable_parameters'] and r['training_completed']
    idx=np.load(p/'split_indices.npz')
    a,b=idx['train'],idx['evaluate']
    assert len(set(a))==n and len(set(b))==len(b)
    assert min(a)>=0 and max(a)<len(y) and min(b)>=0 and max(b)<len(z)
    assert y[a].sum()*2==n and z[b].sum()*2==len(b)
    overlap=set(tr[a].tolist()) & (set(te[b].tolist()) if pilot else held)
    if overlap: print('OVERLAP',key,len(overlap))
    if not pilot: assert not overlap and len(set(tr[a].tolist()))==n
    assert np.array_equal(members.setdefault((s,n),a),a)
    tests.add(hashlib.sha256(b.tobytes()).hexdigest())
    if not pilot:
        assert all(sha(Path(k))==h for k,h in prov['code_sha256'].items())
        assert np.array_equal(a,sample(keep,y,cfg['membership_seed'],n))
        assert np.array_equal(b,official)
        assert np.array_equal(idx['train_text_sha256'],tr[a]) and np.array_equal(idx['evaluate_text_sha256'],te[b])
        assert all(x>0 for x in r['verified_weight_update_max_abs_delta'].values())
        assert len(r['verified_weight_update_max_abs_delta'])>=2
        token=np.load(p/'token_lengths.npz')
        for part in ['train','evaluate']:
            assert np.array_equal(token[part+'_used'],np.minimum(token[part+'_original'],c['max_length']))
        soc=[json.loads(x) for x in (p/'soc_power.jsonl').read_text().splitlines()]
        times=np.array([x['t'] for x in soc])
        assert np.all(np.diff(times)>0)
    pred=np.load(p/'predictions.npz')
    assert np.array_equal(pred['indices'],b) and np.array_equal(pred['labels'],z[b])
    logits=pred['logits']
    assert logits.shape==(len(b),2) and np.isfinite(logits).all()
    estimates=logits.argmax(1)
    tn,fp,fn,tp=np.bincount(z[b]*2+estimates,minlength=4).tolist()
    met=dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(b),precision=tp/max(tp+fp,1),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))
    for k,v in met.items(): assert math.isclose(v,r['metrics'][k],abs_tol=1e-10),(key,k)
    if not pilot:
        distinct=np.unique(te[b],return_index=True)[1]
        t,u,w,j=np.bincount(2*z[b[distinct]]+estimates[distinct],minlength=4).tolist()
        change.append(abs(2*j/(2*j+u+w)-met['f1']))
    loss=np.load(p/'train_losses.npy')
    assert np.isfinite(loss).all() and len(loss)==math.ceil(n/c['train_batch'])*c['epochs']
    trace=[json.loads(x) for x in (p/'telemetry.jsonl').read_text().splitlines()]
    end=0
    for name,v in r['phases'].items():
        assert end<=v['start']<v['end'] and math.isclose(v['seconds'],v['end']-v['start'])
        end=v['end']
        assert v['padded_tokens']==v['examples']*c['max_length']>=v['nonpadding_tokens']>0
        window=[x for x in trace if v['start']<=x['t']<=end]
        for field in ['rss_bytes','mps_tensor_bytes','mps_driver_bytes']:
            if window and field in window[0]: assert max(x[field] for x in window)==v['peak_sampled_'+field]
        if not pilot:
            assert all(x['ExternalConnected']==(base.name=='core_ac') for x in trace),(key,name,v['power_states'])
            duration=np.diff(np.clip(times,v['start'],end))
            duration[np.diff(times)>2.5*c['soc_interval_seconds']]=0
            info=v['soc_energy']
            assert np.isclose(duration.sum()/v['seconds'],info['coverage_fraction']) and info['coverage_fraction']>=.97
            for field,domain in [('estimate_j','chip_power'),('gpu_j','gpu_power')]:
                joules=duration @ np.array([x['reading'][domain] for x in soc[1:]])
                assert joules>0 and math.isclose(info[field],joules,rel_tol=1e-8),(key,name,field)
            power.append(info['coverage_fraction'])
            if name!='train':
                assert v['seconds']>=10 and v['examples']==v['repeats_in_window']*(len(b) if name=='evaluate' else int(name.split('_')[-1]))
        if v.get('battery_discharge' ,{}).get('estimate_j') is not None: counts[name]+=1
    records[key]=r
    print(p.name,r['parameters'],'steps',len(loss),'test' if not pilot else 'validation',len(b),'single class',len(set(estimates))==1)
assert len(tests)==1
for seed in cfg['seeds']:
    aa=[members[seed,n] for n in sorted(cfg['sizes']) if (seed,n) in members]
    for u,v in zip(aa,aa[1:]): assert np.array_equal(u,v[:len(u)])
print('distinct training memberships by size',{n:len({v.tobytes() for (_,size),v in members.items() if size==n}) for n in cfg['sizes']})
if power: print('integrated chip and GPU windows',len(power),'minimum coverage',min(power),'maximum distinct-text F1 change',max(change))
print('battery estimates present',dict(counts))
print('verified predictions, paired splits, loss and memory traces',len(records),'of',len(cfg['seeds'])*len(cfg['sizes'])*len(cfg['models']))
if '--partial' not in sys.argv: assert len(records)==len(cfg['seeds'])*len(cfg['sizes'])*len(cfg['models'])
