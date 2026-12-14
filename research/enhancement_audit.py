"""Derive independent phase diagnostics and tokenizer-equivalent collisions from raw evidence."""
import argparse
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import pyarrow.parquet as pq

from experiments.analyze import load_json, load_lines, metrics, write_csv


def input_signatures(tokenizer, text, cap):
    ids = tokenizer(text, add_special_tokens=True, max_length=cap, truncation=True,
                    padding=False, verbose=False)['input_ids']
    return np.array([hashlib.sha256(np.asarray(row, dtype='<i4').tobytes()).digest() for row in ids], dtype='V32')


def input_collision_audit(raw, out, lengths=(96, 128, 256)):
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    from transformers import AutoTokenizer

    observations = []
    data = Path('.cache/assets/imdb/plain_text')
    train, test = [pq.read_table(data/f'{part}-00000-of-00001.parquet',columns=['text','label'],use_threads=False)
                   for part in ('train','test')]
    groups = sorted(raw.glob('bert-n*-seed11-attempt*/split_indices.npz'))
    for split_path in groups:
        with np.load(split_path) as source:
            ai,bi=source['train'],source['evaluate']
        a = train.take(ai)
        b = test.take(bi)
        y = a['label'].to_numpy()
        z = b['label'].to_numpy()
        n = len(ai)
        for model in ('bert','distilbert','albert'):
            tokenizer=AutoTokenizer.from_pretrained(Path('.cache/assets')/model,local_files_only=True)
            for length in lengths if n==512 else (96,):
                train_sig,test_sig=[input_signatures(tokenizer,d['text'].to_pylist(),length) for d in (a,b)]
                common=np.intersect1d(train_sig,test_sig)
                arows=np.isin(train_sig,common)
                brows=np.isin(test_sig,common)
                different_label=sum(bool(np.any(y[train_sig==sig,None] != z[None,test_sig==sig])) for sig in common)
                connected=np.flatnonzero(brows)
                deltas=[]
                if length==96 and len(connected):
                    for p in sorted(raw.glob(f'{model}-n{n}-seed*-attempt*/predictions.npz')):
                        with np.load(p) as prediction:
                            if not np.array_equal(bi,prediction['indices']): raise ValueError('Evaluation ID order changed')
                            pred=prediction['logits'].argmax(1)
                        deltas.append(metrics(z[~brows],pred[~brows])['f1']-metrics(z,pred)['f1'])
                observations.append({'model':model,'n':n,'length':length,'overlapping_token_sequences':len(common),
                                     'train_rows_with_cross_split_match':int(arows.sum()),'test_rows_with_cross_split_match':len(connected),
                                     'cross_split_groups_with_label_conflict':different_label,
                                     'test_unique_token_sequences':len(np.unique(test_sig)),
                                     'largest_core_f1_change_after_exclusion':max(map(abs,deltas),default=0.) if length==96 else None,
                                     'test_ids':','.join(str(v) for v in bi[brows])})
    write_csv(out/'tokenized_collisions.csv',observations)


def clock_stats(raw, run_rows, out):
    rows=[]
    log=[x for x in load_lines(raw/'scheduler.jsonl') if x.get('event')=='start']
    order={Path(e['output']).name:idx for idx,e in enumerate(log,1)}
    for run in run_rows:
        path=Path(run['path']); result=load_json(path/'result.json'); cohort=path.parent.name
        soc=load_lines(path/'soc_power.jsonl'); tr=load_lines(path/'telemetry.jsonl')
        ts=np.array([x['t'] for x in soc]); dt=np.diff(ts)
        power={domain:np.array([x['reading'][domain] for x in soc[1:]]) for domain in ('chip_power','gpu_power')}
        temps=np.array([x['reading']['temp']['gpu_temp_avg'] for x in soc],dtype=float)
        valid=dt<=2.5*result['config']['soc_interval_seconds']
        if not np.all(dt>0): raise ValueError(f'Invalid timestamps in {path}')
        aligned=[]
        for phase,p in result['phases'].items():
            t0,t1=p['start'],p['end']; duration=t1-t0
            if aligned and t0<aligned[-1]: raise ValueError('Overlapping phase timers')
            aligned.append(t1)
            window=(ts>=t0)&(ts<=t1)
            cover=np.diff(np.clip(ts,t0,t1))*valid
            edge=(ts[:-1]<t0)|(ts[1:]>t1)
            edge_j=cover*edge @ power['chip_power']
            check=duration*0 + np.sum(cover)/duration
            j=cover @ power['chip_power']; gpu=cover @ power['gpu_power']; recorded=p['soc_energy']
            if not all(math.isclose(a,b,rel_tol=1e-8) for a,b in [(j,recorded['estimate_j']),(gpu,recorded['gpu_j']),(check,recorded['coverage_fraction'])]):
                raise ValueError(f'Independent integration disagrees for {path}/{phase}')
            if gpu>j+1e-8: raise ValueError(f'GPU sum exceeds chip estimate for {path}/{phase}')
            half_interval=result['config']['soc_interval_seconds']/2
            shifts=[(np.diff(np.clip(ts,t0+delta,t1+delta))*valid) @ power['chip_power']
                    for delta in (-half_interval,half_interval)]
            rounds=p.get('repeats_in_window',1)
            output={'cohort':cohort,'model':run['model'],'n':run['n'],'seed':run['seed'],'phase':phase,
                    'order_in_cohort':order[path.name], 'duration_s':duration,'passes':rounds,
                    'coverage':check,'median_sample_interval_s':float(np.median(dt[cover>0])),
                    'max_sample_interval_s':float(np.max(dt[cover>0])),'chip_j':float(j),'gpu_j':float(gpu),
                    'edge_chip_fraction':float(edge_j/j),'max_half_interval_shift_fraction':max(abs(j-a) for a in shifts)/j,
                    'gpu_fraction':float(gpu/j),'pre_train_chip_w':result['pre_train_idle_soc'].get('average_w'),
                    'first_gpu_temp_c':float(temps[window][0]),'max_gpu_temp_c':float(np.nanmax(temps[window])),
                    'charger_states_in_phase':','.join(sorted({str(x['IsCharging']) for x in tr if t0<=x['t']<=t1})),
                    'max_arrival_lag_s':max(x['arrival_t']-x['t'] for x in soc if t0<=x['t']<=t1)}
            rows.append(output)
    write_csv(out/'telemetry_diagnostics.csv',rows)
    drift=[]
    for phase in ('train','evaluate'):
        data=[r for r in rows if r['phase']==phase]
        cells={(r['model'],r['n']) for r in data}
        ref={c:mean(math.log(r['duration_s']/r['passes']) for r in data if (r['model'],r['n'])==c) for c in cells}
        residual=np.array([math.log(r['duration_s']/r['passes'])-ref[r['model'],r['n']] for r in data])
        for variable in ('first_gpu_temp_c','order_in_cohort'):
            x=np.array([r[variable] for r in data],dtype=float)
            drift.append({'phase':phase,'variable':variable,'runs':len(x),'pearson_r_after_within_cell_time_centering':
                          float(np.corrcoef(x,residual)[0,1])})
    write_csv(out/'run_order_thermal_diagnostics.csv',drift)
    return rows


def configured_parameter_count(raw, out):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    rows=[]
    for model in ('bert','distilbert','albert'):
        cfg=AutoConfig.from_pretrained(Path('.cache/assets')/model,num_labels=2,local_files_only=True)
        with torch.device('meta'):
            network=AutoModelForSequenceClassification.from_config(cfg,attn_implementation='eager')
            count=sum(t.numel() for t in network.parameters())
        logged={load_json(p)['parameters'] for p in raw.glob(f'{model}-*/result.json')}
        if logged!={count}: raise ValueError(f'Parameter counts disagree for {model}: {count}, {logged}')
        rows.append({'model':model,'meta_model_parameter_count':count,'matched_logged_runs':len(list(raw.glob(f'{model}-*/result.json')))})
    write_csv(out/'parameter_count_check.csv',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=Path('results/raw/core_ac'))
    parser.add_argument('--out',type=Path,default=Path('results/processed/v2/confirmatory'))
    args=parser.parse_args()
    import csv
    with (args.out/'runs.csv').open() as handle: runs=[{**r,'n':int(r['n']),'seed':int(r['seed'])} for r in csv.DictReader(handle)]
    configured_parameter_count(args.raw,args.out)
    input_collision_audit(args.raw,args.out)
    diagnostics=clock_stats(args.raw,runs,args.out)
    print(f'Checked three parameter counts, tokenizer-equivalent train/test pairs, and {len(diagnostics)} independent phase reductions')


if __name__=='__main__':
    main()
