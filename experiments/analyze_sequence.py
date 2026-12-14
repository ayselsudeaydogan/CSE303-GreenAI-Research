"""Verify and compare the distinct, paired sequence-length experiment."""
import argparse
import hashlib
import itertools
import math
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.analyze import check, load_json, load_lines, summarize, validate_run, write_csv
from experiments.enhanced_statistics import summaries


LENGTHS = (96, 128, 256)
MODELS = ('bert','distilbert','albert')
SEEDS = (11,37,71)


def dense_macs(length, depth, hidden=768, ff=3072, embedding_width=None):
    block = (4 * length * hidden**2 + 2 * length**2 * hidden + 2 * length * hidden * ff)
    projection = length * embedding_width * hidden if embedding_width is not None else 0
    return depth * block + projection


def load_cell(path, expected, manifest):
    raw=path.parent
    config=raw/'config.json'
    cfg=load_json(config)
    check(cfg==load_json(Path(expected['config'])),f'Archived config differs from lock: {raw}')
    digest=hashlib.sha256(config.read_bytes()).hexdigest()
    return validate_run(path,cfg,digest,manifest)


def accepted_path(raw, model, seed, length):
    group=raw/f'sequence_{length}_ac'
    paths=[p.parent for p in sorted(group.glob(f'{model}-n512-seed{seed}-attempt*/result.json'))
           if not (p.parent/'power_invalid.json').exists() and load_json(p)['status']=='complete']
    check(len(paths)<=1,f'Multiple accepted outputs for {model}/{seed}/{length}')
    return paths[0] if paths else None


def analyze(raw, out, allow_partial):
    spec=load_json(Path('configs/sequence_design.json'))
    check(load_json(raw/'sequence_design.json')==spec,'Sequence schedule changed')
    check({(e['model'],e['seed'],e['length']) for e in spec['cells']}==set(itertools.product(MODELS,SEEDS,LENGTHS))
          and len(spec['cells'])==27,'Invalid sequence design')
    manifest=load_json(Path('configs/assets.json'))
    core_cfg=load_json(raw/'core_ac'/'config.json')
    for length in LENGTHS:
        cfg=load_json(Path(f'configs/sequence_{length}_ac.json'))
        changes={k for k in cfg if cfg[k]!=core_cfg[k]}
        check(changes==({'name','sizes','seeds','inference_sizes'} | ({'max_length'} if length!=96 else set())),
              'Exploratory knobs changed beyond the manifest')
        check(cfg['sizes']==[512] and cfg['seeds']==list(SEEDS) and cfg['max_length']==length
              and cfg['inference_sizes']==[], 'Wrong sequence cell settings')
    runs=[]
    phases=[]
    cached={}
    original_lengths={}
    code=None
    missing=[]
    for expected in spec['cells']:
        m,s,cap=expected['model'],expected['seed'],expected['length']
        path=accepted_path(raw,m,s,cap)
        if path is None:
            missing.append((m,s,cap))
            continue
        run, windows, ids, ev_ids, code_cell=load_cell(path,expected,manifest)
        check((run['model'],run['seed'],run['n'])==(m,s,512),'Run identity mismatch')
        if code is None:
            code=code_cell
        check(code==code_cell,'Worker code changed during sequence-length study')
        old_paths=sorted((raw/'core_ac').glob(f'{m}-n512-seed{s}-attempt*/split_indices.npz'))
        check(len(old_paths)==1,'Expected unique historical anchor')
        with np.load(old_paths[0]) as old:
            check(np.array_equal(ids,old['train']) and np.array_equal(ev_ids,old['evaluate']),'Anchor ID mismatch')
        with np.load(path/'token_lengths.npz') as token:
            for stem in ('train','evaluate'):
                original=token[f'{stem}_original']
                used=token[f'{stem}_used']
                earlier=original_lengths.setdefault((m,stem),original)
                check(np.array_equal(original,earlier),'Original tokenization changed across fit or length')
                run[f'{stem}_fraction_tokens_retained']=float(used.sum()/original.sum())
                run[f'{stem}_mean_retained_per_review']=float(used.mean())
        math_work=dense_macs(cap,6 if m=='distilbert' else 12,embedding_width=128 if m=='albert' else None)
        chronology=load_lines(path.parent/'scheduler.jsonl')
        started=next(e['time'] for e in chronology
                     if e['event']=='start' and Path(e['output']).name==path.name)
        run.update(length=cap,dense_macs_per_review=math_work,start_time=started)
        windows={p['phase']:{**p,'length':cap} for p in windows}
        check(all(p['soc_j'] is not None for p in windows.values()),'Important sequencing phase missed usable energy')
        windows['evaluate']['reviews_per_second']=run['test_n']/windows['evaluate']['seconds']
        windows['evaluate']['batch_averaged_latency_ms']=1e3/windows['evaluate']['reviews_per_second']
        windows['evaluate']['joules_per_correct']=windows['evaluate']['soc_j']/(run['tp']+run['tn'])
        runs.append(run)
        phases.extend(windows.values())
        cached[m,s,cap]=run,windows
    if missing and not allow_partial:
        raise SystemExit(f'{len(missing)} cells still missing: {missing}')
    if not runs:
        raise SystemExit('No valid sequence-length runs present')
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'runs.csv',runs)
    # Use one stable schema for both phases.
    fields=list(dict.fromkeys(k for r in phases for k in r))
    write_csv(out/'phases.csv',phases,fields)
    drift=[]
    for (m,s,cap),(new,windows) in cached.items():
        if cap!=96: continue
        p=next((raw/'core_ac').glob(f'{m}-n512-seed{s}-attempt*/result.json'))
        old=load_json(p)
        drift.append({'model':m,'seed':s,'f1_96_fresh_minus_historical':new['f1']-old['metrics']['f1'],
                      **{f'{phase}_{source}_fresh_over_historical':windows[phase][source]/(old['phases'][phase][key]/old['phases'][phase].get('repeats_in_window',1))
                         for phase in ('train','evaluate') for source,key in [('seconds','seconds')]},
                      **{f'{phase}_soc_j_fresh_over_historical':windows[phase]['soc_j']/(old['phases'][phase]['soc_energy']['estimate_j']/old['phases'][phase].get('repeats_in_window',1))
                         for phase in ('train','evaluate')}})
    if drift: write_csv(out/'historical_96_anchor.csv',drift)
    options={'quality':('f1','accuracy','precision','recall','train_fraction_truncated','test_fraction_truncated',
                        'train_fraction_tokens_retained','evaluate_fraction_tokens_retained'),
             'train':('seconds','soc_j','gpu_j','rss_gib','mps_tensor_gib','mps_driver_gib','soc_j_per_example'),
             'evaluate':('seconds','soc_j','gpu_j','rss_gib','mps_tensor_gib','mps_driver_gib','soc_j_per_example',
                         'reviews_per_second','joules_per_correct')}
    summary=[]
    paired_rows=[]
    effects=[]
    elasticity=[]
    for m, phase, cap in itertools.product(MODELS,options,LENGTHS):
        def pick(seed,length):
            run,wins=cached[m,seed,length]
            return run if phase=='quality' else wins[phase]
        present=[s for s in SEEDS if (m,s,cap) in cached]
        if not present: continue
        for metric in options[phase]:
            summary.append({'model':m,'phase':phase,'length':cap,'metric':metric,
                            **summarize([pick(s,cap)[metric] for s in present])})
            if cap==96: continue
            paired=[s for s in present if (m,s,96) in cached]
            for s in paired:
                a=pick(s,96)[metric]; b=pick(s,cap)[metric]
                anchor_start=datetime.fromisoformat(cached[m,s,96][0]['start_time'])
                variant_start=datetime.fromisoformat(cached[m,s,cap][0]['start_time'])
                gap=abs((variant_start-anchor_start).total_seconds())/60
                paired_rows.append({'model':m,'phase':phase,'length':cap,'metric':metric,'seed':s,
                                    'anchor':a,'variant':b,'delta':b-a,'ratio':b/a if a else None,
                                    'start_gap_minutes':gap,'cross_session':int(gap>30)})
                if phase!='quality' and metric in ('seconds','soc_j','mps_tensor_gib') and a>0 and b>0:
                    elasticity.append({'model':m,'phase':phase,'length':cap,'metric':metric,'seed':s,
                                       'elasticity_from_96':math.log(b/a)/math.log(cap/96),
                                       'theoretical_dense_macs_ratio':cached[m,s,cap][0]['dense_macs_per_review']/cached[m,s,96][0]['dense_macs_per_review']})
            if len(paired)==3:
                effects.append({'model':m,'length':cap,**summaries(phase,metric,[(pick(s,96)[metric],pick(s,cap)[metric])
                               for s in paired],inference=False)})
    session=[]
    for m,phase,cap in itertools.product(MODELS,options,LENGTHS[1:]):
        for metric in options[phase]:
            all_pairs=[r for r in paired_rows if (r['model'],r['phase'],r['length'],r['metric'])==(m,phase,cap,metric)]
            same=[r['delta'] for r in all_pairs if not r['cross_session']]
            if all_pairs:
                session.append({'model':m,'phase':phase,'length':cap,'metric':metric,'pairs':len(all_pairs),
                                'same_session_pairs':len(same),'all_pair_mean_delta':mean(r['delta'] for r in all_pairs),
                                'within_session_mean_delta':mean(same) if same else None})
    for filename,rows in [('summary',summary),('paired_seed_effects',paired_rows),('paired_statistics',effects),
                          ('elasticity',elasticity),('session_sensitivity',session)]:
        if rows: write_csv(out/f'{filename}.csv',rows)
    validation={'expected':27,'validated':len(runs),'phase_count':len(phases),'missing':missing,
                'all_cohorts_external_and_covered':all(r['external_power_observed']==1 and r['energy_coverage']>=.97 for r in phases),
                'matched_historical_96_anchors':len(drift),'one_class_fits':sum(r['collapsed'] for r in runs)}
    import json
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=Path('results/raw'))
    parser.add_argument('--out',type=Path,default=Path('results/processed/v2/sequence'))
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    analyze(args.raw,args.out,args.allow_partial)


if __name__=='__main__':
    main()
