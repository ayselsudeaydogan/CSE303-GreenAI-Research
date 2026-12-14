"""Paired conditional analyses of the original, immutable IMDb fits."""
import argparse
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from experiments.analyze import write_csv

T95 = {2: 4.3026527297, 4: 2.7764451052}


def exact_sign_flip(differences):
    """Two-sided conditional sign-symmetry test, including ties and the observed signs."""
    x = np.asarray(differences, dtype=float)
    observed = abs(x.sum())
    null = [abs(np.dot(signs, x)) for signs in itertools.product((-1, 1), repeat=len(x))]
    tolerance = 1e-12 * np.abs(x).sum()
    return float(np.mean(np.asarray(null) >= observed - tolerance))


def holm(p_values):
    """Adjusted p values in original order, controlling family-wise error under dependence."""
    maximum = 0.
    adjusted = [None] * len(p_values)
    for index, member in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        maximum = max(maximum, min(1., (len(p_values) - index) * p_values[member]))
        adjusted[member] = maximum
    return adjusted


def paired_interval(differences):
    critical = T95[len(differences)-1]
    center = mean(differences)
    half = critical * stdev(differences) / math.sqrt(len(differences))
    return center - half, center + half


def seed_bootstrap(differences):
    """Enumerate all ordered paired-seed resamples; endpoints are descriptive."""
    x = np.asarray(differences, dtype=float)
    means = np.fromiter((x[list(indices)].mean() for indices in itertools.product(range(len(x)), repeat=len(x))),
                        dtype=float)
    return np.quantile(means, [.025, .975]).tolist()


def summaries(phase, metric, values, inference=True):
    baselines = np.array([x[0] for x in values], dtype=float)
    new = np.array([x[1] for x in values], dtype=float)
    diffs = (new - baselines).tolist()
    count = len(diffs)
    ci = paired_interval(diffs)
    boot = seed_bootstrap(diffs)
    leaveout = [(sum(diffs)-x)/(count-1) for x in diffs]
    row = {'phase':phase,'metric':metric,'pairs':count,'baseline_mean':float(baselines.mean()),'variant_mean':float(new.mean()),
           'paired_mean_difference':mean(diffs),'paired_sd':stdev(diffs),'t95_low':ci[0],'t95_high':ci[1],
           'seed_bootstrap_low':boot[0],'seed_bootstrap_high':boot[1],'leave_one_out_low':min(leaveout),
           'leave_one_out_high':max(leaveout),'min_difference':min(diffs),'max_difference':max(diffs),
           'pairs_increased':sum(x>0 for x in diffs),'pairs_decreased':sum(x<0 for x in diffs),
           'ratio_of_means':float(new.mean()/baselines.mean()) if baselines.mean() else None}
    if np.all(baselines > 0) and np.all(new > 0):
        log_ratio=np.log(new/baselines).tolist()
        ratio_range=seed_bootstrap(log_ratio)
        row.update(paired_geometric_ratio=math.exp(mean(log_ratio)),
                   ratio_seed_bootstrap_low=math.exp(ratio_range[0]),ratio_seed_bootstrap_high=math.exp(ratio_range[1]))
    else:
        row.update(paired_geometric_ratio=None,ratio_seed_bootstrap_low=None,ratio_seed_bootstrap_high=None)
    row['exact_sign_flip_p']=exact_sign_flip(diffs) if inference else None
    return row


def conditional_review_bootstrap(runs, variants, n, reps=4000):
    """Resample deduplicated held-out reviews within label, jointly for all fits."""
    indexed={(r['model'],r['seed']):r['path'] for r in runs if r['n']==n}
    keys=sorted(indexed)
    with np.load(Path(indexed[keys[0]])/'split_indices.npz') as split:
        unique=np.unique(split['evaluate_text_sha256'],return_index=True)[1]
    outcomes=[]
    for key in keys:
        with np.load(Path(indexed[key])/'predictions.npz') as pred:
            labels=pred['labels'][unique]
            outcomes.append(pred['logits'][unique].argmax(axis=1))
    outcomes=np.stack(outcomes,axis=1)
    rng=np.random.default_rng(303124)
    scores_by_label=[]
    for label in (1,0):
        full=outcomes[labels==label]
        # Compress identical prediction patterns before the multinomial. Columns index fits.
        patterns, counts=np.unique(full,axis=0,return_counts=True)
        scores_by_label.append(rng.multinomial(len(full),counts/len(full),size=reps) @ patterns)
    tp, fp=scores_by_label
    fn=np.sum(labels==1)-tp
    f1=2*tp/np.maximum(2*tp+fp+fn,1)
    accuracy=(len(labels)-fp-fn)/len(labels)
    rows=[]
    seeds=sorted({k[1] for k in keys})
    for variant in variants:
        for metric,array in [('f1',f1),('accuracy',accuracy)]:
            differences=np.stack([array[:,keys.index((variant,s))]-array[:,keys.index(('bert',s))]
                                  for s in seeds],axis=1).mean(1)
            low,high=np.quantile(differences,[.025,.975])
            rows.append({'variant':variant,'metric':metric,'seeds_fixed':len(seeds),'distinct_reviews':len(unique),
                         'replicates':reps,'low':low,'high':high})
    return rows


def analyze(runs, phases, out):
    n = max(row['n'] for row in runs)
    fitted={(r['model'],r['seed']):r for r in runs if r['n']==n}
    phase={(r['model'],r['seed'],r['phase']):r for r in phases if r['n']==n}
    variants=sorted({k[0] for k in fitted}-{'bert'})
    seeds=sorted({k[1] for k in fitted})
    comparisons = [('quality','f1'),('train','seconds'),('train','soc_j'),('evaluate','seconds'),('evaluate','soc_j')]
    secondary = [('quality','accuracy'),('quality','unique_text_f1'),('train','gpu_j'),('evaluate','gpu_j'),
                 ('train','rss_gib'),('evaluate','rss_gib'),('train','mps_tensor_gib'),('evaluate','mps_tensor_gib'),
                 ('evaluate','joules_per_correct'),('evaluate','joules_per_correct_with_fit_10_passes')]
    stats, by_seed, primary = [], [], []
    for variant, (step, metric) in itertools.product(variants, comparisons + secondary):
        pairs=[]
        for s in seeds:
            def value(m):
                if step=='quality': return fitted[m,s][metric]
                p=phase[m,s,step]
                if metric.startswith('joules_per_correct'):
                    r=fitted[m,s]; correct=r['tn']+r['tp']
                    total=p['soc_j']
                    if metric.endswith('10_passes'): total += phase[m,s,'train']['soc_j']/10
                    return total/correct
                return p[metric]
            ref,alt=value('bert'),value(variant)
            pairs.append((ref,alt))
            by_seed.append({'variant':variant,'phase':step,'metric':metric,'seed':s,
                            'baseline':ref,'variant_value':alt,'difference':alt-ref})
        main=(step,metric) in comparisons
        row={'variant':variant,**summaries(step,metric,pairs,main),'holm_p':None}
        if main: primary.append(row)
        stats.append(row)
    for row,adj in zip(primary,holm([r['exact_sign_flip_p'] for r in primary]),strict=True): row['holm_p']=adj
    write_csv(out/'paired_statistics.csv',stats)
    write_csv(out/'paired_seed_effects.csv',by_seed)
    write_csv(out/'review_bootstrap_sensitivity.csv',conditional_review_bootstrap(runs,variants,n))
    efficiency=[]
    lifecycle=[]
    for (model,seed),r in sorted(fitted.items()):
        fit=phase[model,seed,'train']
        prediction=phase[model,seed,'evaluate']
        count=r['test_n']
        accuracy=r['accuracy']
        efficiency.append({'model':model,'seed':seed,'n':n,'reviews_per_second':count/prediction['seconds'],
                           'batch_amortized_ms_per_review':1000*prediction['seconds']/count,
                           'soc_j_per_review':prediction['soc_j']/count,
                           'soc_j_per_correct_review':prediction['soc_j']/(r['tn']+r['tp']),
                           'correct_reviews_per_soc_joule':(r['tn']+r['tp'])/prediction['soc_j']})
        for volume in (2048,20480,204800):
            gross=fit['soc_j']+volume/count*prediction['soc_j']
            lifecycle.append({'model':model,'seed':seed,'n':n,'processed_reviews':volume,
                              'projected_soc_j':gross,'projected_soc_j_per_correct':gross/(volume*accuracy),
                              'training_share_of_projected_soc':fit['soc_j']/gross})
    write_csv(out/'efficiency_by_seed.csv',efficiency)
    write_csv(out/'amortized_costs_by_seed.csv',lifecycle)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/processed/v2/confirmatory'))
    args=parser.parse_args()
    import csv
    def load(name):
        with (args.out/name).open() as handle:
            return [{k: int(v) if k in ('n','seed') else (float(v) if _number(v) else v)
                     for k,v in row.items()} for row in csv.DictReader(handle)]
    analyze(load('runs.csv'),load('phases.csv'),args.out)


def _number(value):
    try:
        float(value)
    except ValueError:
        return False
    return True


if __name__ == '__main__':
    main()
