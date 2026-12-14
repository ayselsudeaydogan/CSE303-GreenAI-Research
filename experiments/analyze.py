"""Validate a completed or in-progress experiment and summarize accepted raw runs."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.energy import integrate_soc
from src.splits import fingerprint


MODELS = {'bert': 'BERT', 'distilbert': 'DistilBERT', 'albert': 'ALBERT',
          'roberta': 'RoBERTa', 'mobilebert': 'MobileBERT'}
PHASE_KEYS = ('seconds', 'soc_j', 'gpu_j', 'soc_j_per_example', 'gpu_j_per_example',
              'rss_gib', 'mps_tensor_gib', 'mps_driver_gib')
QUALITY = ('accuracy', 'precision', 'recall', 'f1', 'unique_text_f1')


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(labels, classifications):
    tn = int(np.sum((labels == 0) & (classifications == 0)))
    tp = int(np.sum((labels == 1) & (classifications == 1)))
    fn = int(np.sum((labels == 1) & (classifications == 0)))
    fp = int(np.sum((labels == 0) & (classifications == 1)))
    return {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'accuracy': (tp + tn) / len(labels), 'precision': tp / (tp + fp) if (tp + fp) else 0,
            'recall': tp / (tp + fn) if (tp + fn) else 0,
            'f1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0}


def load_json(path):
    return json.loads(path.read_text())


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_run(path, cfg, config_hash, asset_manifest):
    d = load_json(path / 'result.json')
    provenance = load_json(path / 'provenance.json')
    check(provenance['config_sha256'] == config_hash and d['config'] == cfg, 'config changed')
    check(provenance['checkpoint'] == asset_manifest[d['model']] and provenance['dataset'] == asset_manifest['imdb'],
          'mismatched asset provenance')
    code = provenance['code_sha256']
    check(d['training_completed'] and d['parameters'] == d['trainable_parameters'], 'training not verified')
    check(len(d['verified_weight_update_max_abs_delta']) == 2
          and all(math.isfinite(delta) and delta > 0 for delta in d['verified_weight_update_max_abs_delta'].values()),
          'missing weight updates')
    with np.load(path / 'split_indices.npz') as split, np.load(path / 'token_lengths.npz') as tokens:
        train, test = split['train'], split['evaluate']
        test_hashes = split['evaluate_text_sha256']
        train_labels = split['train_labels']
        test_labels = split['evaluation_labels']
        train_hashes = split['train_text_sha256']
        check(len(np.unique(train_hashes)) == len(train) and not np.intersect1d(train_hashes, test_hashes).size,
              'duplicated train content or train/eval content overlap')
        check(len(train) == d['size'] and len(np.unique(train)) == len(train), 'train ID count or uniqueness invalid')
        check(len(test) == cfg['eval_count'] and len(np.unique(test)) == len(test), 'eval ID count or uniqueness invalid')
        check(np.bincount(train_labels, minlength=2).tolist() == [len(train) // 2] * 2, 'unbalanced train labels')
        check(np.bincount(test_labels, minlength=2).tolist() == [len(test) // 2] * 2, 'unbalanced eval labels')
        check(fingerprint(train) == d['split']['train_index_sha256']
              and fingerprint(test) == d['split']['evaluation_index_sha256'], 'review ID fingerprint mismatch')
        _, distinct = np.unique(test_hashes, return_index=True)
        check(len(distinct) == d['split']['evaluation_distinct_texts'], 'test text hash count mismatch')
        for stem in ('train', 'evaluate'):
            original = tokens[f'{stem}_original']
            capped = tokens[f'{stem}_used']
            check(np.array_equal(np.minimum(original, cfg['max_length']), capped), 'token lengths disagree')
        train_tokens = tokens['train_used']
        eval_tokens = tokens['evaluate_used']
        truncation_train = float(np.mean(tokens['train_original'] > cfg['max_length']))
        truncation_eval = float(np.mean(tokens['evaluate_original'] > cfg['max_length']))
    with np.load(path / 'predictions.npz') as predictions:
        check(np.array_equal(predictions['indices'], test) and np.array_equal(predictions['labels'], test_labels),
              'logged predictions and evaluation order differ')
        scores = predictions['logits']
        check(scores.shape == (len(test), 2) and np.isfinite(scores).all(), 'malformed evaluation logits')
        pred = scores.argmax(axis=1)
    calculated = metrics(test_labels, pred)
    check(all(close(v, d['metrics'][k]) for k, v in calculated.items()), 'saved metrics disagree with logits')
    run = {'model': d['model'], 'n': d['size'], 'seed': d['seed'], 'parameters': d['parameters'],
           'test_n': len(test), 'distinct_test_n': len(distinct), 'collapsed': int(len(np.unique(pred)) == 1),
           **calculated, 'unique_text_f1': metrics(test_labels[distinct], pred[distinct])['f1'],
           'train_fraction_truncated': truncation_train, 'test_fraction_truncated': truncation_eval,
           'train_index_sha256': fingerprint(train), 'test_index_sha256': fingerprint(test),
           'path': str(path)}
    loss = np.load(path / 'train_losses.npy')
    check(loss.shape == (math.ceil(d['size'] / cfg['train_batch']) * cfg['epochs'],)
          and np.isfinite(loss).all(), 'training losses malformed')
    timestamps = load_lines(path / 'soc_power.jsonl')
    samples = load_lines(path / 'telemetry.jsonl')
    power_states = {(s.get('ExternalConnected'), s.get('IsCharging')) for s in samples}
    supply = cfg.get('power_supply', 'battery' if cfg.get('battery_floor_percent') is not None else None)
    if supply == 'external':
        check({connected for connected, _ in power_states} == {True}, 'external power not maintained')
    if supply == 'battery':
        check(power_states == {(False, False)}, 'battery-only discharge not maintained')
    boundaries = {event['phase']: event for event in load_lines(path / 'phase_events.jsonl')
                  if event['event'] == 'bounds'}
    expected = ['train', 'evaluate']
    if d['size'] == max(cfg['sizes']):
        expected.extend(f'inference_{count}' for count in cfg['inference_sizes'])
    check(list(d['phases']) == expected and set(boundaries) == set(expected), 'missing or extra phase')
    phases = []
    for name, data in d['phases'].items():
        start, end = data['start'], data['end']
        check(end > start and close(data['seconds'], end - start), 'phase duration mismatch')
        check(close(start, boundaries[name]['start']) and close(end, boundaries[name]['end']), 'phase bounds mismatch')
        rows = [s for s in samples if start <= s['t'] <= end]
        count = d['size'] if name == 'train' else (len(test) if name == 'evaluate' else int(name.split('_')[1]))
        rounds = cfg['epochs'] if name == 'train' else data['repeats_in_window']
        check(data['examples'] == count * rounds and data['padded_tokens'] == count * rounds * cfg['max_length'],
              'examples or padded token count inconsistent')
        actual = int((train_tokens if name == 'train' else eval_tokens[:count]).sum()) * rounds
        check(data['nonpadding_tokens'] == actual, 'actual token count inconsistent')
        if name != 'train':
            check(data['seconds'] >= cfg['min_inference_seconds'], 'inference window too short')
        soc = integrate_soc(timestamps, start, end, cfg['soc_interval_seconds'])
        recorded = data['soc_energy']
        check(soc.keys() == recorded.keys() and all(close(v, recorded[k]) if isinstance(v, (int, float))
                                                   else v == recorded[k] for k, v in soc.items()),
              'SoC integration differs from raw readings')
        memory_bytes = {'rss': 'rss_bytes', 'mps_tensor': 'mps_tensor_bytes', 'mps_driver': 'mps_driver_bytes'}
        for label in memory_bytes.values():
            check(data[f'peak_sampled_{label}'] == max((s[label] for s in rows), default=None),
                  'calculated memory peak differs from saved result')
        phase_power = {(s.get('ExternalConnected'), s.get('IsCharging')) for s in rows}
        temp = [s['reading']['temp'].get('gpu_temp_avg') for s in timestamps if start <= s['t'] <= end]
        temp = [v for v in temp if v is not None]
        battery_pct = [s['CurrentCapacity'] for s in rows if 'CurrentCapacity' in s]
        energy = soc['estimate_j']
        gpu = soc['gpu_j']
        phase = {'model': d['model'], 'n': d['size'], 'seed': d['seed'], 'phase': name,
                 'examples_per_pass': count, 'passes': rounds, 'window_s': data['seconds'],
                 'seconds': data['seconds'] / rounds, 'window_soc_j': energy, 'window_gpu_j': gpu,
                 'soc_j': energy / rounds if energy is not None else None,
                 'gpu_j': gpu / rounds if gpu is not None else None,
                 'soc_j_per_example': energy / (count * rounds) if energy is not None else None,
                 'gpu_j_per_example': gpu / (count * rounds) if gpu is not None else None,
                 'average_soc_w': soc.get('average_w'), 'energy_coverage': soc['coverage_fraction'],
                 'energy_intervals': soc['intervals'], 'energy_edge_s': soc['edge_overlap_s'],
                 'energy_issue': soc.get('reason'), 'rss_baseline_gib': data['baseline_rss_bytes'] / 2**30,
                 'gpu_temperature_max_c': max(temp, default=None), 'battery_percent_min': min(battery_pct, default=None),
                 'battery_only_observed': int(phase_power == {(False, False)}),
                 'external_power_observed': int({v[0] for v in phase_power} == {True}),
                 'charging_states': '|'.join(sorted(str(v[1]) for v in phase_power)),
                 'max_system_swap_gib': (data['peak_swap_used_bytes'] / 2**30
                                         if data['peak_swap_used_bytes'] is not None else None),
                 'nonpadding_tokens_per_pass': actual // rounds, 'padded_tokens_per_pass': count * cfg['max_length']}
        for name_out, key in memory_bytes.items():
            value = data[f'peak_sampled_{key}']
            phase[f'{name_out}_gib'] = value / 2**30 if value is not None else None
        phases.append(phase)
    return run, phases, train, test, code


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open('w', newline='') as handle:
        if columns:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def summarize(values):
    present = [x for x in values if x is not None]
    return {'count': len(present), 'mean': mean(present) if present else None,
            'sd': stdev(present) if len(present) > 1 else None,
            'min': min(present, default=None), 'max': max(present, default=None)}


def group_summary(runs, phases):
    groups = {}
    for run in runs:
        groups.setdefault((run['model'], run['n'], 'quality'), []).append(run)
    for row in phases:
        groups.setdefault((row['model'], row['n'], row['phase']), []).append(row)
    return [{'model': m, 'n': n, 'phase': phase, 'metric': metric,
             **summarize([row[metric] for row in rows])}
            for (m, n, phase), rows in sorted(groups.items())
            for metric in (QUALITY if phase == 'quality' else PHASE_KEYS)]


def paired(runs, phases, cfg):
    n = max(cfg['sizes'])
    values = {(r['model'], r['seed'], 'quality'): r for r in runs if r['n'] == n}
    values.update({(p['model'], p['seed'], p['phase']): p for p in phases if p['n'] == n})
    differences = []
    aggregates = []
    for variant in (m for m in cfg['models'] if m != 'bert'):
        for phase, metrics_to_compare in (('quality', ('f1', 'accuracy')),
                                         ('train', ('seconds', 'soc_j', 'gpu_j', 'rss_gib')),
                                         ('evaluate', ('seconds', 'soc_j', 'gpu_j', 'rss_gib'))):
            for metric in metrics_to_compare:
                cell = []
                for seed in cfg['seeds']:
                    ref = values.get(('bert', seed, phase), {}).get(metric)
                    new = values.get((variant, seed, phase), {}).get(metric)
                    if ref is not None and new is not None:
                        diff = new - ref
                        cell.append(diff)
                        differences.append({'variant': variant, 'baseline': 'bert', 'train_n': n, 'seed': seed,
                                            'phase': phase, 'metric': metric, 'baseline_value': ref,
                                            'variant_value': new, 'difference': diff,
                                            'relative_difference': diff / ref if ref else None})
                aggregates.append({'variant': variant, 'baseline': 'bert', 'train_n': n, 'phase': phase,
                                   'metric': metric, **summarize(cell)})
    return differences, aggregates


def scaling(phases, cfg):
    pairs = list(zip(cfg['sizes'], cfg['sizes'][1:]))
    table = {(d['model'], d['seed'], d['n']): d for d in phases if d['phase'] == 'train'}
    slopes = []
    for model, seed, (small, large), metric in itertools.product(
        cfg['models'], cfg['seeds'], pairs, ('seconds', 'soc_j', 'gpu_j', 'rss_gib')
    ):
        a = table.get((model, seed, small), {}).get(metric)
        b = table.get((model, seed, large), {}).get(metric)
        if a and b:
            slopes.append({'model': model, 'seed': seed, 'smaller_n': small, 'larger_n': large,
                           'metric': metric, 'log_ratio_slope': math.log(b / a) / math.log(large / small)})
    return slopes


def pareto(runs, phases, cfg):
    quality = {(r['model'], r['n'], r['seed']): r['f1'] for r in runs}
    axes = ('seconds', 'soc_j', 'rss_gib')
    results = []
    for size, phase in itertools.product(cfg['sizes'], ('train', 'evaluate')):
        for seeds in ([seed] for seed in cfg['seeds']):
            pool = [p for p in phases if p['n'] == size and p['phase'] == phase and p['seed'] in seeds]
            vectors = {p['model']: (p['seconds'], p['soc_j'], p['rss_gib'], -quality[(p['model'], size, p['seed'])])
                       for p in pool if all(p[axis] is not None for axis in axes)}
            results.extend(frontier(vectors, size, phase, seeds[0], len(cfg['models'])))
        vectors = {}
        for model in cfg['models']:
            pool = [p for p in phases if p['n'] == size and p['phase'] == phase and p['model'] == model]
            if len(pool) == len(cfg['seeds']) and all(all(p[axis] is not None for axis in axes) for p in pool):
                vectors[model] = (*[mean(p[axis] for p in pool) for axis in axes],
                                  -mean(quality[(model, size, p['seed'])] for p in pool))
        results.extend(frontier(vectors, size, phase, 'mean', len(cfg['models'])))
    return results


def frontier(vectors, n, phase, seed, expected):
    rows = []
    for model, current in vectors.items():
        dominators = [other for other, vector in vectors.items()
                      if all(a <= b for a, b in zip(vector, current))
                      and any(a < b for a, b in zip(vector, current))]
        rows.append({'model': model, 'n': n, 'phase': phase, 'seed': seed, 'compared_models': len(vectors),
                     'seconds': current[0], 'soc_j': current[1], 'rss_gib': current[2], 'f1': -current[3],
                     'pareto': int(not dominators) if len(vectors) == expected else None,
                     'dominated_by': '|'.join(dominators)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('results/raw/core_ac'))
    parser.add_argument('--out', type=Path, default=Path('results/processed'))
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    cfg_path = args.raw / 'config.json'
    cfg = load_json(cfg_path)
    digest = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    sources = load_json(Path('configs/assets.json'))
    keys = list(itertools.product(cfg['models'], cfg['sizes'], cfg['seeds']))
    runs, phases, attempts, missing = [], [], [], []
    memberships, fixed_test, code = {}, None, None
    for m, n, seed in keys:
        candidates = sorted(args.raw.glob(f'{m}-n{n}-seed{seed}-attempt*'))
        good = []
        for path in candidates:
            result = path / 'result.json'
            status = load_json(result).get('status') if result.exists() else None
            if (path / 'failure.txt').exists():
                status = 'failed'
            if (path / 'power_invalid.json').exists():
                status = 'invalid_power'
            attempts.append({'path': str(path), 'model': m, 'n': n, 'seed': seed,
                             'status': status or 'incomplete'})
            if status == 'complete':
                good.append(path)
        check(len(good) <= 1, f'multiple complete attempts for {m}/{n}/{seed}')
        if not good:
            missing.append([m, n, seed])
            continue
        try:
            run, phase, train, test, worker_code = validate_run(good[0], cfg, digest, sources)
            check((m, n, seed) == (run['model'], run['n'], run['seed']), 'run identity differs from directory')
            if fixed_test is None:
                fixed_test, code = test, worker_code
            check(np.array_equal(fixed_test, test), 'test membership or order changed across runs')
            check(code == worker_code, 'worker code changed within matrix')
            check(np.array_equal(memberships.setdefault(n, train), train), 'train membership differs across runs at n')
        except (ValueError, KeyError, OSError) as error:
            raise SystemExit(f'{good[0]}: {error}') from error
        runs.append(run)
        phases.extend(phase)
    for low, high in zip(sorted(memberships), sorted(memberships)[1:]):
        check(np.array_equal(memberships[low], memberships[high][:low]), 'training IDs not nested')
    if missing and not args.allow_partial:
        raise SystemExit(f'{len(missing)} of {len(keys)} runs missing or incomplete')
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'runs.csv', runs)
    write_csv(args.out / 'phases.csv', phases)
    write_csv(args.out / 'summary.csv', group_summary(runs, phases))
    write_csv(args.out / 'attempts.csv', attempts)
    raw_pairs, pairs_summary = paired(runs, phases, cfg)
    write_csv(args.out / 'paired_differences.csv', raw_pairs)
    write_csv(args.out / 'paired_summary.csv', pairs_summary)
    write_csv(args.out / 'training_log_ratio_slopes.csv', scaling(phases, cfg))
    write_csv(args.out / 'pareto.csv', pareto(runs, phases, cfg))
    record = {'expected_runs': len(keys), 'validated_runs': len(runs), 'missing': missing,
              'attempts': len(attempts), 'failed_attempts': sum(x['status'] == 'failed' for x in attempts),
              'collapsed_runs': sum(r['collapsed'] for r in runs), 'phase_count': len(phases),
              'missing_soc_energy_phases': sum(p['soc_j'] is None for p in phases),
              'invalid_power_attempts': sum(x['status'] == 'invalid_power' for x in attempts),
              'battery_only_phases': sum(p['battery_only_observed'] for p in phases),
              'external_power_phases': sum(p['external_power_observed'] for p in phases),
              'mixed_or_unknown_supply_phases': sum(not (p['battery_only_observed'] or p['external_power_observed'])
                                                    for p in phases),
              'distinct_test_text_count': runs[0]['distinct_test_n'] if runs else None,
              'worker_code_sha256': code, 'config_sha256': digest}
    (args.out / 'validation.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
