"""Write the results handoff from complete and validated measurement files."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from experiments.analyze import MODELS


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def render(record, digits=2, scale=1):
    if not record or not record['mean']:
        return 'unavailable'
    value = float(record['mean']) * scale
    sd = record['sd']
    return f'{value:.{digits}f} ± {float(sd) * scale:.{digits}f}' if sd else f'{value:.{digits}f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=Path('results/processed'))
    parser.add_argument('--output', type=Path, default=Path('coordination/RESULTS_HANDOFF.md'))
    args = parser.parse_args()
    validation = json.loads((args.processed / 'validation.json').read_text())
    if validation['expected_runs'] != validation['validated_runs'] or validation['missing']:
        raise SystemExit('The final handoff requires a fully validated confirmatory cohort')
    runs = rows(args.processed / 'runs.csv')
    phases = rows(args.processed / 'phases.csv')
    summary = rows(args.processed / 'summary.csv')
    pairs = rows(args.processed / 'paired_summary.csv')
    pareto = rows(args.processed / 'pareto.csv')
    sizes = sorted({int(row['n']) for row in runs})
    models = [model for model in MODELS if any(row['model'] == model for row in runs)]
    largest = str(max(sizes))
    stats = {(x['model'], x['n'], x['phase'], x['metric']): x for x in summary}
    parameters = {x['model']: int(x['parameters']) for x in runs}
    lines = [
        '# Results handoff', '',
        f"Validated **{validation['validated_runs']} of {validation['expected_runs']}** confirmatory fits "
        f"and **{validation['phase_count']}** measured phase windows on external power. "
        f"The fixed test slice contained {int(runs[0]['test_n']):,} official IMDb reviews and "
        f"{validation['distinct_test_text_count']:,} distinct exact review strings. "
        'Every scoring, split, training-update, timing, token, memory, and energy check is linked to preserved raw files.',
        '',
        '## Largest training subset', '',
        f'The tables report mean ± sample SD across five paired seeds at n = {int(largest):,}. '
        'Inference seconds and joules are per complete test pass.', '',
        '| Model | Parameters | Accuracy (%) | Precision (%) | Recall (%) | Positive F1 (%) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for model in models:
        values = [render(stats[(model, largest, 'quality', metric)], scale=100) for metric in
                  ('accuracy', 'precision', 'recall', 'f1')]
        lines.append(f'| {MODELS[model]} | {parameters[model]:,} | ' + ' | '.join(values) + ' |')
    for phase, heading in (('train', 'Training'), ('evaluate', 'Inference')):
        lines.extend(['', f'### {heading}', '',
                      '| Model | Time (s) | SoC estimate (J) | GPU energy (J) | Peak RSS (GiB) | Peak MPS driver (GiB) |',
                      '|---|---:|---:|---:|---:|---:|'])
        for model in models:
            values = [render(stats[(model, largest, phase, metric)]) for metric in
                      ('seconds', 'soc_j', 'gpu_j', 'rss_gib', 'mps_driver_gib')]
            lines.append(f'| {MODELS[model]} | ' + ' | '.join(values) + ' |')
    lines.extend(['', '## Paired differences versus BERT', '',
                  'Each row summarizes the variant minus BERT across matched seeds. '
                  'The interval shown is the range of observed paired differences. '
                  'The analysis is descriptive because the five fits share data and the exact sign-flip test has coarse resolution.', '',
                  '| Variant | Outcome | Mean difference ± SD | Range | Pairs |',
                  '|---|---|---:|---:|---:|'])
    keys = {('quality', 'f1'): 'F1 (percentage points)', ('train', 'seconds'): 'Train time (s)',
            ('train', 'soc_j'): 'Train SoC (J)', ('evaluate', 'seconds'): 'Inference time (s/pass)',
            ('evaluate', 'soc_j'): 'Inference SoC (J/pass)'}
    for row in pairs:
        label = keys.get((row['phase'], row['metric']))
        if label and row['count'] != '0':
            scale = 100 if row['phase'] == 'quality' else 1
            edges = f"{float(row['min']) * scale:.2f} to {float(row['max']) * scale:.2f}"
            lines.append(f"| {MODELS[row['variant']]} | {label} | {render(row, scale=scale)} | {edges} | {row['count']} |")
    lines.extend(['', '## Data-size scaling and Pareto trade-offs', '',
                  'Nested training sets share their membership across all models and seeds. '
                  'Inference-size scaling holds training size fixed at 2,048. Training volume changes the optimizer step count. '
                  'The test prediction pass keeps the evaluated reviews and padded length fixed across training sizes.', '',
                  '| Training reviews | Mean nondominated models for training | Mean nondominated models for inference |',
                  '|---:|---|---|'])
    for n in sizes:
        fields = []
        for phase in ('train', 'evaluate'):
            fields.append(', '.join(MODELS[d['model']] for d in pareto if d['n'] == str(n)
                                    and d['phase'] == phase and d['seed'] == 'mean' and d['pareto'] == '1')
                          or 'Unavailable')
        lines.append(f'| {n:,} | ' + ' | '.join(fields) + ' |')
    lines.extend(['', 'Pareto membership uses four objectives in each phase. It maximizes F1 and minimizes time, '
                  'composite SoC energy, and peak process RSS. `pareto.csv` includes memberships per paired seed as a sensitivity check. '
                  '`training_log_ratio_slopes.csv` records paired slopes for adjacent training sizes.', '',
                  '## Coverage and interpretation', '',
                  f"- {validation['failed_attempts']} failed and {validation['invalid_power_attempts']} power-invalid attempts "
                  f"in the external-power cohort. {validation['collapsed_runs']} one-class runs were retained. "
                  f"{validation['missing_soc_energy_phases']} phase windows were missing usable energy. "
                  f"All {validation['external_power_phases']} accepted phase windows used external power.",
                  '- The initial sandbox blocked six MPS pilot attempts before training. A separate early battery cohort stopped after the supply '
                  'changed and is preserved outside the final analysis. The external-power matrix repeated all planned fits.',
                  '- Energy is estimated for the composite on-chip domain and separately integrated for the GPU domain. '
                  'Background device activity and residual phase-edge uncertainty are included. No carbon estimate or wall-plug attribution is claimed.',
                  '- MPS allocator samples and process RSS measure different aspects of unified memory. '
                  'Sampling at about 250 ms can miss transients. Pilot evidence is kept separate from confirmatory metrics.',
                  '- Native tokenizers process the same source text and pad to 96 tokens including special tokens. Heavy truncation '
                  'and one-epoch fine-tuning are intentional compute constraints. Results apply to this host, protocol, and one official test slice.',
                  '', '## Reproduction and evidence', ''])
    temperatures = [float(p['gpu_temperature_max_c']) for p in phases if p['gpu_temperature_max_c']]
    coverage = [float(p['energy_coverage']) for p in phases]
    if temperatures:
        lines.append(f'The measured phase-level GPU temperature maxima ranged from {min(temperatures):.1f} to '
                     f'{max(temperatures):.1f} °C. Mean phase energy coverage was {mean(coverage):.2%}. '
                     'Temperature is a diagnostic rather than a measure of hardware throttling.')
        lines.append('')
    lines.extend(['- Raw attempts, logits, labels, telemetry, manifests and failures in `results/raw/`.',
                  '- Validated classification and phase tables in `results/processed/`. See `validation.json`, `runs.csv`, '
                  '`phases.csv`, `summary.csv`, `paired_summary.csv`, and `pareto.csv`.',
                  '- Publication-scale, vector PDF/SVG plots in `figures/`.',
                  '- Software, configuration, paper methods, and locked decisions in `README.md`, `experiments/`, `configs/`, '
                  '`paper/`, `PROTOCOL.md`, `RUN_LOCK.md`, and `RUN_LOCK_AC_AMENDMENT.md`.'])
    args.output.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
