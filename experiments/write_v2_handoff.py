"""Produce a finished technical handoff and appendix table from accepted results."""
import csv
import json
from pathlib import Path
from statistics import mean

from experiments.analyze import MODELS

ROOT=Path('results/processed/v2')
OUTPUT=Path('research/v2')


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    sequence=ROOT/'sequence'
    v=json.loads((sequence/'validation.json').read_text())
    if v['validated']!=27 or v['phase_count']!=54 or not v['all_cohorts_external_and_covered']:
        raise SystemExit('The final text requires all 27 verified cells and 54 windows')
    values={(r['model'],r['phase'],int(r['length']),r['metric']):r for r in records(sequence/'summary.csv')}
    hist=records(sequence/'historical_96_anchor.csv')
    paired=records(sequence/'paired_seed_effects.csv')
    session=records(sequence/'session_sensitivity.csv')
    raw=records(sequence/'runs.csv')
    stats=records(ROOT/'confirmatory'/'paired_statistics.csv')
    calib=json.loads((ROOT/'sequence_pilot'/'validation.json').read_text())

    def field(m,phase,length,name,column='mean'):
        return float(values[m,phase,length,name][column])

    rows=[]; tex=[]
    for m in ('bert','distilbert','albert'):
        for length in (96,128,256):
            f=100*field(m,'quality',length,'f1'); sd=100*field(m,'quality',length,'f1','sd')
            keep=100*field(m,'quality',length,'evaluate_fraction_tokens_retained')
            train_time=field(m,'train',length,'seconds'); train_j=field(m,'train',length,'soc_j')
            test_time=field(m,'evaluate',length,'seconds'); test_j=field(m,'evaluate',length,'soc_j')
            rows.append(f'| {MODELS[m]} | {length} | {keep:.1f} | {f:.2f} ± {sd:.2f} | {train_time:.2f} | {train_j:.1f} | {test_time:.2f} | {test_j:.1f} |')
            tex.append(f'{MODELS[m]} & {length} & {keep:.1f} & ${f:.2f}\\pm{sd:.2f}$ & {train_time:.2f} & {train_j:.1f} & {test_time:.2f} & {test_j:.1f}\\\\')
    comparative=[]
    for m in ('bert','distilbert','albert'):
        diff=100*(field(m,'quality',256,'f1')-field(m,'quality',96,'f1'))
        ratios=[field(m,phase,256,name)/field(m,phase,96,name) for phase,name in
                [('train','seconds'),('evaluate','seconds'),('train','soc_j'),('evaluate','soc_j')]]
        t=[r for r in paired if (r['model'],r['phase'],r['metric'],r['length'])==(m,'quality','f1','256')]
        comparative.append(f"- {MODELS[m]}: 256−96 mean F1 {diff:+.2f} percentage points. Paired differences span {100*min(float(r['delta']) for r in t):+.2f} to {100*max(float(r['delta']) for r in t):+.2f} points. Fit/inference time ratios {ratios[0]:.2f}×/{ratios[1]:.2f}× and SoC energy ratios {ratios[2]:.2f}×/{ratios[3]:.2f}×.")
    crosses=[r for r in session if int(r['same_session_pairs'])<int(r['pairs']) and r['metric'] in ('f1','seconds','soc_j')]
    gaps=['| Model | Phase | Length | Outcome | All-pair delta | Within-session delta | Same-session pairs |',
          '|---|---|---:|---|---:|---:|---:|']
    for r in crosses:
        scale=100 if r['metric']=='f1' else 1
        label={'f1':'F1 (points)','seconds':'seconds','soc_j':'SoC joules'}[r['metric']]
        gaps.append(f"| {MODELS[r['model']]} | {r['phase']} | {r['length']} | {label} | {float(r['all_pair_mean_delta'])*scale:+.2f} | {float(r['within_session_mean_delta'])*scale:+.2f} | {r['same_session_pairs']} |")
    core=[]
    for r in stats:
        if r['metric'] not in ('f1','soc_j'): continue
        scale=100 if r['metric']=='f1' else 1
        label='F1 points' if r['metric']=='f1' else f"{r['phase']} SoC J"
        core.append(f"| {MODELS[r['variant']]} | {label} | {float(r['paired_mean_difference'])*scale:+.2f} | {float(r['t95_low'])*scale:+.2f} to {float(r['t95_high'])*scale:+.2f} | {float(r['holm_p']):.4f} |")
    drift='; '.join(f"{MODELS[m]} fit {mean(float(h['train_seconds_fresh_over_historical']) for h in hist if h['model']==m):.2f}×, inference {mean(float(h['evaluate_seconds_fresh_over_historical']) for h in hist if h['model']==m):.2f}×" for m in MODELS if m in {r['model'] for r in hist})
    text='\n'.join(['# Verified enhancement findings','',
        'The original confirmatory cohort contains 45 fits and 135 accepted windows. The separate sequence-length follow-up contains 27 fits and 54 accepted windows. An independent pilot used three fits and six windows. All accepted follow-up windows used external power and passed energy coverage. The earlier interrupted attempt remains in the raw archive.','',
        '## Original paired contrasts at n = 2,048','',
        '| Variant versus BERT | Outcome | Mean paired difference | Conditional 95% t interval | Holm-adjusted exact p |',
        '|---|---|---:|---:|---:|',*core,'',
        'Intervals condition on the common dataset slice and assume approximately normal paired seed differences. Exact tests use sign symmetry and have coarse resolution with five pairs. All ten adjusted tests and secondary effects are in the paired statistics CSV. The bootstrap that samples unique reviews holds all fits fixed.','',
        '## Exploratory sequence-length follow-up','',
        'Fits use 512 training reviews, three paired seeds, matched split IDs, one epoch and batch 16. Both train and evaluation caps change. Percentage of tokens retained is the sum of encoded token counts after truncation divided by the original token count, including special tokens. Energy and duration for evaluation are per complete 2,048-review pass. Values below are means unless a standard deviation is shown.','',
        '| Model | Cap | Test tokens retained (%) | Positive F1 (%) | Fit (s) | Fit SoC (J) | Test (s/pass) | Test SoC (J/pass) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',*rows,'',*comparative,'',
        f'Nine fresh 96 anchors were matched to the same historical runs. Largest absolute fresh-minus-historical F1 difference was {100*max(abs(float(h["f1_96_fresh_minus_historical"])) for h in hist):.3f} points. Mean fresh/historical timing ratios by model: {drift}. Fresh fits are used for length contrasts. The cohort recorded {v["one_class_fits"]} one-class fits. The verification retained every complete accepted fit.', '',
        'The scheduler was interrupted after 14 accepted fits. At recovery it was discharging. The remaining attempts resumed on external power, with no duplicate execution of accepted cells. One ALBERT 256-versus-96 pair spans the long pause. The main table retains it and the following sensitivity removes it. The gap rule is a start-time difference over 30 minutes and was set during recovery before its replacement completed.','',*gaps,'',
        'The 256/96 leading dense MAC ratio is approximately 2.76 on these model widths. Runtime ratios reflect phase boundaries, memory, hardware and kernel behavior. These finite comparisons cannot establish an asymptotic class. Reusing the core test slice makes the length study exploratory.','',
        '### Evidence files','',
        '- `results/processed/v2/sequence/` contains seed-level scores, telemetry aggregates, pairing, held-out retention, historical-anchor and session sensitivity.',
        '- `results/processed/v2/confirmatory/` contains paired seed intervals, conditional bootstrap, tokenizer collision checks, parameter validation and independent telemetry.',
        '- `figures/v2/` contains vector plots and the technical appendix contains notation and interpretations.', ''])
    (OUTPUT/'FINAL_FINDINGS.md').write_text(text)
    (OUTPUT/'sequence_table_rows.tex').write_text('\n'.join(tex)+'\n')
    (Path('coordination')/'FINAL_HANDOFF.md').write_text(text+'\nWork manuscript source stays under `paper/reviewed/`. The professor-facing package is built separately after the reviewed paper is accepted.\n')
    print(f'Final handoff completed for {v["validated"]} exploratory fits')


if __name__=='__main__':
    main()
