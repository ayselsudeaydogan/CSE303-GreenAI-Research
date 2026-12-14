"""Independently check each exploratory power trace and archived order/title identity."""
import csv
from pathlib import Path

from experiments.analyze import load_json, write_csv
from research.enhancement_audit import clock_stats


def main():
    folder=Path('results/processed/v2/sequence')
    with (folder/'runs.csv').open() as stream:
        runs=list(csv.DictReader(stream))
    if len(runs)!=27:
        raise ValueError('Missing accepted exploratory fits')
    raw=Path('results/raw')
    checks=[]
    design=load_json(raw/'sequence_design.json')
    cells={(r['model'],str(r['seed']),str(r['length'])) for r in design['cells']}
    if cells!={(r['model'],r['seed'],r['length']) for r in runs}:
        raise ValueError('Exploratory keys do not match locked study')
    for length in (96,128,256):
        cohort=[r for r in runs if r['length']==str(length)]
        subgroup=raw/f'sequence_{length}_ac'
        output=folder/f'independent_{length}'
        output.mkdir(exist_ok=True)
        checks.extend(clock_stats(subgroup,cohort,output))
    if len(checks)!=54 or min(r['coverage'] for r in checks)<.97:
        raise ValueError('Invalid sequence telemetry')
    write_csv(folder/'independent_telemetry.csv',checks)
    print(f'Independently recomputed {len(checks)} exploratory phase integrations')


if __name__=='__main__':
    main()
