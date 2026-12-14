"""Make vector scaling and trade-off figures from validated summaries."""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from experiments.analyze import MODELS

STYLE = {'bert': ('#185581', 'o'), 'distilbert': ('#9d4501', 's'), 'albert': ('#067150', '^')}


def records(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def error_curve(ax, summary, model, phase, metric, train_size=None):
    definition = [d for d in summary if d['model'] == model and d['metric'] == metric and d['mean']]
    if train_size is None:
        data = sorted((int(d['n']), d) for d in definition if d['phase'] == phase)
    else:
        data = [(int(d['phase'].split('_')[1]), d) if d['phase'].startswith('inference_') else (phase, d)
                for d in definition if int(d['n']) == train_size
                and (d['phase'].startswith('inference_') or d['phase'] == 'evaluate')]
        data = sorted(data)
    if not data:
        return
    x, rows = zip(*data)
    color, marker = STYLE[model]
    ax.errorbar(x, [float(row['mean']) for row in rows],
                yerr=[float(row['sd']) if row['sd'] else 0 for row in rows], label=MODELS[model],
                color=color, marker=marker, markersize=4.3, lw=1.45, capsize=2.25, zorder=3)


def format_ax(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#d9dfe4', linewidth=.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def save(fig, name, output, preview):
    for extension in ('pdf', 'svg'):
        fig.savefig(output / f'{name}.{extension}', bbox_inches='tight', pad_inches=.06)
    if preview:
        fig.savefig(preview / f'{name}.png', dpi=145, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def training(summary, models, sizes, out, preview):
    fig, grid = plt.subplots(2, 2, figsize=(7.05, 4.15), layout='constrained')
    specs = (('quality', 'f1', 'Positive-class F1'), ('train', 'seconds', 'Training time (s)'),
             ('train', 'soc_j', 'Training SoC energy (J)'), ('train', 'rss_gib', 'Training peak RSS (GiB)'))
    for ax, (phase, metric, label) in zip(grid.flat, specs):
        for model in models:
            error_curve(ax, summary, model, phase, metric)
        format_ax(ax, label)
        ax.set_xticks(sizes, [f'{n:,}' for n in sizes])
        if phase == 'quality':
            ax.set_ylim(0, 1)
        else:
            ax.set_ylim(bottom=0)
    for ax in grid[1]:
        ax.set_xlabel('Labeled training reviews')
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=len(models),
               frameon=False, handlelength=1.7)
    save(fig, 'training_scaling', out, preview)


def inference(summary, models, max_train, full_test, out, preview):
    fig, grid = plt.subplots(2, 2, figsize=(7.05, 4.15), layout='constrained')
    specs = (('seconds', 'Inference per pass (s)'), ('soc_j', 'SoC energy per pass (J)'),
             ('rss_gib', 'Inference peak RSS (GiB)'), ('mps_driver_gib', 'MPS driver allocation (GiB)'))
    sizes = sorted({int(row['phase'].split('_')[1]) for row in summary if row['phase'].startswith('inference_')}
                   | {full_test})
    for ax, (metric, label) in zip(grid.flat, specs):
        for model in models:
            error_curve(ax, summary, model, full_test, metric, train_size=max_train)
        format_ax(ax, label)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.06)
        ax.set_xticks(sizes, [f'{n:,}' for n in sizes])
    for ax in grid[1]:
        ax.set_xlabel('Test reviews per pass')
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=len(models),
               frameon=False, handlelength=1.7)
    save(fig, 'inference_scaling', out, preview)


def tradeoff(pareto, models, size, out, preview):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.95), layout='constrained', sharey=True)
    styles = {model: STYLE[model] for model in models}
    for ax, phase, title in zip(axes, ('train', 'evaluate'), ('Fine-tuning', 'Inference')):
        subset = [d for d in pareto if d['seed'] == 'mean' and d['phase'] == phase and int(d['n']) == size]
        for d in subset:
            color, marker = styles[d['model']]
            ax.scatter(float(d['soc_j']), float(d['f1']), marker=marker, s=55,
                       linewidths=1.25, facecolors=color if d['pareto'] == '1' else 'white',
                       edgecolors=color, zorder=3)
        format_ax(ax, 'Positive-class F1' if phase == 'train' else '')
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.set_xlabel('Composite SoC energy (J)')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if subset:
            min_f1 = min(float(d['f1']) for d in subset)
            max_f1 = max(float(d['f1']) for d in subset)
            spread = max(.04, max_f1 - min_f1)
            ax.set_ylim(max(0, min_f1 - .35 * spread), min(1, max_f1 + .35 * spread))
    handles = [Line2D([], [], marker=marker, ls='', color=color, label=MODELS[key])
               for key, (color, marker) in styles.items()]
    fig.legend(handles=handles, loc='outside upper center', ncol=len(handles), frameon=False)
    save(fig, 'energy_f1_tradeoff', out, preview)


def memory_energy(summary, models, sizes, out, preview):
    fig, grid = plt.subplots(2, 2, figsize=(7.05, 4.15), layout='constrained')
    specs = (('train', 'gpu_j', 'Training GPU energy (J)'),
             ('train', 'mps_driver_gib', 'Peak MPS driver (GiB)'),
             ('evaluate', 'soc_j', 'Fixed-test SoC energy (J/pass)'),
             ('evaluate', 'seconds', 'Fixed-test time per pass (s)'))
    for ax, (phase, metric, label) in zip(grid.flat, specs):
        for model in models:
            error_curve(ax, summary, model, phase, metric)
        ax.set_xticks(sizes, [f'{n:,}' for n in sizes])
        format_ax(ax, label)
        ax.set_ylim(bottom=0)
    for ax in grid[1]:
        ax.set_xlabel('Labeled training reviews')
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=len(models),
               frameon=False, handlelength=1.7)
    save(fig, 'device_and_fixed_test', out, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path('results/processed'))
    parser.add_argument('--out', type=Path, default=Path('figures'))
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    summary = records(args.summary / 'summary.csv')
    pareto = records(args.summary / 'pareto.csv')
    runs = records(args.summary / 'runs.csv')
    models = [m for m in STYLE if any(r['model'] == m for r in runs)]
    sizes = sorted({int(r['n']) for r in runs})
    full_test = int(runs[0]['test_n'])
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.25, 'axes.labelsize': 8.15,
                        'legend.fontsize': 8.25, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                        'axes.linewidth': .65, 'xtick.major.width': .65, 'ytick.major.width': .65})
    training(summary, models, sizes, args.out, args.preview)
    inference(summary, models, max(sizes), full_test, args.out, args.preview)
    tradeoff(pareto, models, max(sizes), args.out, args.preview)
    memory_energy(summary, models, sizes, args.out, args.preview)


if __name__ == '__main__':
    main()
