"""Presentation views of the existing experiment; no new solves or data filtering."""
from pathlib import Path
import json
import hashlib
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/course-project'


def main():
    summary = json.loads((OUT / 'summary.json').read_text())
    rows = [json.loads(x) for x in (OUT / 'runs.jsonl').read_text().splitlines()]
    spectra = json.loads((OUT / 'spectra.json').read_text())
    lookup = {(r['dataset'], r['regularization'], r['method'], r['selector'], r['rank']): r
              for r in summary['aggregates']}
    def get(dataset, method, rank, selector='fps'):
        r = lookup[(dataset, 1e-5, method, selector, rank)]
        assert r['completed_seeds'] == r['expected_seeds']
        return r
    plt.rcParams.update({'font.size': 16, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    colors = {'schur': '#007F78', 'nystrom': '#C56B28'}
    labels = {'schur': 'Schur-CG', 'nystrom': 'Nystrom-PCG'}
    def save(fig, name):
        fig.savefig(OUT / f'presentation-{name}.pdf', bbox_inches='tight')
        fig.savefig(OUT / f'presentation-{name}.png', bbox_inches='tight', dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.8), layout='constrained')
    for ax, dataset in zip(axes.flat, ['smooth', 'random', 'mixed', 'Concrete', 'Airfoil']):
        for method, marker in [('schur', 'o'), ('nystrom', 's')]:
            vs = [get(dataset, method, rank)['total_seconds'] for rank in [128, 320, 640]]
            mid = np.array([v['median'] for v in vs])
            ax.errorbar([128, 320, 640], mid,
                        yerr=[mid-[v['minimum'] for v in vs], [v['maximum'] for v in vs]-mid],
                        marker=marker, color=colors[method], capsize=3, label=labels[method])
        direct = get(dataset, 'direct', 0, 'none')['total_seconds']['median']
        ax.axhline(direct, color='#555555', linestyle='--', label='Direct Cholesky')
        ax.set(title=dataset.capitalize(), xticks=[128, 320, 640], xlabel='Selected points',
               ylabel='Complete time (s)', yscale='log')
    handles, names = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(handles, names, loc='center', frameon=False)
    save(fig, 'runtime')

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), layout='constrained')
    sp = sorted([r for r in spectra if r['dataset']=='smooth' and r['regularization']==1e-5
                 and r['selector']=='fps'], key=lambda r:r['rank'])
    for method, marker in [('schur', 'o'), ('nystrom', 's')]:
        axes[0].plot([r['rank'] for r in sp], [r[f'kappa_{"S" if method=="schur" else "nystrom"}'] for r in sp],
                     marker=marker, color=colors[method], label=labels[method])
        axes[1].plot([r['rank'] for r in sp], [r[f'{method}_iterations'] for r in sp],
                     marker=marker, color=colors[method], label=labels[method])
    axes[0].set(ylabel='Condition number', yscale='log')
    axes[1].set(ylabel='CG iterations')
    for ax in axes:
        ax.set(xlabel='Selected points', xticks=[32, 64, 128]); ax.legend(frameon=False)
    save(fig, 'spectrum-convergence')

    fig, ax = plt.subplots(figsize=(9.6, 3.3), layout='constrained')
    cost_values = []
    for i, (method, rank) in enumerate([('nystrom', 320), ('nystrom', 640), ('schur', 320), ('schur', 640)]):
        rs = [r for r in rows if r['dataset']=='smooth' and r['regularization']==1e-5
              and r['selector']=='fps' and r['method']==method and r['rank']==rank]
        assert len(rs)==6 and all(r['status']=='converged' for r in rs)
        setup, solve = [st.mean(r[f] for r in rs) for f in ['setup_seconds', 'solve_seconds']]
        ax.bar(i, setup, color='#203E5B', label='Setup' if i==0 else None)
        ax.bar(i, solve, bottom=setup, color='#A3CFC8', hatch='//', label='Solve + verification' if i==0 else None)
        ax.text(i, setup+solve+.008, f'{setup+solve:.3f} s', ha='center', fontsize=16)
        cost_values.append(dict(method=method, rank=rank, mean_setup=setup, mean_solve=solve,
                                mean_total=setup+solve, mean_iterations=st.mean(r['iterations'] for r in rs)))
    ax.set(xticks=range(4), xticklabels=['Nystrom\n320', 'Nystrom\n640', 'Schur\n320', 'Schur\n640'],
           ylabel='Mean complete time (s)', ylim=(0, .65))
    ax.legend(loc='upper left', frameon=False, fontsize=14)
    save(fig, 'cost')

    table = [r'\begin{tabular}{lrr}\toprule', r'Selector & CG iterations & Complete time (s)\\\midrule']
    for selector, label in [('uniform','Uniform'), ('fps','Farthest point'), ('rpcholesky','RPCholesky')]:
        r=get('Concrete','schur',320,selector)
        table.append(f"{label} & {r['iterations']['median']:.0f} & {r['total_seconds']['median']:.3f}"+r'\\')
    table.append(r'\bottomrule\end{tabular}')
    (OUT/'presentation-selection.tex').write_text('\n'.join(table)+'\n')
    metadata = dict(sources={p:hashlib.sha256((OUT/p).read_bytes()).hexdigest()
                            for p in ['runs.jsonl','summary.json','spectra.json']},
                    runtime='Median of three seed means; bars span seed means; two repeats per seed.',
                    spectrum='Existing Smooth n=256 diagnostic; FPS, lambda=1e-5, selection seed 0.',
                    cost='Arithmetic means of all six runs; stacked components add to complete time.',
                    selection='Concrete, Schur, m=320, lambda=1e-5; median of seed means.',
                    cost_values=cost_values)
    (OUT/'presentation-assets.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__ == '__main__':
    main()
