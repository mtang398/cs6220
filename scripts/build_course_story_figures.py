"""Presentation figures from retained matrices and completed scaling measurements.

No solver runs. Matrices are the existing Smooth diagnostic; timing ranges
span two runs of each fixed configuration, not independent data samples.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/course-project'
INK, TEAL, ORANGE = '#172B3A', '#007F78', '#C56B28'
BANDWIDTH = {'broad': r'$h=h_0$', 'narrow': r'$h=0.35h_0$'}


def save(fig, name):
    for suffix in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})
    matrices = np.load(OUT / 'matrix-visual-data.npz')
    cmap = LinearSegmentedColormap.from_list('kernel_story', ['#F1F5F8', '#789EBD', '#203E5B'])
    fig = plt.figure(figsize=(12, 3.1), layout='constrained')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, .1, 2.4])
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(matrices['K'], cmap=cmap, vmin=0, vmax=1, interpolation='nearest', rasterized=True)
    ax.set_title('Dense kernel K', fontsize=17, fontweight='bold')
    ax.set(xticks=[], yticks=[])
    fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.06, pad=.08, ticks=[0, .5, 1], label='Kernel entry')
    ax = fig.add_subplot(gs[0, 2]); ax.axis('off')
    ax.text(0, .88, r'$A\alpha=y,\quad A=K+\lambda I$', fontsize=28, transform=ax.transAxes)
    ax.text(0, .64, 'Fit kernel ridge regression coefficients', fontsize=18, transform=ax.transAxes)
    ax.text(0, .40, 'Direct Cholesky', fontsize=18, fontweight='bold', transform=ax.transAxes)
    ax.text(.47, .40, r'$O(n^3)$ factorization', fontsize=18, transform=ax.transAxes)
    ax.text(0, .17, 'Conjugate gradient', fontsize=18, fontweight='bold', transform=ax.transAxes)
    ax.text(.47, .17, r'$O(n^2)$ per dense step', fontsize=18, transform=ax.transAxes)
    save(fig, 'story-problem')

    summary = json.loads((OUT / 'scaling/summary.json').read_text())
    groups = {(g['case'], g['regime'], g['n'], g['method'], g['rank']): g for g in summary['groups']}
    # Explain the kernel parameter using the exact scaling-study inputs.
    inputs = np.load(OUT / 'scaling/inputs.npz')
    X = inputs['X'][:128]
    X = X[np.argsort(X[:, 0])]
    h0 = float(inputs['bandwidth'])
    d2 = np.sum((X[:, None, :] - X[None, :, :])**2, axis=2)
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 3.5), layout='constrained',
                            gridspec_kw={'width_ratios': [1.35, 1, 1]})
    distance = np.linspace(0, 3, 250)
    for factor, color, style in [(1, INK, '-'), (.35, '#78649D', '--')]:
        axs[0].plot(distance, np.exp(-distance**2/(2*factor**2)), color=color,
                    ls=style, lw=2.5, label=BANDWIDTH['broad' if factor==1 else 'narrow'])
    axs[0].set(xlabel=r'Distance / $h_0$', ylabel='Kernel value', ylim=(0, 1.03),
               title='Similarity decreases with distance')
    axs[0].legend(frameon=False, fontsize=13); axs[0].grid(alpha=.15)
    for ax, factor, case in zip(axs[1:], [1, .35], ['broad', 'narrow']):
        im = ax.imshow(np.exp(-d2/(2*(factor*h0)**2)), vmin=0, vmax=1, cmap=cmap,
                       interpolation='nearest', rasterized=True)
        ax.set(title=BANDWIDTH[case], xticks=[], yticks=[])
    fig.colorbar(im, ax=list(axs[1:]), fraction=.035, pad=.025, label='Kernel value', ticks=[0, .5, 1])
    save(fig, 'story-bandwidth')

    # Fixed and growing m are compared across every measured n, without best-grid selection.
    sizes = [1024, 2048, 4096, 8192, 16384]
    for case in ['broad', 'narrow']:
        fig, axs = plt.subplots(1, 2, figsize=(12.4, 3.9), sharey=True, layout='constrained')
        for ax, method, name, color in zip(axs, ['schur','nystrom'], ['Schur-CG','Nyström-PCG'], [TEAL,ORANGE]):
            for policy, style, marker in [('fixed','-','o'), ('fraction','--','s'), ('direct',':','D')]:
                values = [groups[(case,'primary',n,'direct' if policy=='direct' else method,
                                   0 if policy=='direct' else 512 if policy=='fixed' else n//8)] for n in sizes]
                assert all(v['complete'] for v in values)
                means=np.array([v['total_seconds'] for v in values])
                low=np.array([v['total_seconds_min'] for v in values])
                high=np.array([v['total_seconds_max'] for v in values])
                label={'fixed':r'$m=512$', 'fraction':r'$m=n/8$', 'direct':'Direct Cholesky'}[policy]
                ax.errorbar(sizes, means, yerr=[means-low,high-means], color=INK if policy=='direct' else color,
                            ls=style, marker=marker, lw=2, ms=6, capsize=3, label=label)
            ax.set(xscale='log',yscale='log',xlabel='Number of training samples n',title=name,
                   ylabel='Total runtime (s)')
            ax.set_xticks(sizes,[f'{n:,}' for n in sizes],rotation=25)
            ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=12)
        save(fig, 'story-count-scaling-'+case)

    # A cost breakdown explains the difference between the two m policies.
    fig, ax = plt.subplots(figsize=(11.7,3.7),layout='constrained')
    for i,(method,m) in enumerate([('schur',512),('schur',2048),('nystrom',512),('nystrom',2048)]):
        r=groups[('narrow','primary',16384,method,m)]
        color=TEAL if method=='schur' else ORANGE
        ax.bar(i,r['setup_seconds'],color=color,label='Setup' if i==0 else None)
        ax.bar(i,r['solve_seconds'],bottom=r['setup_seconds'],facecolor='white',edgecolor=color,
               hatch='///',label='CG + residual check' if i==0 else None)
        ax.text(i,r['total_seconds']+.6,f"{r['total_seconds']:.2f} s\n{r['iterations']:.0f} iterations",ha='center',fontsize=13)
    ax.set(xticks=range(4),xticklabels=['Schur-CG\nm = 512','Schur-CG\nm = 2,048','Nyström-PCG\nm = 512','Nyström-PCG\nm = 2,048'],
           ylabel='Total runtime (s)',ylim=(0,34))
    ax.legend(loc='upper left',frameon=False);ax.grid(axis='y',alpha=.15)
    save(fig,'story-setup-cost')
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 3.9), sharey=True, layout='constrained')
    for ax, case in zip(axs, ('broad', 'narrow')):
        for method, label, color, marker in [('schur', 'Schur-CG', TEAL, 'o'), ('nystrom', 'Nyström-PCG', ORANGE, 's')]:
            values = [groups[(case, 'weak', 8192, method, rank)] for rank in (512, 1024)]
            assert all(v['complete'] for v in values)
            means = np.array([v['total_seconds'] for v in values])
            low = np.array([v['total_seconds_min'] for v in values])
            high = np.array([v['total_seconds_max'] for v in values])
            ax.errorbar([0, 1], means, yerr=[means-low, high-means], color=color, marker=marker,
                        lw=2.5, ms=8, capsize=5, label=label)
            for i, value in enumerate(means):
                offset = 10 if method == 'schur' else -14
                if case == 'narrow' and i == 1:
                    offset = -18 if method == 'schur' else 10
                shift = (14, -10) if case == 'broad' and method == 'nystrom' and i == 0 else (0, offset)
                if case == 'narrow' and i == 1:
                    shift = (12, -3)
                ax.annotate(f'{value:.2f} s', (i, value), xytext=shift,
                            textcoords='offset points', ha='left' if shift[0] else 'center', fontsize=15, color=color)
        direct = groups[(case, 'weak', 8192, 'direct', 0)]
        ax.axhspan(direct['total_seconds_min'], direct['total_seconds_max'], color=INK, alpha=.08)
        ax.axhline(direct['total_seconds'], color=INK, ls='--', lw=1.8, label='Direct Cholesky')
        ax.text(.03, direct['total_seconds']+.35, f"Direct: {direct['total_seconds']:.2f} s",
                transform=ax.get_yaxis_transform(), fontsize=14, color=INK)
        ax.set(xlim=(-.3, 1.3), ylim=(0, 15.8), xticks=[0, 1], xticklabels=['512', '1,024'],
               xlabel='Number of selected columns m', title=BANDWIDTH[case])
        ax.grid(axis='y', alpha=.15)
    axs[0].set_ylabel('Total runtime (s)')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False)
    save(fig, 'story-weak-counts')
    (OUT / 'story-figures.json').write_text(json.dumps({
        'sources': ['matrix-visual-data.npz', 'scaling/summary.json', 'scaling/inputs.npz'],
        'problem_matrix': 'Existing Smooth n=256 kernel; entry color range [0,1]. Complexity labels refer to dense algorithms, not measured fits.',
        'weak_count_plot': 'n=8192, mu=1e-5/2048; arithmetic mean and raw range of two completed timings; both bandwidth cases; selected counts 512 and 1024; linear common y axis. Direct shaded range spans its two timings.',
        'bandwidth_figure': 'Exact Gaussian kernel values on the first 128 scaling inputs sorted by their first coordinate, shared [0,1] scale. Distance curves use d/h0 and measured bandwidth multipliers.',
        'count_scaling': 'All five measured sizes, primary regularization, fixed m=512 and growing m=n/8; mean and raw timing ranges; shared log y axes. Separate panels per method and separate figures per bandwidth.',
        'setup_cost': 'n=16384, h=0.35h0, mean setup and solve components, m=512 and 2048; linear axis starts at zero; iteration counts from the same groups.',
        'exports': [p.name for p in sorted(OUT.glob('story-*.pdf'))] + [p.name for p in sorted(OUT.glob('story-*.png'))]
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
