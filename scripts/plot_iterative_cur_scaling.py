"""Plot completed CUR scaling runs, preserving failed-accuracy return times."""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/iterativecur/scaling/runs.jsonl'
OUT=ROOT/'results/iterativecur/figures'
METHODS=['recycled','fresh','doubling']
COLORS={'recycled':'#007F78','fresh':'#BA6228','doubling':'#7963A5'}
MARKERS={'recycled':'o','fresh':'s','doubling':'^'}
NAMES={'recycled':'Recycled sketch','fresh':'Fresh sketch','doubling':'Rank doubling'}
TITLES={'gap':'Spectral gap','decay':'Gradual decay','kernel_h1':r'Gaussian similarities: $h=h_0$','kernel_h035':r'Gaussian similarities: $h=0.35h_0$'}
SIZES=[1024,2048,4096,8192]
INK='#19344B'

def load():
    rows=[json.loads(line) for line in SOURCE.read_text().splitlines() if line]
    assert len(rows)==288
    paired=defaultdict(list)
    for row in rows:
        assert row['block_size']==32 and row['tolerance']==1e-3
        paired[(row['family'],row['n'],row['method'],row['data_seed'],row['seed'])].append(row)
    configs=[]
    for key,group in paired.items():
        assert len(group)==2 and {r['repeat'] for r in group}=={0,1}
        assert len({r['verified'] for r in group})==1
        assert len({r['matrix_sha256'] for r in group})==1
        f,n,m,ds,s=key
        configs.append(dict(family=f,n=n,method=m,data_seed=ds,seed=s,
            verified=group[0]['verified'],status=group[0]['status'],rank=group[0]['rank'],
            seconds=float(np.mean([r['timings']['total_seconds'] for r in group])),
            verified_seconds=float(np.mean([r['verified_total_seconds'] for r in group])),
            error=group[0]['exact_error']))
    assert len(configs)==144
    return configs

def plot(configs,families,name):
    report=len(families)==4
    fig,axes=plt.subplots(2 if report else 1,2,figsize=(12.8,7.7 if report else 4.15),sharey=True)
    axes=np.asarray(axes).ravel()
    fig.subplots_adjust(left=.075,right=.96,bottom=.13 if report else .19,top=.89 if report else .81,wspace=.19,hspace=.40)
    for ax,family in zip(axes,families):
        ax.set_title(TITLES[family] if report else (r'$h=h_0$' if family=='kernel_h1' else r'$h=0.35h_0$'),fontsize=14 if report else 17,pad=10,fontweight='normal')
        for method_index,method in enumerate(METHODS):
            medians=[]
            for pos,n in enumerate(SIZES):
                group=sorted([r for r in configs if r['family']==family and r['n']==n and r['method']==method],key=lambda r:r['seed'])
                assert len(group)==3
                good=[r['seconds'] for r in group if r['verified']]
                medians.append(float(np.median(good)) if good else np.nan)
                if good:
                    median=np.median(good)
                    ax.vlines(pos,min(good),max(good),color=COLORS[method],alpha=.5,lw=1.2,zorder=2)
                    if len(good)<3:
                        # Separate the count from overlapping failed-return markers.
                        ax.annotate(f'{len(good)}/3',(pos,median),xytext=(9,7 if method=='recycled' else 12),textcoords='offset points',fontsize=11 if report else 14,color=COLORS[method],weight='bold')
                failed=[r for r in group if not r['verified']]
                for j,r in enumerate(failed):
                    offset=(-.075 if j==0 else .075)
                    ax.plot(pos+offset,r['seconds'],marker=MARKERS[method],ms=7.2,mfc='white',mec=COLORS[method],mew=1.5,ls='none',zorder=5)
            ax.plot(range(4),medians,color=COLORS[method],marker=MARKERS[method],lw=1.8,ms=6,zorder=4)
        ax.set_yscale('log');ax.set_ylim(.007,18);ax.set_xlim(-.12,3.38)
        ax.set_xticks(range(4),['1,024','2,048','4,096','8,192'])
        ax.set_yticks([.01,.1,1,10]);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
        ax.set_xlabel('Matrix size n (doubling)',labelpad=6,fontsize=12 if report else 14)
        ax.grid(axis='y',which='major',color='#E4EBEF',lw=.8)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=12 if report else 14)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#D2DCE2')
    for i in [0,2] if report else [0]:axes[i].set_ylabel('Construction time (s, log scale)',labelpad=8,fontsize=12 if report else 14)
    handles=[Line2D([0],[0],color=COLORS[m],marker=MARKERS[m],lw=1.8,ms=6,label=NAMES[m]) for m in METHODS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.99 if report else .99),ncol=3,frameon=False,columnspacing=2.7,handlelength=2,fontsize=12 if report else 14)
    if report:
        fig.text(.075,.048,'Filled: median of seeds meeting the target; bars: observed range.  Open: target missed.',fontsize=10.7,color=INK)
        fig.text(.075,.021,'Three seeds per point; labels show exceptions to 3/3 success. Each seed averages two timing repeats.',fontsize=10.7,color=INK)
    else:
        fig.text(.075,.018,'Medians and observed ranges; labels show targets met / 3 (otherwise 3/3).',fontsize=12,color=INK)
    OUT.mkdir(parents=True,exist_ok=True)
    for suffix in ['pdf','png']:fig.savefig(OUT/f'{name}.{suffix}',dpi=180,facecolor='white')
    plt.close(fig)

def review(configs):
    lines=['# IterativeCUR scaling results and figure definitions','',
    'Source: `results/iterativecur/scaling/runs.jsonl`; 288 completed timed runs, 144 distinct configurations, 48 per method. Each configuration has two timing repeats. Original stopping rules; b=32, tolerance1e-3; n=1024,2048,4096,8192; three sketch seeds and one data seed.',
    '', '## Figure interpretation','',
    'Both figures show actual construction seconds on a common logarithmic vertical scale. For each seed, average its two timing repeats first. Filled connected points show the median among seeds that met the exact target; vertical bars span those successful seed averages. Hollow markers show each failed seed average, offset horizontally by at most0.075 of a size step solely to separate coincident markers. A labeled 1/3 or2/3 indicates the number of successful seeds; every other method/size point has3/3. No confidence intervals are claimed. Failed returns are not connected into successful time-to-accuracy curves.',
    '', 'Medians based on different successful seed subsets are descriptive, not paired speedup estimates. Matched-seed comparisons below require both methods to have met the target. Exact validation time is excluded from the plotted construction time; the separate verified-total comparison includes it. Matrix generation is excluded from both.',
    '', 'For the controlled families n is the row count and the matrix has3n/2 columns; Gaussian matrices are n×n. These are distinct families, not identical workloads.',
    '', '## All completed measurements','',
    '| Family | n | Method | Target met | Median successful construction (s) | Failed construction times (s) |',
    '|---|---:|---|---:|---:|---|']
    for f in TITLES:
        for n in SIZES:
            for m in METHODS:
                g=[r for r in configs if r['family']==f and r['n']==n and r['method']==m]
                good=[r['seconds'] for r in g if r['verified']]
                bad=[r['seconds'] for r in g if not r['verified']]
                lines.append(f'| {f} | {n} | {m} | {len(good)}/3 | {np.median(good):.6g} | '+(', '.join(f'{t:.6g}' for t in bad) if bad else '—')+' |')
    lines += ['', '## Matched comparisons at n=8192','',
        'Ratios are the baseline mean divided by the recycled mean over the same successful seed set, after averaging timing repeats. They are not averages of individual speedups. A small eligible count limits the comparison.', '',
        '| Family | Baseline | Matched seeds | Construction ratio | Including exact validation |',
        '|---|---|---:|---:|---:|']
    for f in TITLES:
        a={r['seed']:r for r in configs if r['family']==f and r['n']==8192 and r['method']=='recycled' and r['verified']}
        for m in ['fresh','doubling']:
            b={r['seed']:r for r in configs if r['family']==f and r['n']==8192 and r['method']==m and r['verified']}
            seeds=sorted(a.keys()&b.keys())
            ratios=[np.mean([b[s][key] for s in seeds])/np.mean([a[s][key] for s in seeds]) if seeds else None for key in ['seconds','verified_seconds']]
            lines.append(f'| {f} | {m} | {len(seeds)}/3 | '+('— | —' if not seeds else f'{ratios[0]:.3f}× | {ratios[1]:.3f}×')+' |')
    lines += ['', '## Findings and presentation use','',
        '- Recycled sketch meets44/48 targets, fresh sketch46/48, and rank doubling48/48. The four and two misses respectively are distinct configurations, not eight and four independent failures from timing repeats.',
        '- Every target was met through n=4096. At n=8192, recycled sketch misses2/3 gradual-decay and2/3 h=0.35h0 cases; fresh sketch misses1/3 gradual-decay and1/3 h=h0 cases.',
        '- For gradual decay at8192, recycled and fresh have no mutually successful seed. A paired speedup there cannot be reported. Recycled versus doubling has only one successful matched seed.',
        '- The kernel-only slide preserves both bandwidths and all four sizes. The report figure preserves all four families. Conditional successful timings must not become an unconditional claim that recycling is faster at the requested accuracy.',
        '', 'Suggested caption: Original stopping rules; b=32, requested relative Frobenius error1e-3. Construction times average two repeats per seed. Filled points and ranges summarize the seeds passing exact post-run validation; hollow points show inaccurate returns. Three seeds per case; labels mark reduced successful counts. Logarithmic time axis. Exact validation time is measured separately.',
        '', 'No solver or original figure was changed. Plot generation performs no matrix solves or experiments.']
    (ROOT/'docs/iterativecur-scaling-review.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    data=load()
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'figure.facecolor':'white'}):
        plot(data,['kernel_h1','kernel_h035'],'scaling-time')
        plot(data,list(TITLES),'scaling-all')
    review(data)
