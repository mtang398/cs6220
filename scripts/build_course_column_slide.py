"""Slide-only seven-count runtime comparison from the fresh completed measurements."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
HERE = PROJECT/'results/course-project'
summary_path = HERE/'column-supplement/full-grid-summary.json'
source = json.loads(summary_path.read_text())
records = [r for r in source['groups'] if r['regime']=='primary' and r['n']==16384
           and r['method'] in ['schur','nystrom'] and r['case'] in ['broad','narrow']]
counts = sorted({r['rank'] for r in records})
INK='#19344B'; MUTED='#60717C'; TEAL='#007F78'; ORANGE='#BA6228'
style = {'font.family':'DejaVu Sans','font.size':19,'text.color':INK,
         'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
         'axes.spines.top':False,'axes.spines.right':False,
         'axes.edgecolor':'#D4DDE3','pdf.fonttype':42,
         'figure.facecolor':'white','axes.facecolor':'white'}

with plt.rc_context(style):
    fig, ax = plt.subplots(figsize=(12.8,4.55))
    fig.subplots_adjust(left=.085,right=.978,bottom=.21,top=.97)
    for method,name,color,marker in [('schur','Schur-CG',TEAL,'o'),
                                     ('nystrom','Nyström-PCG',ORANGE,'s')]:
        for case,label,ls in [('broad',r'$h=h_0$',(0,(4,2.5))),
                              ('narrow',r'$h=0.35h_0$','-')]:
            rows = sorted([r for r in records if r['method']==method and r['case']==case],
                          key=lambda r:r['rank'])
            assert len(rows)==len(counts), 'Each series must have all actual m values.'
            assert all(r['complete'] and r['converged']==r['repeats'] for r in rows)
            xs=np.array([r['rank'] for r in rows])
            ys=np.array([r['total_seconds'] for r in rows])
            low=np.array([r['total_seconds_min'] for r in rows])
            high=np.array([r['total_seconds_max'] for r in rows])
            ax.errorbar(xs,ys,yerr=[ys-low,high-ys],color=color,ls=ls,
                        marker=marker,ms=6.5,lw=2.6,capsize=2,elinewidth=1.1,
                        label=name+', '+label,zorder=3)
    ax.set_yscale('log')
    ax.set(xlim=(min(counts)-55,max(counts)+65),ylim=(2.8,220),
           xticks=counts,xticklabels=[f'{m:,}' for m in counts],
           yticks=[3,10,30,100],yticklabels=['3','10','30','100'],
           xlabel='Selected columns m',ylabel='Total runtime (s)')
    ax.tick_params(length=0,pad=8,labelsize=17)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis='y',color='#E5EAEE',lw=.8);ax.set_axisbelow(True)
    ax.legend(loc='upper right',ncol=2,fontsize=16.5,handlelength=2.0,
              columnspacing=1.6,labelspacing=.65,frameon=False,
              bbox_to_anchor=(.995,1.005))
    fig.savefig(HERE/'slide-columns.pdf')
    fig.savefig(HERE/'slide-columns.png',dpi=180)
    plt.close(fig)

schur_counts={r['rank']:r for r in records if r['method']=='schur' and r['case']=='narrow'}
before,after=schur_counts[512],schur_counts[2048]
fact=(r'For Schur-CG at $h=0.35h_0$, $m:512\to2048$: '
      +f"${before['iterations']:g}\\to{after['iterations']:g}$ iterations; "
      +f"${before['total_seconds']:.2f}\\to{after['total_seconds']:.2f}$ s.")
(HERE/'slide-columns-fact.tex').write_text(fact+'\n')
(HERE/'slide-columns.json').write_text(json.dumps({
    'source':str(summary_path.relative_to(PROJECT)), 'counts':counts,
    'records':records, 'encoding':'One plot; method color and bandwidth line style; actual linear m positions and logarithmic time.',
    'uncertainty':'Mean and observed range of two runs per point; straight segments join measurements.'
},indent=2)+'\n')
