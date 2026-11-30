"""Matrix illustrations and empirical distributions from preserved CUR runs."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.spatial.distance import cdist, pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from nystrom_project.iterative_cur import iterative_cur, relative_frobenius_error

OUT = ROOT/'results/iterativecur/figures'
OUT.mkdir(parents=True, exist_ok=True)
INK, TEAL, ORANGE, PURPLE = '#19344B', '#007F78', '#BA6228', '#7963A5'
CMAP = LinearSegmentedColormap.from_list('similarity', ['#F5F8FA', '#9DBBCC', INK])
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12, 'text.color':INK,
                     'axes.labelcolor':INK, 'axes.edgecolor':'#B9C5CE',
                     'xtick.color':INK, 'ytick.color':INK, 'axes.spines.top':False,
                     'axes.spines.right':False, 'pdf.fonttype':42, 'figure.facecolor':'white'})


def save(fig, name):
    fig.savefig(OUT/f'{name}.pdf', facecolor='white')
    fig.savefig(OUT/f'{name}.png', dpi=180, facecolor='white')
    plt.close(fig)


def matrix(ax, A, title, cmap=CMAP, vmin=0, vmax=1):
    ax.imshow(A, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', aspect='equal')
    ax.set(xticks=[], yticks=[], title=title)
    for spine in ax.spines.values():
        spine.set_visible(False)


def illustrations():
    rng = np.random.default_rng(6220)
    points = rng.standard_normal((36, 2))
    points = points[np.argsort(points[:, 0])]
    h = np.median(pdist(points))
    A = np.exp(-cdist(points, points, 'sqeuclidean')/(2*h*h))
    result = iterative_cur(A, 1e-3, 4, seed=2)
    I, J = result.rows[:4], result.columns[:4]
    app_points = np.random.default_rng(6220).standard_normal((128,2))
    app_points = app_points[np.argsort(app_points[:,0])]
    app_h = np.median(pdist(app_points))
    app_A = np.exp(-cdist(app_points,app_points,'sqeuclidean')/(2*app_h*app_h))
    app_result = iterative_cur(app_A,1e-3,8,seed=2)
    fig = plt.figure(figsize=(12, 3.25))
    ax = fig.add_axes([.03,.22,.20,.64])
    ax.scatter(*app_points.T,c=app_points[:,0],cmap=CMAP,s=18,edgecolors=INK,linewidths=.25)
    ax.set(title='128 samples',xticks=[],yticks=[])
    matrix(fig.add_axes([.30,.19,.23,.70]), app_A, 'Similarity matrix')
    matrix(fig.add_axes([.63,.19,.05,.70]), app_result.C, '')
    bound = np.max(np.abs(app_result.U))
    matrix(fig.add_axes([.73,.47,.05,.16]), app_result.U, '',cmap='RdBu_r',vmin=-bound,vmax=bound)
    matrix(fig.add_axes([.83,.47,.15,.16]), app_result.R, '')
    fig.text(.80,.92,'Stored CUR factors',ha='center',fontsize=12)
    count = app_result.C.size+app_result.U.size+app_result.R.size
    fig.text(.80,.11,f'{count:,} values  /  {app_A.size:,} in A',ha='center',fontsize=11)
    save(fig, 'application')
    (OUT/'application.json').write_text(json.dumps(dict(n=128,dimension=2,data_seed=6220,
        block_size=8,selection_seed=2,tolerance=1e-3,rank=app_result.rank,bandwidth=app_h,
        exact_error=relative_frobenius_error(app_A,app_result),factor_entries=count,
        original_entries=app_A.size,note='Illustration separate from study matrices; factors shown, not reconstruction.'),indent=2)+'\n')

    fig = plt.figure(figsize=(12, 3.6))
    specs = [(0.03,.22,.24,.65),(0.38,.22,.04,.65),(.53,.49,.07,.13),(.71,.49,.24,.08)]
    axes = [fig.add_axes(s) for s in specs]
    matrix(axes[0], A, r'$A$: selected rows and columns')
    for index in J:
        axes[0].add_patch(Rectangle((index-.5,-.5),1,36,fill=False,ec=TEAL,lw=1.3))
    for index in I:
        axes[0].add_patch(Rectangle((-.5,index-.5),36,1,fill=False,ec=ORANGE,lw=1.3))
    matrix(axes[1], A[:,J], r'$C$')
    W = A[np.ix_(I,J)]
    matrix(axes[2], W, r'$W$')
    matrix(axes[3], A[I,:], r'$R$')
    fig.text(.40,.10,'Selected columns',ha='center',color=TEAL)
    fig.text(.565,.31,'Intersection',ha='center')
    fig.text(.83,.31,'Selected rows',ha='center',color=ORANGE)
    save(fig,'cur-matrices')
    G = np.random.default_rng(2).standard_normal((4,36))
    Y = G@A
    fig, axes = plt.subplots(3, 3, figsize=(11.5,2.8), layout='constrained',
                             gridspec_kw={'width_ratios':[1,3,1.3]})
    steps = [iterative_cur(A,1e-12,4,seed=2,max_rank=rank) for rank in [4,8,12]]
    residuals = [Y-(Y[:,s.columns]@s.U)@s.R for s in steps]
    residual_bound = max(np.max(np.abs(r)) for r in residuals)
    for row, (step,residual) in enumerate(zip(steps,residuals)):
        matrix(axes[row,1],residual,'',cmap='RdBu_r',vmin=-residual_bound,vmax=residual_bound)
        axes[row,0].axis('off')
        axes[row,0].text(1,.5,f'{step.rank} selected\nrows / columns',ha='right',va='center',fontsize=13)
        axes[row,2].axis('off')
        axes[row,2].text(0,.5,f'Error: {relative_frobenius_error(A,step):.2%}',va='center',fontsize=13)
    axes[0,1].set_title('Residual sketch: always 4 × 36')
    save(fig,'residual-sketch')
    (OUT/'illustration.json').write_text(json.dumps(dict(seed=6220,n=36,dimension=2,
        bandwidth=h,block_size=4,selection_seed=2,rank=result.rank,
        exact_error=relative_frobenius_error(A,result),selected_rows=result.rows.tolist(),
        selected_columns=result.columns.tolist(),note='Explanatory illustration, separate from experimental datasets.'),indent=2)+'\n')


def error_distribution(profile, names):
    trials = json.loads((ROOT/'results/iterativecur'/profile/'trials.json').read_text())
    fig, ax = plt.subplots(figsize=(10.6,3.8), layout='constrained')
    for (method,label), color, ls in zip(names, [TEAL,ORANGE,PURPLE], ['-','--',':']):
        subset = [r for r in trials if r['method']==method]
        values = np.sort([r['exact_error']/r['tolerance'] for r in subset])
        failures = sum(v>1 for v in values)
        ax.step(values, 100*np.arange(1,len(values)+1)/len(values), where='post',
                color=color,ls=ls,lw=2.4,label=f'{label}  ({failures}/{len(values)} missed target)')
    ax.axvline(1,color=INK,lw=1.2)
    ax.text(1.02,104,'Target',va='bottom',fontsize=10)
    ax.set(xlabel=r'Actual relative error / requested error',ylabel='Cumulative fraction (%)',
           xlim=(0,1.58),ylim=(0,112),yticks=[0,25,50,75,100])
    ax.grid(axis='y',color='#E7EBEE',lw=.7)
    ax.legend(loc='lower right',frameon=True,facecolor='white',edgecolor='white',framealpha=1,fontsize=11)
    save(fig,f'{profile}-accuracy')


def spectral_accuracy():
    trials = json.loads((ROOT/'results/iterativecur/paired/trials.json').read_text())
    raw = [json.loads(line) for line in (ROOT/'results/iterativecur/paired/runs.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(1,2,figsize=(11.5,3.7),layout='constrained')
    for ax,family,title in zip(axes,['gap','decay'],['Spectral gap','Gradual decay']):
        spectrum = np.array(next(r['matrix_metadata']['singular_values'] for r in raw
            if r['family']==family and r['n']==512 and r['data_seed']==6220))
        tail = np.sqrt(np.r_[np.cumsum(spectrum[::-1]**2)[::-1],0]/np.sum(spectrum**2))
        ax.semilogy(np.arange(512),tail[:-1],color=INK,lw=1.7,label='Best rank-r approximation')
        for method,label,color,marker in [('recycled','Recycled',TEAL,'o'),('fresh','Fresh',ORANGE,'s'),('doubling','Doubling',PURPLE,'^')]:
            rows = [r for r in trials if r['family']==family and r['n']==512
                    and r['data_seed']==6220 and r['method']==method]
            ax.scatter([r['rank'] for r in rows],[r['exact_error'] for r in rows],
                       s=32,marker=marker,facecolors='none',edgecolors=color,linewidths=1,label=label)
        ax.set(title=title,xlabel='Selected row / column count r',ylabel='Relative Frobenius error',
               ylim=(1e-12,1.5),xlim=(0,525))
        ax.grid(axis='y',color='#E7EBEE',lw=.6)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,frameon=False,fontsize=10)
    save(fig,'spectrum-accuracy')


if __name__ == '__main__':
    illustrations()
    error_distribution('paired',[('recycled','Recycled sketch'),('fresh','Fresh sketch'),('doubling','Rank doubling')])
    error_distribution('stopping',[('recycled','Selection sketch'),('independent','Independent check'),('certified','Adjusted independent check')])
    spectral_accuracy()
