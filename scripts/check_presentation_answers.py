"""Close the opening accuracy example and summarize existing baseline comparisons.

Instrumented small-system solves are diagnostics, separate from all timed records.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator,cg
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from nystrom_project.course_project import gaussian,select,SchurSystem,solve_case
from nystrom_project.preconditioners import LowRankPreconditioner
OUT=ROOT/'results/course-project'


def main():
    cfg=json.loads((ROOT/'configs/course-project.json').read_text());path=ROOT/'data/prepared'/cfg['datasets']['smooth']
    with np.load(path) as d:X=d['X_train'][:256].copy();b=d['y_train'][:256].copy();bw=float(d['bandwidth'])
    K=gaussian(X,X,bw);lam=1e-5;n=len(b);I=select(K,64,'fps',0);full=lambda v:K@v+lam*v
    ref=linalg.cho_solve(linalg.cho_factor(K+lam*np.eye(n)),b);nb=np.linalg.norm(b)
    factor=LowRankPreconditioner.from_sketch(K[:,I],K[np.ix_(I,I)],lam)
    approx=factor.apply(b)
    results=[]
    for method in ['nystrom','schur']:
        if method=='schur':
            op=SchurSystem(K,lam,I);action,reduce,lift=op.apply,op.reduce,op.lift;size=len(op.J);pre=None
        else:
            action,reduce,lift=full,lambda r:r,lambda r,y:y;size=n
            pre=LinearOperator((n,n),matvec=factor.apply,dtype=np.float64)
        operator=LinearOperator((size,size),matvec=action,dtype=np.float64)
        x=np.zeros(n);residual=b.copy();iterations=0;trace=[dict(iteration=0,relative_residual=1.)]
        for cycle in range(4):
            base=x.copy();rhs=reduce(residual)
            def callback(y):
                nonlocal iterations
                iterations+=1
                candidate=base+lift(residual,y)
                trace.append(dict(iteration=iterations,relative_residual=float(np.linalg.norm(b-full(candidate))/nb)))
            y,info=cg(operator,rhs,M=pre,atol=.5e-8*nb,rtol=0,maxiter=max(1,2000-iterations),callback=callback)
            x+=lift(residual,y);residual=b-full(x);relative=np.linalg.norm(residual)/nb
            if relative<=1e-8 or iterations>=2000:break
        original,record=solve_case(X,b,bw,lam,method,rank=64,selector='fps',seed=0)
        assert iterations==record['iterations'],(method,iterations,record['iterations'])
        assert np.linalg.norm(x-original)/np.linalg.norm(original)<1e-12
        assert relative<=1e-8
        results.append(dict(method=method,iterations=iterations,relative_residual=float(relative),
                            relative_coefficient_error=float(np.linalg.norm(x-ref)/np.linalg.norm(ref)),trace=trace))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'text.color':'#172B3A'})
    fig,ax=plt.subplots(figsize=(8.6,3.6),layout='constrained')
    for r,color,label in zip(results,['#C56B28','#007F78'],['Nyström-PCG','Schur-CG']):
        ax.plot([p['iteration'] for p in r['trace']],[p['relative_residual'] for p in r['trace']],
                color=color,lw=1.8,label=label)
        ax.scatter(r['iterations'],r['relative_residual'],s=40,color=color,zorder=3)
    one_res=float(np.linalg.norm(b-full(approx))/nb)
    ax.axhline(one_res,color='#7656A4',ls=':',lw=1.5,label='One-shot approximation')
    ax.axhline(1e-8,color='#526574',ls='--',lw=1.3,label=r'Target $10^{-8}$')
    ax.set(yscale='log',xlabel='CG iteration',ylabel='Original relative residual',ylim=(1e-10,1e4))
    ax.legend(frameon=False,ncol=2,fontsize=12,loc='upper center')
    for ext in ['pdf','png']:fig.savefig(OUT/f'presentation-accuracy-recovery.{ext}',bbox_inches='tight',dpi=180)
    plt.close(fig)
    # Baseline comparison: explicit minimum across the declared rank grid, for each method.
    summary=json.loads((OUT/'summary.json').read_text());a={(r['dataset'],r['regularization'],r['method'],r['selector'],r['rank']):r for r in summary['aggregates']}
    table=[r'\begin{tabular}{lrrrr}\toprule',r'Case & Schur-CG & \nys{}-PCG & Direct & CG\\\midrule']
    baseline=[]
    for dataset in ['smooth','random','mixed','Concrete','Airfoil']:
        row=dict(dataset=dataset)
        vals=[]
        for method in ['schur','nystrom']:
            r=min([a[(dataset,1e-5,method,'fps',k)] for k in [128,320,640]],key=lambda r:r['total_seconds']['median'])
            vals.append(f"{r['total_seconds']['median']:.3f} "+r'{\scriptsize ('+str(r['rank'])+')}')
            row[method]=dict(seconds=r['total_seconds']['median'],rank=r['rank'])
        direct=a[(dataset,1e-5,'direct','none',0)]['total_seconds']['median'];cgrow=a.get((dataset,1e-5,'cg','none',0))
        row['direct_seconds']=direct;row['cg_seconds']=None if cgrow is None else cgrow['total_seconds']['median']
        vals += [f'{direct:.3f}','NC' if cgrow is None else f"{row['cg_seconds']:.3f}"]
        table.append(dataset.capitalize()+' & '+' & '.join(vals)+r'\\');baseline.append(row)
    table.append(r'\bottomrule\end{tabular}')
    (OUT/'presentation-baselines.tex').write_text('\n'.join(table)+'\n')
    coeff=max(r['relative_coefficient_error'] for r in results)*100
    exponent=int(np.ceil(np.log10(coeff)))
    (OUT/'presentation-answer-macros.tex').write_text(r'\newcommand{\RecoveredCoefficientBound}{10^{'+str(exponent)+'}'+r'\%}'+'\n')
    output=dict(dataset='smooth',n=256,rank=64,selector='fps',selection_seed=0,regularization=lam,
                one_shot=dict(relative_residual=one_res,relative_coefficient_error=float(np.linalg.norm(approx-ref)/np.linalg.norm(ref))),
                instrumented_solves=results,baseline_summary=baseline,
                baseline_aggregation='Minimum of median complete time over the three measured counts, separately for each method. Fixed FPS, lambda=1e-5. Rank shown. Direct/CG use two timings.',
                scope='Supplementary traces; extra residual checks are excluded from all timing claims. Instrumented results checked against the original solve_case implementation.',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUT/'presentation-answers.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({r['method']:{k:v for k,v in r.items() if k!='trace'} for r in results},indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
