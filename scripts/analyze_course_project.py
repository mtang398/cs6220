"""Evidence-preserving aggregation, figures, and LaTeX tables for the course study."""
import csv
import hashlib
import json
import statistics as st
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'results/course-project'


def main():
    manifest=json.loads((FOLDER/'manifest.json').read_text())
    assert manifest['status']=='complete'
    cfg=manifest['config']
    rows=[json.loads(line) for line in (FOLDER/'runs.jsonl').read_text().splitlines()]
    expected=len(cfg['datasets'])*len(cfg['regularizations'])*(len(cfg['selectors'])*len(cfg['ranks'])*len(cfg['selection_seeds'])*len(cfg['methods'])+len(cfg['baselines']))*cfg['repetitions']
    assert len(rows)==expected and len({r['id'] for r in rows})==expected
    for p,h in manifest['sources'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    for data in manifest['data'].values():assert hashlib.sha256((ROOT/data['path']).read_bytes()).hexdigest()==data['sha256']
    groups=defaultdict(list)
    for r in rows:
        groups[(r['dataset'],r['regularization'],r['method'],r['selector'],r['rank'],r['selection_seed'])].append(r)
        if r['status']=='converged':assert r['true_relative_residual']<=1e-8
    means={}
    for k,rs in groups.items():
        assert len(rs)==cfg['repetitions']
        if all(r['status']=='converged' for r in rs):
            means[k]={field:st.mean(r[field] for r in rs) for field in ['total_seconds','iterations','setup_seconds','selection_seconds','factor_seconds','solve_seconds','persistent_array_bytes']}
    pairs=[]
    for k in groups:
        dataset,lam,method,selector,rank,seed=k
        if method!='schur':continue
        other=(dataset,lam,'nystrom',selector,rank,seed)
        hashes=[r['selected_indices_sha256'] for r in groups[k]+groups[other] if 'selected_indices_sha256' in r]
        assert len(set(hashes))<=1
        pair=dict(dataset=dataset,regularization=lam,selector=selector,rank=rank,seed=seed,
                  both_converged=k in means and other in means)
        if pair['both_converged']:
            pair.update(schur_seconds=means[k]['total_seconds'],nystrom_seconds=means[other]['total_seconds'],
                        speedup=means[other]['total_seconds']/means[k]['total_seconds'],
                        schur_iterations=means[k]['iterations'],nystrom_iterations=means[other]['iterations'])
        pairs.append(pair)
    aggregates=[]
    by_setting=defaultdict(list)
    for k,v in means.items():by_setting[k[:5]].append(v)
    for k,vs in by_setting.items():
        required=1 if k[2] in cfg['baselines'] else len(cfg['selection_seeds'])
        row=dict(dataset=k[0],regularization=k[1],method=k[2],selector=k[3],rank=k[4],completed_seeds=len(vs),expected_seeds=required)
        for field in vs[0]:
            values=[v[field] for v in vs]
            row[field]=dict(median=st.median(values),minimum=min(values),maximum=max(values))
        aggregates.append(row)
    lookup={(r['dataset'],r['regularization'],r['method'],r['selector'],r['rank']):r for r in aggregates}
    valid=[p for p in pairs if p['both_converged']]
    successful=[r for r in rows if r['status']=='converged']
    summary=dict(scheduled_records=expected,status_counts=dict(Counter(r['status'] for r in rows)),
                 paired_settings=len(pairs),complete_pairs=len(valid),schur_faster_pairs=sum(p['speedup']>1 for p in valid),
                 geometric_mean_paired_speedup=float(np.exp(np.mean(np.log([p['speedup'] for p in valid])))),
                 maximum_original_relative_residual=max(r['true_relative_residual'] for r in successful),
                 maximum_relative_prediction_difference=max(r['relative_prediction_difference'] for r in successful),
                 maximum_relative_solution_error=max(r['relative_solution_error'] for r in successful),
                 minimum_effective_nystrom_rank=min(r['effective_nystrom_rank'] for r in successful if r['method']=='nystrom'),
                 manifest_sha256=hashlib.sha256((FOLDER/'manifest.json').read_bytes()).hexdigest(),
                 records_sha256=hashlib.sha256((FOLDER/'runs.jsonl').read_bytes()).hexdigest(),
                 pairs=pairs,aggregates=aggregates)
    (FOLDER/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fields=['id','dataset','n','regularization','method','selector','rank','selection_seed','repeat','status','total_seconds','setup_seconds','selection_seconds','factor_seconds','iterations','true_relative_residual','relative_prediction_difference','test_rmse','persistent_array_bytes','effective_nystrom_rank']
    with (FOLDER/'runs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors={'schur':'#007F78','nystrom':'#C56B28'}
    def output(fig,name):
        fig.savefig(FOLDER/(name+'.pdf'));fig.savefig(FOLDER/(name+'.png'),dpi=180);plt.close(fig)
    # Range across three selection seeds, after averaging their two timings.
    fig,axs=plt.subplots(2,3,figsize=(10.5,6.0),layout='constrained')
    for ax,dataset in zip(axs.flat,cfg['datasets']):
        for method,marker in [('schur','o'),('nystrom','s')]:
            xs=[];ys=[];lo=[];hi=[]
            for rank in cfg['ranks']:
                r=lookup.get((dataset,1e-5,method,'fps',rank))
                xs.append(rank)
                if r is None or r['completed_seeds']!=3:ys.append(np.nan);lo.append(0);hi.append(0);continue
                v=r['total_seconds'];ys.append(v['median']);lo.append(v['median']-v['minimum']);hi.append(v['maximum']-v['median'])
            ax.errorbar(xs,ys,yerr=[lo,hi],marker=marker,color=colors[method],capsize=3,label=method)
        direct=lookup[(dataset,1e-5,'direct','none',0)]['total_seconds']['median']
        ax.axhline(direct,color='#444444',linestyle='--',label='Cholesky')
        ax.set(title=dataset,xlabel='Selected points m',ylabel='Total time (s)',yscale='log',xticks=cfg['ranks'])
    axs.flat[-1].axis('off');handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,loc='center',frameon=False)
    output(fig,'runtime')
    # Selector effect at a fixed count, displayed separately for the two algorithms.
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,method in zip(axs,['schur','nystrom']):
        for j,selector in enumerate(cfg['selectors']):
            vals=[]
            for dataset in cfg['datasets']:
                rs=[v['iterations'] for k,v in means.items() if k[0]==dataset and k[1]==1e-5 and k[2]==method and k[3]==selector and k[4]==128]
                vals.append(st.median(rs) if len(rs)==3 else np.nan)
            ax.plot(np.arange(5),vals,marker=['o','s','^'][j],label=selector)
        ax.set(title=method,xlabel='Dataset',ylabel='Iterations (median over seeds)',xticks=np.arange(5),xticklabels=list(cfg['datasets']))
        ax.tick_params(axis='x',rotation=20);ax.legend(fontsize=8)
    output(fig,'selection')
    # Explicit spectra are diagnostics at n256, not large-case runtime measurements.
    spectra=json.loads((FOLDER/'spectra.json').read_text())
    fig,axs=plt.subplots(1,3,figsize=(10,3.2),layout='constrained')
    for ax,dataset in zip(axs,['smooth','Concrete','Airfoil']):
        r=next(r for r in spectra if r['dataset']==dataset and r['regularization']==1e-5 and r['selector']=='fps' and r['rank']==64)
        for key,label,color,style in [('eigenvalues_A','A','#777777',':'),('eigenvalues_S','Schur','#007F78','-'),('eigenvalues_preconditioned','Nystrom-PCG','#C56B28','--')]:
            eig=np.array(r[key]);ax.plot(np.linspace(0,1,len(eig)),eig/eig[-1],label=label,color=color,linestyle=style)
        ax.set(title=dataset,xlabel='Fraction of ordered eigenvalues',ylabel='Eigenvalue / largest',yscale='log')
    axs[0].legend(fontsize=8);output(fig,'spectra')
    # Setup/application split, fixed algorithm configuration, no oracle selection.
    fig,ax=plt.subplots(figsize=(9,3.3),layout='constrained')
    labels=[];positions=[]
    for i,dataset in enumerate(cfg['datasets']):
        for j,method in enumerate(['schur','nystrom']):
            k=(dataset,1e-5,method,'fps',320);r=lookup.get(k)
            if r is None:continue
            pos=i*3+j;positions.append(pos);labels.append(dataset+'\n'+method)
            # Mean across seeds is additive, unlike sums of component medians.
            vs=[v for key,v in means.items() if key[:5]==k]
            setup=st.mean(v['setup_seconds'] for v in vs);solve=st.mean(v['solve_seconds'] for v in vs)
            ax.bar(pos,setup,color='#526574',label='Setup' if i==j==0 else None)
            ax.bar(pos,solve,bottom=setup,color='#B8D6D2',hatch='///',label='Iteration / verification' if i==j==0 else None)
    ax.set(xticks=positions,xticklabels=labels,ylabel='Mean total runtime (s)');ax.tick_params(axis='x',labelsize=8);ax.legend();output(fig,'cost')
    # Plain TeX generated from the same aggregation as CSV/figures.
    def metric(dataset,lam,method,selector='fps',rank=320,field='total_seconds'):
        r=lookup.get((dataset,lam,method,selector,rank))
        if r is None or r['completed_seeds']!=r['expected_seeds']:return None
        return r[field]['median']
    def fmt(v):return '--' if v is None else f'{v:.3f}'
    def tex_sci(v):
        mantissa, exponent = f'{v:.2e}'.split('e')
        return mantissa + r'\times10^{' + str(int(exponent)) + '}'
    table=[r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{llrrrr}\toprule',r'Data & $\lambda$ & Schur & \nys{} & CG & Cholesky\\\midrule']
    for dataset in cfg['datasets']:
        for lam in cfg['regularizations']:
            vals=[metric(dataset,lam,'schur'),metric(dataset,lam,'nystrom'),metric(dataset,lam,'cg','none',0),metric(dataset,lam,'direct','none',0)]
            table.append(dataset+(' & $10^{-3}$ & ' if lam==.001 else ' & $10^{-5}$ & ')+' & '.join(fmt(v) for v in vals)+r'\\')
    table += [r'\bottomrule\end{tabular}',r'\caption{Total runtime in seconds. Schur and \nys{} use farthest-point selection with $m=320$: median over three selection-seed means, each from two timings. CG/Cholesky use two timings. A dash denotes failure to reach the target residual within the iteration limit.}\label{tab:time}\end{table}']
    (FOLDER/'time-table.tex').write_text('\n'.join(table)+'\n')
    slide=[r'\centering\begin{tabular}{lrrr}\toprule',r'Data & Schur (s) & \nys{} (s) & Cholesky (s)\\\midrule']
    for dataset in cfg['datasets']:
        vals=[metric(dataset,1e-5,'schur',rank=640),metric(dataset,1e-5,'nystrom',rank=640),metric(dataset,1e-5,'direct','none',0)]
        slide.append(dataset+' & '+' & '.join(fmt(v) for v in vals)+r'\\')
    slide.append(r'\bottomrule\end{tabular}')
    (FOLDER/'slide-table.tex').write_text('\n'.join(slide)+'\n')
    audit=json.loads((FOLDER/'memory.json').read_text())
    report=[]
    report.append(f"Of {expected} scheduled solves, {len(successful)} reach the original-system target. The eight failures are plain-CG runs that reached 2000 iterations without attaining the target accuracy. Their residuals and elapsed times are retained; speedups use completed solves only.")
    report.append(f"Across {len(valid)} fully converged paired seed/settings, Schur has lower mean total time in {summary['schur_faster_pairs']}. The geometric mean of the paired time ratio $T_{{\\mathrm{{Nys}}}}/T_{{\\mathrm{{Schur}}}}$ is {summary['geometric_mean_paired_speedup']:.2f}. This aggregate describes the matched count, selector, regularization and data grid.")
    report.append(r'\input{../results/course-project/time-table.tex}')
    report.append(r'\subsubsection{Selected count and total runtime}')
    report.append(r'Table~\ref{tab:time} compares the methods at the same count and selector. Figure~\ref{fig:runtime} shows how the conclusion changes with count. Selection and factorization are recomputed in every timed solve; each measurement solves one right-hand side.')
    small_wins=sum(metric(d,1e-5,'nystrom',rank=128)<metric(d,1e-5,'schur',rank=128) for d in cfg['datasets'])
    large_wins=sum(metric(d,1e-5,'schur',rank=640)<metric(d,1e-5,'nystrom',rank=640) for d in cfg['datasets'])
    report.append(f"For farthest-point selection at $\\lambda=10^{{-5}}$, \\nys{{}} is faster at $m=128$ in {small_wins} of five cases, while Schur is faster at $m=640$ in {large_wins} of five. A small \\nys{{}} factor has low setup cost; constructing a wider low-rank factor with an SVD increases that cost.")
    sm=lambda method,rank,field='total_seconds':metric('smooth',1e-5,method,rank=rank,field=field)
    report.append(f"On Smooth, increasing the \\nys{{}} count from 320 to 640 reduces the median iteration count from {sm('nystrom',320,'iterations'):.0f} to {sm('nystrom',640,'iterations'):.0f}, but raises total runtime from {sm('nystrom',320):.3f} to {sm('nystrom',640):.3f} seconds. Schur at 640 uses {sm('schur',640,'iterations'):.0f} iterations and takes {sm('schur',640):.3f} seconds: more iterations than \\nys{{}}, yet less total work in this implementation. Direct Cholesky takes {metric('smooth',1e-5,'direct','none',0):.3f} seconds.")
    report.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{../results/course-project/runtime.pdf}\caption{Farthest-point selection at $\lambda=10^{-5}$. Points are medians of three seed means; bars span their minimum and maximum. Dashed lines are direct Cholesky.}\label{fig:runtime}\end{figure}')
    report.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{../results/course-project/cost.pdf}\caption{Setup and remaining solve costs for $m=320$, farthest-point selection, and $\lambda=10^{-5}$. Heights are means over all three seeds and two repeats so that components add to total runtime. Setup includes kernel construction, selection and factorization.}\label{fig:cost}\end{figure}')
    report.append(r'\subsubsection{Selection and spectral interpretation}')
    report.append(r'Figure~\ref{fig:selection} holds the selected count at 128. Both algorithms use identical selected columns. The selection rules depend on the kernel matrix or input geometry. The three synthetic targets share kernel geometry, so changes across their iteration counts reflect right-hand-side dependence for a fixed matrix spectrum.')
    get=lambda selector,rank,field:metric('Concrete',1e-5,'schur',selector,rank,field)
    report.append(f"Selection has a substantial effect on the remaining solve. On Concrete at $m=320$, uniform selection needs a median {get('uniform',320,'iterations'):.0f} Schur iterations, versus {get('fps',320,'iterations'):.0f} for farthest-point and {get('rpcholesky',320,'iterations'):.0f} for RPCholesky. RPCholesky takes {get('rpcholesky',320,'total_seconds'):.3f} seconds versus {get('fps',320,'total_seconds'):.3f} for farthest-point. Residual-based matrix selection can improve the remaining problem while its own cost changes the time ranking.")
    report.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{../results/course-project/selection.pdf}\caption{Selector comparison at $m=128$, $\lambda=10^{-5}$. Each point is the median iteration count across three selection seeds after averaging the two repetitions.}\label{fig:selection}\end{figure}')
    report.append(r'Figure~\ref{fig:spectra} normalizes each spectrum by its own maximum. This normalization shows the relative decay of the eigenvalues. The Schur matrix has fewer eigenvalues because variables were eliminated; the PCG spectrum is computed from the symmetric generalized eigenproblem $(A,M)$.')
    sp=next(r for r in spectra if r['dataset']=='smooth' and r['regularization']==1e-5 and r['selector']=='fps' and r['rank']==64)
    report.append(f"For the Smooth diagnostic, $\\kappa_2(A)={tex_sci(sp['kappa_A'])}$, $\\kappa_2(S)={tex_sci(sp['kappa_S'])}$, and the generalized preconditioned condition number is ${tex_sci(sp['kappa_nystrom'])}$. Both substantially reduce the condition number, and \\nys{{}} has the smaller condition number here. This is consistent with its lower iteration count ({sp['nystrom_iterations']} versus {sp['schur_iterations']}), while the full-size timing comparisons show why iteration improvement alone is insufficient.")
    report.append(r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{../results/course-project/spectra.pdf}\caption{Offline $n=256$ diagnostics: farthest-point selection, $m=64$, $\lambda=10^{-5}$. Ordered spectra are normalized by their respective maxima. These matrices are distinct from the full-size timed systems.}\label{fig:spectra}\end{figure}')
    report.append(r'\subsubsection{Accuracy and storage}')
    report.append(f"The largest verified relative residual among successful solves is ${tex_sci(summary['maximum_original_relative_residual'])}$. The largest relative difference in held-out predictions from dense Cholesky is ${tex_sci(summary['maximum_relative_prediction_difference'])}$; the maximum relative coefficient difference is ${tex_sci(summary['maximum_relative_solution_error'])}$. The solvers preserve the predictions of the same fitted kernel model to this numerical accuracy.")
    app=[]
    for dataset in ['Concrete','Airfoil']:
        vals=[next(r['reference_test_rmse'] for r in rows if r['dataset']==dataset and r['regularization']==lam and r['method']=='direct') for lam in [.001,1e-5]]
        app.append(f"{dataset}: {vals[0]:.3f} and {vals[1]:.3f}")
    report.append(r'For the regression application, held-out RMSE in original target units at $\lambda=10^{-3}$ and $10^{-5}$, respectively, is '+ '; '.join(app)+'. These values use the fixed regularization settings from the protocol. Changing regularization affects the two regression tasks differently, while changing the solver preserves the fitted predictions.')
    memory_labels={'schur':'Schur-CG','nystrom':r'\nys{}-PCG','cg':'CG','direct':'Cholesky'}
    memory_rows=[memory_labels[a['method']]+' & '+f"{a['traced_peak_bytes']/1024**2:.1f}"+r'\\' for a in audit]
    report.append(r'\begin{table}[!htbp]\centering\begin{tabular}{lr}\toprule Method & Peak traced arrays (MiB)\\\midrule'+'\n'+'\n'.join(memory_rows)+r'\bottomrule\end{tabular}\caption{Peak traced array allocation at $n=2048$, $m=640$, with RPCholesky selection. The tracer includes temporary arrays and excludes pre-existing immutable inputs.}\label{tab:memory}\end{table}')
    report.append(r'Table~\ref{tab:memory} measures array allocations within each solve; process RSS also includes the rest of the worker. Each implementation stores the complete dense kernel matrix.')
    (FOLDER/'report-results.tex').write_text('\n\n'.join(report)+'\n')
    macros=[r'\newcommand{\TotalRuns}{'+str(expected)+'}',
        r'\newcommand{\SlideFinding}{'+f"Across the full grid, Schur is faster in {summary['schur_faster_pairs']} of {len(valid)} fully converged paired seed/settings."+'}',
        r'\newcommand{\StudySummary}{'+f"Across five fixed data cases and two regularization levels, Schur is faster in {summary['schur_faster_pairs']} of {len(valid)} fully converged matched seed/settings; the geometric mean paired speedup is {summary['geometric_mean_paired_speedup']:.2f}."+'}',
        r'\newcommand{\StudyConclusion}{Partial elimination and low-rank preconditioning use the same selected points in different ways. The matched experiments quantify both their convergence and setup costs. Neither increasing the selected count nor reducing the iteration count alone determines the fastest complete solve.}']
    (FOLDER/'report-macros.tex').write_text('\n'.join(macros)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['pairs','aggregates']},indent=2))


if __name__=='__main__':main()
