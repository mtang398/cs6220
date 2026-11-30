"""Audit and plot the larger-size study without pooling original measurements."""
import csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/course-project/scaling'
COLORS={'schur':'#007F78','nystrom':'#C56B28','direct':'#172B3A','cg':'#78649D'}
LABELS={'schur':'Schur-CG','nystrom':'Nyström-PCG','direct':'Direct Cholesky','cg':'CG'}
BANDWIDTH={'broad': r'$h=h_0$', 'narrow': r'$h=0.35h_0$'}
BANDWIDTH_RATIO={'broad':'1','narrow':'0.35'}
MARKERS={'schur':'o','nystrom':'s','direct':'D','cg':'^'}
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def export(fig,name):
    for suffix in ['pdf','png']: fig.savefig(OUT/f'{name}.{suffix}',dpi=180,facecolor='white')
    plt.close(fig)
def main():
    cfg=json.loads((ROOT/'configs/course-project-scaling.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text())
    assert manifest['status']=='complete','Complete the declared scaling schedule before building deliverables'
    rows=[json.loads(line) for line in (OUT/'runs.jsonl').read_text().splitlines()]
    assert len({r['id'] for r in rows})==len(rows)
    expected=json.loads((OUT/'schedule.json').read_text());assert {r['id'] for r in rows}=={r['id'] for r in expected}
    assert manifest['input_sha256']==hashlib.sha256((OUT/'inputs.npz').read_bytes()).hexdigest()
    for p,h in manifest['sources'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
    lookup={r['id']:r for r in rows};comparisons=[]
    for r in rows:
        planned=next(job for job in expected if job['id']==r['id'])
        assert all(r[key]==value for key,value in planned.items())
        if 'true_relative_residual' not in r:continue
        assert np.isclose(r['setup_seconds']+r['solve_seconds'],r['total_seconds'])
        if r['method'] in ['schur','nystrom']:assert r['selected_count']==r['rank']
        if r['status']=='converged':
            assert r['true_relative_residual']<=cfg['rtol'] and r['independent_relative_residual']<=cfg['rtol']
        if r['method'] in ['schur','nystrom']:
            other=r['id'].replace('-'+r['method']+'-', '-'+('nystrom' if r['method']=='schur' else 'schur')+'-')
            if other in lookup and 'selected_indices_sha256' in lookup[other]:
                assert r['selected_indices_sha256']==lookup[other]['selected_indices_sha256']
        refid=f"{r['case']}-{r['regime']}-n{r['n']}-direct-m0-r{r['repeat']}"
        if refid in lookup and lookup[refid]['status']=='converged':
            ref=np.load(OUT/'solutions'/f'{refid}.npy');x=np.load(OUT/'solutions'/f"{r['id']}.npy")
            comparisons.append(dict(id=r['id'],status=r['status'],relative_coefficient_error=float(np.linalg.norm(x-ref)/np.linalg.norm(ref))))
    grouped=defaultdict(list)
    for r in rows: grouped[(r['case'],r['regime'],r['n'],r['method'],r['rank'])].append(r)
    summaries=[];groups={}
    for key,rs in grouped.items():
        case,regime,n,method,rank=key;good=[r for r in rs if r['status']=='converged']
        s=dict(case=case,regime=regime,n=n,method=method,rank=rank,repeats=len(rs),converged=len(good),statuses=dict(Counter(r['status'] for r in rs)),complete=len(rs)==cfg['repetitions'] and len(good)==len(rs))
        if good:
            for field in ['total_seconds','setup_seconds','solve_seconds','kernel_seconds','selection_seconds','factor_seconds','iterations','worker_peak_rss_mib']:
                values=[r[field] for r in good];s[field]=float(np.mean(values));s[field+'_min']=float(min(values));s[field+'_max']=float(max(values))
        summaries.append(s);groups[key]=s
    best=[]
    for case in cfg['bandwidth_multipliers']:
        for regime in ['primary','weak']:
            sizes=cfg['sizes'] if regime=='primary' else cfg['weak_sizes']
            for n in sizes:
                row=dict(case=case,regime=regime,n=n)
                for method in LABELS:
                    options=[s for s in summaries if s['case']==case and s['regime']==regime and s['n']==n and s['method']==method and s['complete']]
                    row[method]=min(options,key=lambda s:s['total_seconds']) if options else None
                if row['direct']:
                    for method in ['schur','nystrom']:
                        row[method+'_speedup']=row['direct']['total_seconds']/row[method]['total_seconds'] if row[method] else None
                best.append(row)
    bandwidth_matches=[]
    for r in rows:
        if r['case']=='broad' and r['method']=='schur' and 'selected_indices_sha256' in r:
            other=lookup.get(r['id'].replace('broad-','narrow-',1))
            if other and 'selected_indices_sha256' in other:
                bandwidth_matches.append(r['selected_indices_sha256']==other['selected_indices_sha256'])
    summary=dict(status=manifest['status'],scheduled=len(expected),observed=len(rows),statuses=dict(Counter(r['status'] for r in rows)),groups=summaries,best=best,coefficient_checks=comparisons,aggregation=cfg['aggregation'],sources_unchanged=True,max_independent_residual=max((r['independent_relative_residual'] for r in rows if r['status']=='converged'),default=None),max_coefficient_error_converged=max((r['relative_coefficient_error'] for r in comparisons if r['status']=='converged'),default=None))
    summary['bandwidth_selection_matches']={'matched':sum(bandwidth_matches),'total':len(bandwidth_matches)}
    summary['effective_dimensions']={}
    for diagnostic in json.loads((OUT/'spectra.json').read_text()):
        eig=np.array(diagnostic['eigenvalues_normalized'])
        summary['effective_dimensions'][diagnostic['case']]={regime:float(np.sum(eig/(eig+cfg[key]))) for regime,key in [('primary','normalized_regularization'),('weak','weak_normalized_regularization')]}
    write('summary.json',summary)
    fields=['case','regime','n','method','rank','repeats','converged','complete','total_seconds','total_seconds_min','total_seconds_max','setup_seconds','solve_seconds','iterations','worker_peak_rss_mib']
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(summaries)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#172B3A','text.color':'#172B3A','axes.titleweight':'bold','pdf.fonttype':42})
    for mode in ['fixed','best']:
        fig,axs=plt.subplots(1,2,figsize=(12.4,3.9),sharey=True,layout='constrained')
        for ax,case in zip(axs,cfg['bandwidth_multipliers']):
            for method in LABELS:
                ss=[]
                for n in cfg['sizes']:
                    if mode=='fixed':s=groups.get((case,'primary',n,method,512 if method in ['schur','nystrom'] else 0))
                    else:s=next(r for r in best if r['case']==case and r['regime']=='primary' and r['n']==n)[method]
                    ss.append(s)
                y=np.array([s['total_seconds'] if s and s['complete'] else np.nan for s in ss]);lo=np.array([s['total_seconds_min'] if s and s['complete'] else np.nan for s in ss]);hi=np.array([s['total_seconds_max'] if s and s['complete'] else np.nan for s in ss])
                ax.errorbar(cfg['sizes'],y,yerr=[y-lo,hi-y],color=COLORS[method],marker=MARKERS[method],label=LABELS[method],capsize=3,lw=2)
                missing=[n for n,s in zip(cfg['sizes'],ss) if s and not s['complete']]
                if missing: ax.text(.02,.98-.065*list(LABELS).index(method),f"{LABELS[method]} incomplete: "+','.join(str(n) for n in missing),transform=ax.transAxes,va='top',color=COLORS[method],fontsize=8)
            ax.set(xscale='log',yscale='log',xlabel='Number of training samples n',ylabel='Total runtime (s)',title=BANDWIDTH[case])
            ax.set_xticks(cfg['sizes'],[f'{n:,}' for n in cfg['sizes']],rotation=25);ax.grid(alpha=.2)
        fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=13)
        fig.suptitle('Fixed number of selected columns: m = 512' if mode=='fixed' else 'Lowest mean runtime over the tested column counts',fontsize=16)
        export(fig,f'scaling-{mode}')
    fig,axs=plt.subplots(1,2,figsize=(12.4,3.9),sharey=True,layout='constrained')
    for ax,case in zip(axs,cfg['bandwidth_multipliers']):
        n=max(cfg['sizes']);ranks=sorted(set(cfg['fixed_counts']+[int(n*cfg['fraction_count'])]))
        for method in ['schur','nystrom']:
            ss=[groups.get((case,'primary',n,method,m)) for m in ranks]
            y=[s['total_seconds'] if s and s['complete'] else np.nan for s in ss]
            lo=[s['total_seconds_min'] if s and s['complete'] else np.nan for s in ss]
            hi=[s['total_seconds_max'] if s and s['complete'] else np.nan for s in ss]
            ax.errorbar(ranks,y,yerr=[np.array(y)-lo,np.array(hi)-y],color=COLORS[method],marker=MARKERS[method],label=LABELS[method],lw=2,capsize=4)
            for m,s in zip(ranks,ss):
                if s and s['complete']:ax.annotate(f"{s['iterations']:.0f} it.",(m,s['total_seconds']),xytext=((3,-18) if case=='narrow' and method=='schur' and m==ranks[0] else (-5,-18) if case=='broad' and method=='nystrom' and m==ranks[-1] else (-5,7) if m==ranks[-1] else (3,7)),ha='right' if m==ranks[-1] else 'left',textcoords='offset points',fontsize=12)
                elif s:ax.text(m,.97,f'{m}: incomplete',transform=ax.get_xaxis_transform(),ha='center',fontsize=8,color=COLORS[method])
        direct=groups.get((case,'primary',n,'direct',0))
        if direct and direct['complete']:ax.axhline(direct['total_seconds'],color=COLORS['direct'],ls='--',label='Direct Cholesky')
        ax.set(xscale='log',yscale='log',xlabel='Number of selected columns m',ylabel='Total runtime (s)',title=BANDWIDTH[case]+f', n = {n:,}')
        ax.set_xticks(ranks,[str(m) for m in ranks]);ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator());ax.grid(alpha=.2)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=13);export(fig,'scaling-ranks')
    fig,axs=plt.subplots(1,2,figsize=(12.4,3.9),sharey=True,layout='constrained')
    for ax,case in zip(axs,cfg['bandwidth_multipliers']):
        n=max(cfg['sizes']);ranks=sorted(set(cfg['fixed_counts']+[int(n*cfg['fraction_count'])]))
        ranks=[512,int(n*cfg['fraction_count'])]
        specs=[(method,m) for method in ['schur','nystrom'] for m in ranks]
        for i,(method,m) in enumerate(specs):
            s=groups.get((case,'primary',n,method,m))
            if s and s['complete']:
                ax.bar(i,s['setup_seconds'],color=COLORS[method],label=LABELS[method]+' setup' if m==ranks[0] else None)
                ax.bar(i,s['solve_seconds'],bottom=s['setup_seconds'],color=COLORS[method],alpha=.3,hatch='//',edgecolor=COLORS[method])
            elif s:ax.text(i,0,'incomplete',rotation=90,ha='center',va='bottom',fontsize=9)
        direct=groups.get((case,'primary',n,'direct',0))
        if direct and direct['complete']:ax.axhline(direct['total_seconds'],color=COLORS['direct'],ls='--',label='Direct total')
        ax.set_xticks(range(len(specs)),[('Schur' if m=='schur' else 'Nys')+'\n'+str(rank) for m,rank in specs],fontsize=10)
        ax.set(ylabel='Total runtime (s)',title=BANDWIDTH[case]);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('n = 16,384: solid = setup; hatched = solve + verification',fontsize=15);export(fig,'scaling-cost')
    spectra=json.loads((OUT/'spectra.json').read_text());fig,ax=plt.subplots(figsize=(11,3.7),layout='constrained')
    for s,color in zip(spectra,['#007F78','#C56B28']):
        eig=np.array(s['eigenvalues_normalized'])[::-1];ax.semilogy(np.arange(1,len(eig)+1),np.maximum(eig,1e-17),color=color,lw=2,label=BANDWIDTH[s['case']])
    ax.axhline(cfg['normalized_regularization'],color='#172B3A',ls='--',label='Regularization μ')
    ax.set(xlabel='Eigenvalue index',ylabel='Eigenvalue of K / n',title='Different spectra on the same 1,024-point subset',ylim=(1e-10,1));ax.legend(fontsize=15);ax.grid(alpha=.2);export(fig,'scaling-spectra')
    # Data-derived compact table: primary largest size, every solver, best measured count.
    lines=['\\begin{tabular}{llrrr}\\toprule','$h/h_0$ & Solver & $m$ & Time (s) & Direct / time\\\\\\midrule']
    for case in cfg['bandwidth_multipliers']:
        row=next(r for r in best if r['case']==case and r['regime']=='primary' and r['n']==max(cfg['sizes']))
        for method in ['direct','cg','schur','nystrom']:
            s=row[method];label=LABELS[method].replace('Nyström',r'Nystr\"om')
            if s:lines.append(f"{BANDWIDTH_RATIO[case]} & {label} & {s['rank'] or '--'} & {s['total_seconds']:.2f} & {row['direct']['total_seconds']/s['total_seconds']:.2f}$\\times$\\\\")
            else:lines.append(f'{BANDWIDTH_RATIO[case]} & {label} & -- & incomplete & --\\\\')
        lines.append('\\midrule')
    lines[-1]='\\bottomrule';lines.append('\\end{tabular}')
    (OUT/'scaling-table.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{tabular}{llrrrr}\toprule',r'$h/h_0$ & Solver & $\mu$: s & $\mu/100$: s & $\mu$: it. & $\mu/100$: it.\\\midrule']
    for case in cfg['bandwidth_multipliers']:
        for method in ['direct','cg','schur','nystrom']:
            paired=[groups.get((case,regime,8192,method,512 if method in ['schur','nystrom'] else 0)) for regime in ['primary','weak']]
            times=[f"{g['total_seconds']:.2f}" if g and g['complete'] else 'NC' for g in paired]
            iterations=[f"{g['iterations']:.0f}" if g and g['complete'] else '--' for g in paired]
            label=LABELS[method].replace('Nyström',r'Nystr\"om')
            lines.append(f"{BANDWIDTH_RATIO[case]} & {label} & "+' & '.join(times+iterations)+r'\\')
        lines.append(r'\midrule')
    lines[-1]=r'\bottomrule';lines.append(r'\end{tabular}')
    (OUT/'scaling-regularization.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{tabular}{llrrr}\toprule',r'$h/h_0$ & Solver & $m=512$: s & $m=1024$: s & Direct: s\\\midrule']
    for case in cfg['bandwidth_multipliers']:
        direct=groups.get((case,'weak',8192,'direct',0))
        for method in ['schur','nystrom']:
            paired=[groups.get((case,'weak',8192,method,m)) for m in [512,1024]]
            values=[f"{g['total_seconds']:.2f}" if g and g['complete'] else 'NC' for g in paired]
            ref=f"{direct['total_seconds']:.2f}" if direct and direct['complete'] else 'NC'
            label=LABELS[method].replace('Nyström',r'Nystr\"om')
            lines.append(f"{BANDWIDTH_RATIO[case]} & {label} & "+' & '.join(values+[ref])+r'\\')
        lines.append(r'\midrule')
    lines[-1]=r'\bottomrule';lines.append(r'\end{tabular}')
    (OUT/'scaling-weak-counts.tex').write_text('\n'.join(lines)+'\n')
    # Canonical macro values are derived from completed groups only.
    if manifest['status']=='complete':
        macros=[]
        for case in cfg['bandwidth_multipliers']:
            row=next(r for r in best if r['case']==case and r['regime']=='primary' and r['n']==max(cfg['sizes']))
            for method in ['direct','schur','nystrom']:
                result=row[method]
                if not result:continue
                stem=case.capitalize()+method.capitalize()
                macros.append('\\newcommand{\\'+stem+'Time}{'+f"{result['total_seconds']:.2f}"+'}')
                macros.append('\\newcommand{\\'+stem+'Count}{'+str(result['rank'])+'}')
                if method!='direct':macros.append('\\newcommand{\\'+stem+'Speedup}{'+f"{row[method+'_speedup']:.2f}"+'}')
        macros.append('\\newcommand{\\ScalingRunCount}{'+str(len(rows))+'}')
        (OUT/'scaling-values.tex').write_text('\n'.join(macros)+'\n')
        def sci(value):
            mantissa,exponent=f'{value:.2e}'.split('e')
            return f'{mantissa}\\times10^{{{int(exponent)}}}'
        def group(case,n,method,m,regime='primary'):
            return groups[(case,regime,n,method,m)]
        nys = r'Nystr\"om'
        paragraphs=[]
        paragraphs.append(f"The scaling schedule contains {len(rows)} completed attempts; {summary['statuses'].get('converged',0)} meet the original-system accuracy target. The largest independent relative residual among accepted solves is ${sci(summary['max_independent_residual'])}$, and the largest relative coefficient discrepancy against direct Cholesky is ${sci(summary['max_coefficient_error_converged'])}$. Original-residual verification is timed; the additional independent accuracy audit is outside the solve timer.")
        peak=max(r.get('worker_peak_rss_mib',0) for r in rows)/1024
        paragraphs.append(f"At the largest size, the dense FP64 kernel alone occupies 2 GiB. The maximum observed whole-worker peak RSS is {peak:.2f} GiB. Both partial methods retain quadratic storage; the gain studied here is complete solution time.")
        small=[r for r in best if r['regime']=='primary' and r['n']==1024]
        if all(r['direct'] and all(not r[m] or r['direct']['total_seconds']<r[m]['total_seconds'] for m in ['cg','schur','nystrom']) for r in small):
            paragraphs.append('Direct Cholesky has the shortest measured mean at $n=1024$ for both kernels. As the matrix grows, the partial methods repay their setup costs. Figure~\\ref{fig:scaling-fixed} holds $m=512$ fixed, so this comparison does not rely on choosing a different count at every size.')
        for case in cfg['bandwidth_multipliers']:
            r=next(r for r in best if r['case']==case and r['regime']=='primary' and r['n']==16384)
            pieces=[f"For the {case} kernel at $n=16,384$, direct Cholesky takes {r['direct']['total_seconds']:.2f} seconds."]
            for method,label in [('schur','Schur-CG'),('nystrom',r'Nystr\"om-PCG')]:
                g=r[method]
                if g:pieces.append(f"{label} takes {g['total_seconds']:.2f} seconds at $m={g['rank']}$, a measured {r[method+'_speedup']:.2f}-fold speedup.")
            pieces.append('These counts minimize mean time over the declared grid.')
            paragraphs.append(' '.join(pieces))
        b0=group('broad',1024,'schur',512);b1=group('broad',16384,'schur',512)
        n0=group('broad',1024,'nystrom',512);n1=group('broad',16384,'nystrom',512)
        paragraphs.append(f"At fixed $m=512$ on the broad kernel, Schur iterations increase from {b0['iterations']:.0f} to {b1['iterations']:.0f}, while {nys} uses {n0['iterations']:.0f} and {n1['iterations']:.0f} iterations at the two endpoints. This difference explains why iteration savings become more valuable as each dense matrix action becomes more expensive. The rank-one example illustrates why the two regularized remainders can differ even with an accurate kernel representation; it is not an iteration-count prediction for these matrices.")
        low=group('narrow',16384,'nystrom',512);high=group('narrow',16384,'nystrom',2048)
        if low['complete'] and high['complete']:
            paragraphs.append(f"For the narrow kernel, increasing the {nys} count from 512 to 2048 reduces iterations from {low['iterations']:.0f} to {high['iterations']:.0f}. Setup changes from {low['setup_seconds']:.2f} to {high['setup_seconds']:.2f} seconds, and complete time changes from {low['total_seconds']:.2f} to {high['total_seconds']:.2f} seconds. The setup/solve decomposition identifies the cost of improving an already useful preconditioner.")
        paragraphs.append('The spectral diagnostic gives effective dimensions of approximately 88 and 418 on the common 1024-point subset for the broad and narrow kernels, respectively. The effective dimension is $\\sum_j\\theta_j/(\\theta_j+\\mu)$ for eigenvalues of $K/n$. '+('The paired bandwidth cases use identical FPS indices.' if all(bandwidth_matches) else 'Selection hashes are recorded for each case.'))
        for case in cfg['bandwidth_multipliers']:
            for method,label in [('schur','Schur-CG'),('nystrom',r'Nystr\"om-PCG')]:
                a=group(case,8192,method,512);b=group(case,8192,method,512,'weak')
                if a['complete'] and b['complete']:
                    paragraphs.append(f"At $n=8192$ and $m=512$ on the {case} kernel, weakening normalized regularization by a factor of 100 changes {label} from {a['iterations']:.0f} to {b['iterations']:.0f} iterations and from {a['total_seconds']:.2f} to {b['total_seconds']:.2f} seconds. This sensitivity holds the selected count fixed.")
        weak_cg=[r for r in rows if r['regime']=='weak' and r['method']=='cg' and r['status']=='converged']
        if weak_cg:
            largest=max(weak_cg,key=lambda r:r['iterations'])
            cg_group=group(largest['case'],largest['n'],'cg',0,'weak')
            paragraphs.append(f"The largest observed FP64 CG count in the weak-regularization comparison is {largest['iterations']} iterations on the {largest['case']} kernel. The mean complete solve takes {cg_group['total_seconds']:.2f} seconds over two timings and reaches the original-system residual target.")
        for case,dimensions in summary['effective_dimensions'].items():
            paragraphs.append(f"On the common spectral subset, weakening regularization changes the {case}-kernel effective dimension from {dimensions['primary']:.0f} to {dimensions['weak']:.0f}. This diagnostic describes the spectrum relative to regularization, rather than a full-size rank guarantee.")
        if 1024 in cfg.get('weak_counts',[]):
            for case in cfg['bandwidth_multipliers']:
                direct=group(case,8192,'direct',0,'weak')
                for method,label in [('schur','Schur-CG'),('nystrom',nys+'-PCG')]:
                    a=group(case,8192,method,512,'weak');b=group(case,8192,method,1024,'weak')
                    if a['complete'] and b['complete']:
                        paragraphs.append(f"At weaker regularization on the {case} kernel, increasing the selected count from 512 to 1024 changes {label} from {a['total_seconds']:.2f} to {b['total_seconds']:.2f} seconds and from {a['iterations']:.0f} to {b['iterations']:.0f} iterations. Direct Cholesky takes {direct['total_seconds']:.2f} seconds on this same system.")
        (OUT/'scaling-findings.tex').write_text('\n\n'.join(paragraphs).replace('broad and narrow kernels', 'kernels with $h=h_0$ and $h=0.35h_0$').replace('broad kernel', 'kernel with $h=h_0$').replace('narrow kernel', 'kernel with $h=0.35h_0$')+'\n')

    print(json.dumps({k:summary[k] for k in ['status','scheduled','observed','statuses','max_independent_residual','max_coefficient_error_converged']},indent=2))
    for r in best:
        print(r['case'],r['regime'],r['n'],{m:(round(r[m]['total_seconds'],3),r[m]['rank']) if r[m] else None for m in LABELS})
if __name__=='__main__':main()
