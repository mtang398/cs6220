"""Run the declared course experiment; append records and safely resume."""
import argparse
import gc
import hashlib
import json
import signal
import sys
import time
import tracemalloc
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve,eigh
from threadpoolctl import threadpool_limits,threadpool_info

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nystrom_project.course_project import gaussian,select,SchurSystem,solve_case
from nystrom_project.preconditioners import LowRankPreconditioner


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def timeout(signum,frame):raise TimeoutError('Per-solve wall limit')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--spectra-only',action='store_true');args=parser.parse_args()
    config_path=ROOT/'configs/course-project.json';cfg=json.loads(config_path.read_text())
    folder=ROOT/'results/course-project';folder.mkdir(exist_ok=True)
    manifest_path=folder/'manifest.json';output=folder/'runs.jsonl'
    source_paths=[Path(__file__),ROOT/'src/nystrom_project/course_project.py',ROOT/'src/nystrom_project/preconditioners.py',config_path]
    sources={str(p.relative_to(ROOT)):digest(p) for p in source_paths}
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text());assert old['sources']==sources,'Changed sources require a new explicitly versioned experiment'
    manifest=dict(status='running',sources=sources,config=cfg,python=platform.python_version(),
                  numpy=np.__version__,scipy=scipy.__version__,blas=threadpool_info(),data={})
    seen=set()
    if output.exists():
        for line in output.read_text().splitlines():seen.add(json.loads(line)['id'])
    started=time.perf_counter();signal.signal(signal.SIGALRM,timeout)
    def save_manifest():
        manifest['command_elapsed_seconds']=time.perf_counter()-started
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    def record(row):
        with output.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        seen.add(row['id'])
    with threadpool_limits(limits=cfg['blas_threads']):
        for dataset,path_name in cfg['datasets'].items():
            path=ROOT/'data/prepared'/path_name
            with np.load(path) as data:
                X,b,bw=data['X_train'],data['y_train'],float(data['bandwidth'])
                Xt,yt,ystd=data['X_test'],data['y_test'],float(data['y_std'])
                case=json.loads(str(data['config']))
            manifest['data'][dataset]=dict(path='data/prepared/'+path_name,sha256=digest(path),n=len(b),n_test=len(yt),features=X.shape[1],bandwidth=bw,preprocessing=case)
            if args.spectra_only:continue
            cross=gaussian(Xt,X,bw)
            for lam in cfg['regularizations']:
                A=gaussian(X,X,bw);A.flat[::len(b)+1]+=lam
                reference=cho_solve(cho_factor(A,lower=True,check_finite=False),b,check_finite=False)
                pred_reference=cross@reference
                reference_residual=float(np.linalg.norm(A@reference-b)/np.linalg.norm(b))
                del A
                specs=[]
                for repeat in range(cfg['repetitions']):
                    base=cfg['baselines'] if repeat==0 else list(reversed(cfg['baselines']))
                    specs.extend((m,'none',0,0,repeat) for m in base)
                combinations=[(s,r,seed) for s in cfg['selectors'] for r in cfg['ranks'] for seed in cfg['selection_seeds']]
                offset=list(cfg['datasets']).index(dataset)*5
                combinations=combinations[offset:]+combinations[:offset]
                for selector,rank,seed in combinations:
                    for repeat in range(cfg['repetitions']):
                        methods=cfg['methods'] if repeat==0 else list(reversed(cfg['methods']))
                        specs.extend((m,selector,rank,seed,repeat) for m in methods)
                for method,selector,rank,seed,repeat in specs:
                    ident=f'{dataset}/{lam:g}/{method}/{selector}/{rank}/{seed}/{repeat}'
                    if ident in seen:continue
                    if time.perf_counter()-started>cfg['campaign_wall_seconds']:
                        manifest['status']='campaign_wall_cap';save_manifest();return
                    gc.collect();run_started=time.perf_counter()
                    signal.setitimer(signal.ITIMER_REAL,cfg['per_solve_wall_seconds'])
                    try:
                        solution,row=solve_case(X,b,bw,lam,method,rank=rank,selector=selector,seed=seed,
                                                rtol=cfg['rtol'],maxiter=cfg['maxiter'])
                        signal.setitimer(signal.ITIMER_REAL,0)
                        prediction=cross@solution
                        row.update(relative_solution_error=float(np.linalg.norm(solution-reference)/np.linalg.norm(reference)),
                                   relative_prediction_difference=float(np.linalg.norm(prediction-pred_reference)/max(np.linalg.norm(pred_reference),1e-300)),
                                   test_rmse=float(np.linalg.norm(prediction-yt)/np.sqrt(len(yt))*ystd),
                                   reference_test_rmse=float(np.linalg.norm(pred_reference-yt)/np.sqrt(len(yt))*ystd),
                                   reference_relative_residual=reference_residual)
                    except (TimeoutError,np.linalg.LinAlgError,MemoryError) as exc:
                        row=dict(status='wall_cap' if isinstance(exc,TimeoutError) else 'numerical_failure',error=str(exc),elapsed_seconds=time.perf_counter()-run_started)
                    finally:signal.setitimer(signal.ITIMER_REAL,0)
                    row.update(id=ident,dataset=dataset,n=len(b),regularization=lam,method=method,selector=selector,rank=rank,selection_seed=seed,repeat=repeat)
                    record(row)
                    if len(seen)%20==0:print('records',len(seen),'elapsed',round(time.perf_counter()-started,1),'last',ident,row['status'],flush=True);save_manifest()
            save_manifest()
        if not args.spectra_only:
            # Peak-array audits are outside timed results and only cover the largest settings.
            path=ROOT/'data/prepared'/cfg['datasets']['smooth']
            with np.load(path) as data:X,b,bw=data['X_train'],data['y_train'],float(data['bandwidth'])
            audits=[]
            for method in ['schur','nystrom','cg','direct']:
                gc.collect();tracemalloc.start()
                try:
                    _,row=solve_case(X,b,bw,1e-5,method,rank=max(cfg['ranks']),selector='rpcholesky',seed=0)
                    _,peak=tracemalloc.get_traced_memory()
                finally:tracemalloc.stop()
                audits.append(dict(method=method,rank=max(cfg['ranks']),traced_peak_bytes=peak,status=row['status'],within_ceiling=peak<=cfg['memory_audit_ceiling_mib']*1024**2))
            assert all(a['within_ceiling'] for a in audits)
            (folder/'memory.json').write_text(json.dumps(audits,indent=2)+'\n')
        # Offline spectral diagnostics on small principal subsets; not included in solver timings.
        spectra=[];dcfg=cfg['spectral_diagnostic']
        for dataset in ['smooth','Concrete','Airfoil']:
            with np.load(ROOT/'data/prepared'/cfg['datasets'][dataset]) as data:
                X=data['X_train'][:dcfg['n']];b=data['y_train'][:dcfg['n']];bw=float(data['bandwidth'])
            K=gaussian(X,X,bw)
            for lam in cfg['regularizations']:
                A=K+lam*np.eye(len(K));eigA=eigh(A,eigvals_only=True)
                for selector in cfg['selectors']:
                    for rank in dcfg['ranks']:
                        I=select(K,rank,selector,dcfg['seed']);op=SchurSystem(K,lam,I)
                        S=op.D+lam*np.eye(len(op.J))-op.B.T@op.core(op.B)
                        eigS=eigh((S+S.T)*.5,eigvals_only=True)
                        P=LowRankPreconditioner.from_sketch(K[:,I],K[np.ix_(I,I)],lam)
                        M=(P.basis*P.eigenvalues)@P.basis.T+lam*np.eye(len(K))
                        eigP=eigh(A,M,eigvals_only=True)
                        _,sr=solve_case(X,b,bw,lam,'schur',rank=rank,selector=selector,seed=dcfg['seed'])
                        _,nr=solve_case(X,b,bw,lam,'nystrom',rank=rank,selector=selector,seed=dcfg['seed'])
                        conditionS=float(eigS[-1]/eigS[0]);conditionA=float(eigA[-1]/eigA[0])
                        assert eigS[0]>=lam*(1-1e-7) and conditionS<=conditionA*(1+1e-7)
                        spectra.append(dict(dataset=dataset,n=len(K),regularization=lam,selector=selector,rank=rank,
                            eigenvalues_A=eigA.tolist(),eigenvalues_S=eigS.tolist(),eigenvalues_preconditioned=eigP.tolist(),
                            kappa_A=conditionA,kappa_S=conditionS,kappa_nystrom=float(eigP[-1]/eigP[0]),
                            schur_iterations=sr['iterations'],nystrom_iterations=nr['iterations'],
                            schur_status=sr['status'],nystrom_status=nr['status']))
        (folder/'spectra.json').write_text(json.dumps(spectra,indent=2)+'\n')
        manifest['sources_unchanged']=all(digest(ROOT/p)==h for p,h in sources.items())
        assert manifest['sources_unchanged'];manifest['status']='complete';save_manifest()
        print('COMPLETE',len(seen),'records',round(time.perf_counter()-started,1),'seconds',flush=True)


if __name__=='__main__':main()
