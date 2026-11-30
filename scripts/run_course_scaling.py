"""Isolated, resumable scaling study using the unchanged course solvers."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, hashlib, json, platform, resource, multiprocessing, sys, time, traceback
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial.distance import pdist
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits, threadpool_info
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nystrom_project.course_project import solve_case, gaussian
OUT=ROOT/'results/course-project/scaling'
CFG=ROOT/'configs/course-project-scaling.json'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def worker(job):
    cfg=json.loads(CFG.read_text())
    cap=cfg['memory_limit_gib']*1024**3
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    with np.load(OUT/'inputs.npz') as data:
        X=data['X'][:job['n']];b=data['y'][:job['n']];bw=float(data['bandwidth'])*job['bandwidth_multiplier']
    np.seterr(divide='raise',invalid='raise',over='raise')
    with threadpool_limits(limits=cfg['blas_threads']):
        x,row=solve_case(X,b,bw,job['n']*job['mu'],job['method'],rank=job['rank'],selector=cfg['selector'],seed=cfg['selection_seed'],rtol=cfg['rtol'],maxiter=cfg['maxiter'] if cfg['maxiter'] is not None else sys.maxsize)
        # Independently recompute original residual in row blocks, outside solver timing.
        r=np.empty(len(b))
        for start in range(0,len(b),512):
            end=min(start+512,len(b))
            r[start:end]=b[start:end]-gaussian(X[start:end],X,bw)@x-job['n']*job['mu']*x[start:end]
        row['independent_relative_residual']=float(np.linalg.norm(r)/np.linalg.norm(b))
        if row['status']=='converged' and row['independent_relative_residual']>cfg['rtol']:
            row['status']='independent_residual_failure'
        np.save(OUT/'solutions'/f"{job['id']}.npy",x)
        row['worker_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        row['bandwidth']=bw
        save(OUT/'worker-result.json',row)
def jobs(cfg):
    result=[]
    # Finish all sizes under the primary contract before the weak-regularization sensitivity.
    settings=[(n,'primary',cfg['normalized_regularization']) for n in cfg['sizes']]
    settings += [(n,'weak',cfg['weak_normalized_regularization']) for n in cfg['weak_sizes']]
    for n,regime,mu in settings:
        for case,multiplier in cfg['bandwidth_multipliers'].items():
            ranks=sorted(set(cfg['fixed_counts']+[int(n*cfg['fraction_count'])])) if regime=='primary' else cfg.get('weak_counts',[512])
            specs=[('direct',0),('cg',0)]+[(method,m) for m in ranks for method in ['schur','nystrom']]
            for repeat in range(cfg['repetitions']):
                for method,rank in (specs if repeat==0 else list(reversed(specs))):
                    result.append(dict(id=f'{case}-{regime}-n{n}-{method}-m{rank}-r{repeat}',n=n,case=case,regime=regime,mu=mu,bandwidth_multiplier=multiplier,method=method,rank=rank,repeat=repeat))
    return result
def child_worker(job):
    try:
        worker(job)
    except Exception:
        save(OUT/'worker-result.json',dict(status='worker_failure',error=traceback.format_exc()))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');args=parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker));return
    OUT.mkdir(exist_ok=True);(OUT/'solutions').mkdir(exist_ok=True)
    cfg=json.loads(CFG.read_text());source_paths=[CFG,Path(__file__),ROOT/'src/nystrom_project/course_project.py',ROOT/'src/nystrom_project/preconditioners.py']
    sources={str(p.relative_to(ROOT)):digest(p) for p in source_paths}
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text());assert manifest['sources']==sources,'Source mismatch; preserve existing experiment'
    else:
        manifest=dict(status='running',sources=sources,config=cfg,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,blas=threadpool_info(),elapsed_seconds=0)
    start=time.perf_counter();prior=manifest['elapsed_seconds']
    if not (OUT/'inputs.npz').exists():
        rng=np.random.default_rng(cfg['data_seed']);X=rng.standard_normal((max(cfg['sizes']),cfg['dimension']))
        y=np.sin(X[:,0])+.5*np.cos(2*X[:,1])+.1*X[:,2]+.1*rng.standard_normal(len(X))
        bw=float(np.median(pdist(X[:1024])))
        np.savez(OUT/'inputs.npz',X=X,y=y,bandwidth=bw)
        diagnostics=[]
        with threadpool_limits(limits=1):
            for case,mult in cfg['bandwidth_multipliers'].items():
                vals=eigh(gaussian(X[:1024],X[:1024],bw*mult)/1024,eigvals_only=True)
                vals=np.maximum(vals,0)
                diagnostics.append(dict(case=case,n=1024,bandwidth=bw*mult,eigenvalues_normalized=vals.tolist(),effective_dimension=float(np.sum(vals/(vals+cfg['normalized_regularization'])))))
        save(OUT/'spectra.json',diagnostics)
    manifest['input_sha256']=digest(OUT/'inputs.npz')
    schedule=jobs(cfg);save(OUT/'schedule.json',schedule)
    records=OUT/'runs.jsonl';seen={json.loads(line)['id'] for line in records.read_text().splitlines()} if records.exists() else set()
    manifest['scheduled']=len(schedule)
    for job in schedule:
        if job['id'] in seen:continue
        elapsed=prior+time.perf_counter()-start
        manifest.update(status='running',active_job=job['id'],elapsed_seconds=elapsed,completed=len(seen));save(manifest_path,manifest)
        job_start=time.perf_counter();row={}
        result_path=OUT/'worker-result.json'
        result_path.unlink(missing_ok=True)
        process=multiprocessing.get_context('fork').Process(target=child_worker,args=(job,))
        process.start();process.join(cfg['per_solve_wall_seconds'])
        if process.is_alive():
            process.terminate();process.join(5)
            if process.is_alive():process.kill();process.join()
            row=dict(status='wall_cap',limit_seconds=cfg['per_solve_wall_seconds'])
        elif result_path.exists():row=json.loads(result_path.read_text())
        else:row=dict(status='worker_failure',returncode=process.exitcode,error='Worker exited without a result')
        row.update(job);row['worker_wall_seconds']=time.perf_counter()-job_start
        with records.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        seen.add(job['id'])
        print(f"{len(seen)}/{len(schedule)} {job['id']} {row['status']} total={row.get('total_seconds',float('nan')):.3f}s it={row.get('iterations','?')} wall={row['worker_wall_seconds']:.1f}s",flush=True)
    else:manifest['status']='complete'
    manifest.update(elapsed_seconds=prior+time.perf_counter()-start,completed=len(seen),active_job=None,sources_unchanged=all(digest(ROOT/p)==h for p,h in sources.items()))
    save(manifest_path,manifest)
    print(manifest['status'],manifest['completed'],round(manifest['elapsed_seconds'],1),flush=True)
if __name__=='__main__':main()
