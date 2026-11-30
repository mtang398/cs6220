"""Memory expansion screen: existing streamed Schur and cached exact Schur."""
import gc
import hashlib
import json
import signal
import time
import tracemalloc
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import check_schur_inplace_frontier_v2 as streamed
import check_native_first8_schur as packed
from check_cached_kernel_static_frontier import fps

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nystrom_project.preconditioners import LowRankPreconditioner
OUT=ROOT/'results/schur-memory-expansion.json'


def cached(X,b,bw,lam,method,m):
    start=time.perf_counter(); n=len(b)
    K=cdist(X,X,'sqeuclidean'); K/=bw; K/=bw; K*=-.5; np.exp(K,out=K)
    kernel_seconds=time.perf_counter()-start
    full=lambda v: K@v+lam*v
    normb=np.linalg.norm(b); iterations=0; products=0
    if method=='direct':
        A=np.array(K,order='F'); A.flat[::n+1]+=lam
        L=cholesky(A,lower=True,overwrite_a=True,check_finite=False)
        setup=time.perf_counter()-start
        x=cho_solve((L,True),b,check_finite=False)
        rel=float(np.linalg.norm(b-full(x))/normb)
        return x,dict(status='converged' if rel<=1e-8 else 'accuracy_failure',
            total_seconds=time.perf_counter()-start,setup_seconds=setup,
            true_relative_residual=rel,iterations=0,kernel_setup_seconds=kernel_seconds)
    pre=None
    if method=='schur':
        I=fps(K,m); mask=np.ones(n,dtype=bool);mask[I]=False;J=np.flatnonzero(mask)
        C=np.array(K[np.ix_(I,I)],order='F');C.flat[::m+1]+=lam
        L=cholesky(C,lower=True,overwrite_a=True,check_finite=False);del C
        B=K[np.ix_(I,J)];D=K[np.ix_(J,J)]
        inv=lambda v:cho_solve((L,True),v,check_finite=False)
        action=lambda v:D@v+lam*v-B.T@inv(B@v)
        reduce=lambda r:r[J]-B.T@inv(r[I])
        def lift(r,y):
            z=np.empty(n);z[J]=y;z[I]=inv(r[I]-B@y);return z
        size=len(J)
    else:
        action=full;reduce=lambda r:r;lift=lambda r,y:y;size=n
        if method=='nystrom':
            I=fps(K,m);P=LowRankPreconditioner.from_sketch(K[:,I],K[np.ix_(I,I)],lam)
            pre=LinearOperator((n,n),matvec=P.apply,dtype=np.float64)
    setup=time.perf_counter()-start
    def mv(v):
        nonlocal products
        products+=1;return action(v)
    def callback(x):
        nonlocal iterations
        iterations+=1
    op=LinearOperator((size,size),matvec=mv,dtype=np.float64)
    x=np.zeros(n);r=b.copy();info=None
    for cycle in range(4):
        rhs=reduce(r)
        y,info=cg(op,rhs,rtol=0,atol=.5e-8*normb,maxiter=max(1,2000-iterations),M=pre,callback=callback)
        x+=lift(r,y);r=b-full(x);rel=float(np.linalg.norm(r)/normb)
        if rel<=1e-8 or iterations>=2000:break
    return x,dict(status='converged' if rel<=1e-8 else 'not_converged',
        total_seconds=time.perf_counter()-start,setup_seconds=setup,
        true_relative_residual=rel,iterations=iterations,operator_products=products,
        correction_cycles=cycle,kernel_setup_seconds=kernel_seconds,cg_info=int(info))


def timeout(signum,frame):
    raise TimeoutError('10 second solve wall cap')


def main():
    assert not OUT.exists()
    signal.signal(signal.SIGALRM,timeout)
    raw=packed.RawPointers(ROOT/'results/packed_float_factor.so')
    helper=packed.Helper(ROOT/'results/mixed_column_factor.so')
    sources=[Path(__file__),Path(streamed.__file__),Path(packed.__file__),
             ROOT/'src/nystrom_project/preconditioners.py']
    # Include transitive local numerical modules and native helper identities.
    sources += [Path(mod.__file__) for mod in list(sys.modules.values())
                if getattr(mod,'__file__',None) and str(ROOT) in str(mod.__file__)
                and Path(mod.__file__).suffix=='.py']
    sources += [ROOT/'results/packed_float_factor.so', ROOT/'results/mixed_column_factor.so']
    sources=list(dict.fromkeys(p.resolve() for p in sources if p.resolve().is_relative_to(ROOT)))
    record=dict(status='running',protocol=dict(
        datasets=['smooth','mixed','Concrete','Airfoil'],regularizations=[.001,1e-5],repeats=2,
        seed=0,blas_threads=1,rtol=1e-8,wall_cap_seconds=10,
        streamed='Existing exact FP64 Schur with 1MiB/core320, 4MiB/core640, 16MiB/core1024. Core clamps to n-1.',
        packed='Existing 1MiB uniform600_H2 with original-residual correction, unchanged.',
        cached='128MiB common ceiling. Independently construct K each solve. Exact Schur core320/640/1024, Nyström128, CG, Cholesky.',
        timing='Setup inclusive; reverse method order for second repeat. Separate memory audits.',
        scope='Exploratory, one data seed. Fixed-core cached/streamed implementations use different CG verification schedules; comparisons are complete implementations.'),
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        data_hashes={},validation={},runs=[],audits=[])
    start=time.perf_counter()
    def save():
        record['elapsed_wall_seconds']=time.perf_counter()-start
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');temp.replace(OUT)
    def execute(X,b,bw,lam,spec,audit=False):
        name,budget,m,mode=spec;m=min(m,len(b)-1)
        gc.collect()
        if audit:tracemalloc.start()
        signal.setitimer(signal.ITIMER_REAL,30 if audit else 10)
        try:
            if mode=='stream':
                streamed.LIMIT=budget*1024**2
                _,row=streamed.solve(X,b,bw,m,lam,cpu_cap=25 if audit else 9,maxiter=2000)
            elif mode=='packed':
                streamed.LIMIT=1024**2
                _,row=packed.solve(X,b,bw,lam,'uniform600_H2',helper,raw,cpu_cap=25 if audit else 9)
                row['true_relative_residual']=row['final_original_relative_residual']
                row['iterations']=row['total_inner_iterations']
            else:
                _,row=cached(X,b,bw,lam,mode,m)
        except (TimeoutError,MemoryError,np.linalg.LinAlgError) as exc:
            row=dict(status='resource_or_numerical_failure',error=str(exc))
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            if audit:
                _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        row.update(method=name,budget_mib=budget,core_or_rank=m if mode not in ['plain','direct'] else 0)
        if audit:
            row.update(traced_peak_bytes=peak,within_ceiling=peak<=budget*1024**2)
            assert row['within_ceiling']
        return row
    specs=[('stream320',1,320,'stream'),('packed600',1,600,'packed'),
           ('stream640',4,640,'stream'),('stream1024',16,1024,'stream'),
           ('cached320',128,320,'schur'),('cached640',128,640,'schur'),
           ('cached1024',128,1024,'schur'),('nystrom128',128,128,'nystrom'),
           ('cg',128,0,'plain'),('direct',128,0,'direct')]
    with threadpool_limits(limits=1):
        rng=np.random.default_rng(6220);X=rng.normal(size=(40,3));b=rng.normal(size=40)
        x,row=cached(X,b,1.3,.01,'schur',12)
        K=np.exp(-cdist(X,X,'sqeuclidean')/(2*1.3**2));K.flat[::41]+=.01
        reference=np.linalg.solve(K,b)
        err=float(np.linalg.norm(x-reference)/np.linalg.norm(reference))
        assert err<1e-7 and row['true_relative_residual']<1e-8
        record['validation']=dict(cached_schur_vs_dense_relative_solution_error=err)
        paths={'smooth':'synthetic-n2560-smooth-s0-lambda0.001.npz',
               'mixed':'synthetic-n2560-mixed-s0-lambda0.001.npz',
               'Concrete':'concrete-observed-s0-lambda1e-05.npz',
               'Airfoil':'airfoil-observed-s0-lambda1e-05.npz'}
        for dataset,filename in paths.items():
            path=ROOT/'data/prepared'/filename
            record['data_hashes'][filename]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as data:X,b,bw=data['X_train'],data['y_train'],float(data['bandwidth'])
            for lam in [.001,1e-5]:
                for repeat in range(2):
                    for spec in (specs if repeat==0 else list(reversed(specs))):
                        row=execute(X,b,bw,lam,spec)
                        row.update(dataset=dataset,n=len(b),regularization=lam,repeat=repeat)
                        record['runs'].append(row);save()
                        print(dataset,lam,repeat,spec[0],row['status'],row.get('iterations'),round(row.get('total_seconds',0),4),flush=True)
            if dataset=='smooth':
                # Streamed named-array guards already run on every solve. Audit all cached paths.
                for spec in specs[4:]:
                    row=execute(X,b,bw,1e-5,spec,audit=True)
                    record['audits'].append(row);save()
        record['sources_unchanged']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in record['sources'].items())
        assert record['sources_unchanged'];record['status']='complete';save()


if __name__=='__main__':main()
