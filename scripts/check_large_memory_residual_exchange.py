"""Matched cached-kernel test of the original residual column exchanges."""
import gc
import hashlib
import json
import signal
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from nystrom_project.numerics import GaussianKernel
from nystrom_project.solvers import solve

LIMIT = 128 * 1024**2
OUT = ROOT / 'results/large-memory-residual-exchange.json'


class CachedKernel(GaussianKernel):
    def __init__(self, X, bandwidth):
        super().__init__(X, bandwidth)
        self.K = self.dense()

    def column(self, j):
        start = time.perf_counter()
        result = self.K[:, j].copy()
        self.stats['column_evaluations'] += 1
        self.stats['column_seconds'] += time.perf_counter() - start
        return result

    def matvec(self, v):
        start = time.perf_counter()
        result = self.K @ v
        self.stats['matvecs'] += 1
        self.stats['matvec_seconds'] += time.perf_counter() - start
        return result


def timeout(signum, frame):
    raise TimeoutError('10-second per-solve wall cap')


def run(X, b, bw, lam, rank, method, schedule=None, audit=False):
    gc.collect()
    if audit:
        tracemalloc.start()
    started = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, 10 if not audit else 30)
    try:
        kernel = CachedKernel(X, bw)
        cache_seconds = time.perf_counter() - started
        result = solve(kernel, b, lam, method=method, rank=rank, seed=0,
                       checkpoint=20, candidate_count=4, rtol=1e-8,
                       maxiter=2000, restart_iterations=schedule)
        elapsed = time.perf_counter() - started
        # Independent literal original-system check, outside benchmark timing.
        rel = float(np.linalg.norm(b - kernel.K @ result.solution - lam * result.solution)
                    / np.linalg.norm(b))
        row = dict(result.metrics, total_seconds=elapsed,
                   solver_seconds=result.metrics['total_seconds'],
                   kernel_setup_seconds=cache_seconds,
                   independent_relative_residual=rel,
                   cached_kernel_bytes=kernel.K.nbytes,
                   status='converged' if result.metrics['converged'] and rel <= 1e-8 else 'not_converged',
                   events=result.events, history=result.history)
    except TimeoutError as exc:
        row = dict(status='wall_cap', reason=str(exc), elapsed_seconds=time.perf_counter()-started)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if audit:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
    if audit:
        row.update(traced_peak_bytes=peak, within_ceiling=peak <= LIMIT)
        assert peak <= LIMIT
    return row


def main():
    assert not OUT.exists(), 'Preserve existing experiment output'
    signal.signal(signal.SIGALRM, timeout)
    paths = {'smooth': 'synthetic-n2560-smooth-s0-lambda0.001.npz',
             'mixed': 'synthetic-n2560-mixed-s0-lambda0.001.npz',
             'Concrete': 'concrete-observed-s0-lambda1e-05.npz',
             'Airfoil': 'airfoil-observed-s0-lambda1e-05.npz'}
    sources = [Path(__file__), ROOT/'src/nystrom_project/numerics.py', ROOT/'src/nystrom_project/solvers.py']
    record = dict(status='running', protocol=dict(
        memory_ceiling_bytes=LIMIT, ranks=[16,64,128], regularizations=[1e-3,1e-5],
        seed=0, repeats=2, checkpoint=20, candidates=4, rtol=1e-8, maxiter=2000,
        blas_threads=1, timing='Independent full K construction and all solver setup/updates/verification included.',
        controls='Identical RPCholesky initialization; matched_restart replays adaptive accepted-update iterations.',
        order='repeat0 adaptive/fixed/matched; repeat1 matched/fixed/adaptive using repeat0 schedule.',
        memory='128MiB algorithm-array ceiling; separate largest n/rank audits; not process RSS.',
        scope='Original residual-exchange rule only; cached kernel and larger column capacities; exploratory.'),
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        data_hashes={}, validation={}, audits=[], runs=[])
    started = time.perf_counter()
    def save():
        record['elapsed_wall_seconds'] = time.perf_counter()-started
        temp = OUT.with_suffix('.tmp')
        temp.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')
        temp.replace(OUT)
    with threadpool_limits(limits=1):
        # One new-interface validation: same kernel columns/actions and solver output.
        rng = np.random.default_rng(7)
        X = rng.normal(size=(48,3)); b=rng.normal(size=48)
        streamed=GaussianKernel(X,1.2); cached=CachedKernel(X,1.2)
        action_error=float(np.linalg.norm(streamed.matvec(b)-cached.matvec(b)))
        assert action_error < 1e-12
        assert np.array_equal(streamed.column(7),cached.column(7))
        a=solve(streamed,b,.01,method='residual_exchange',rank=8,checkpoint=5,candidate_count=2)
        c=solve(cached,b,.01,method='residual_exchange',rank=8,checkpoint=5,candidate_count=2)
        assert a.metrics['accepted_iterations']==c.metrics['accepted_iterations']
        assert np.allclose(a.solution,c.solution,rtol=1e-10,atol=1e-10)
        record['validation']=dict(action_error=action_error, streamed_cached_solution_agree=True)
        for dataset, filename in paths.items():
            path=ROOT/'data/prepared'/filename
            record['data_hashes'][filename]=hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as data:
                X,b,bw=data['X_train'],data['y_train'],float(data['bandwidth'])
            for lam in [1e-3,1e-5]:
                for rank in [16,64,128]:
                    schedule=None; initial=None
                    for repeat in range(2):
                        order=['residual_exchange','fixed','matched_restart'] if repeat==0 else ['matched_restart','fixed','residual_exchange']
                        for method in order:
                            if method=='matched_restart' and schedule is None:
                                row=dict(status='unavailable_schedule')
                            else:
                                row=run(X,b,bw,lam,rank,method,schedule)
                            if 'initial_indices' in row:
                                if initial is None: initial=row['initial_indices']
                                assert initial==row['initial_indices']
                            if method=='residual_exchange' and 'accepted_iterations' in row:
                                if schedule is None: schedule=row['accepted_iterations']
                                else: assert schedule==row['accepted_iterations']
                            row.update(dataset=dataset,n=len(b),regularization=lam,rank=rank,method=method,repeat=repeat)
                            record['runs'].append(row);save()
                            print(dataset,lam,rank,repeat,method,row['status'],row.get('iterations'),round(row.get('total_seconds',row.get('elapsed_seconds',0)),4),flush=True)
            if dataset=='smooth':
                for method in ['fixed','residual_exchange']:
                    row=run(X,b,bw,1e-5,128,method,audit=True)
                    record['audits'].append(dict(dataset=dataset,method=method,rank=128,run=row));save()
        record['sources_unchanged']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in record['sources'].items())
        assert record['sources_unchanged']
        record['status']='complete';save()


if __name__=='__main__':
    main()
