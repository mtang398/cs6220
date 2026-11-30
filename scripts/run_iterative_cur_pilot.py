"""Faithful IterativeCUR pilot; exact error audits are timed separately."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from nystrom_project.iterative_cur import iterative_cur, relative_frobenius_error

OUT = ROOT / 'results/iterativecur/pilot'
CONFIG = dict(sizes=[256, 512], blocks=[8, 16], tolerances=[1e-2, 1e-4],
              seeds=[0, 1, 2], families=['gap', 'decay', 'kernel_h1', 'kernel_h035'],
              data_seed=6220, threads=1, max_rank=None, wall_time_limit=None)


def matrix(n, family):
    rng = np.random.default_rng(CONFIG['data_seed'] + n)
    if family.startswith('kernel'):
        X = rng.standard_normal((n, 3))
        h = np.median(pdist(X)) * (0.35 if family.endswith('035') else 1.)
        return np.exp(-cdist(X, X, 'sqeuclidean') / (2 * h * h))
    left = linalg.qr(rng.standard_normal((n, n)), mode='economic')[0]
    right = linalg.qr(rng.standard_normal((3*n//2, n)), mode='economic')[0]
    if family == 'gap':
        k = n // 8
        spectrum = np.r_[np.geomspace(1., .1, k), np.full(n-k, 1e-6)]
    else:
        spectrum = np.exp(-np.linspace(0., 12., n))
    return (left * spectrum) @ right.T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'src/nystrom_project/iterative_cur.py'
    manifest = dict(config=CONFIG, solver_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    mp = OUT / 'manifest.json'
    raw = OUT / 'runs.jsonl'
    if mp.exists() and json.loads(mp.read_text()) != manifest and raw.exists() and raw.stat().st_size:
        raise RuntimeError('Existing pilot has a different source/config; preserve it before a new run.')
    mp.write_text(json.dumps(manifest, indent=2) + '\n')
    prior = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    done = {r['key'] for r in prior}
    with threadpool_limits(limits=1):
        for n in CONFIG['sizes']:
            for family in CONFIG['families']:
                A = matrix(n, family)
                digest = hashlib.sha256(A.tobytes()).hexdigest()
                for block in CONFIG['blocks']:
                    for tol in CONFIG['tolerances']:
                        for seed in CONFIG['seeds']:
                            key = f'{family}/{n}/{block}/{tol}/{seed}'
                            if key in done:
                                continue
                            row = dict(key=key, family=family, shape=list(A.shape), block_size=block,
                                       tolerance=tol, seed=seed, matrix_sha256=digest)
                            started = perf_counter()
                            try:
                                result = iterative_cur(A, tol, block, seed=seed)
                                audit = perf_counter()
                                exact = relative_frobenius_error(A, result)
                                audit_seconds = perf_counter() - audit
                                verified = bool(exact <= tol)
                                status = ('verified_tolerance' if verified else
                                          'false_stop' if result.status == 'estimated_tolerance'
                                          else result.status)
                                row.update(status=status, algorithm_status=result.status,
                                           verified=verified, rank=result.rank,
                                           estimate=result.estimated_relative_error, exact_error=exact,
                                           timings=result.timings, audit_seconds=audit_seconds,
                                           verified_total_seconds=result.timings['total_seconds']+audit_seconds,
                                           sketch_rows=result.sketch_rows,
                                           full_matrix_sketch_applications=result.full_matrix_sketch_applications,
                                           history=[asdict(step) for step in result.history])
                            except Exception as exc:
                                row.update(status='exception', exception=repr(exc),
                                           elapsed_seconds=perf_counter()-started, verified=False)
                            with raw.open('a') as stream:
                                stream.write(json.dumps(row, allow_nan=False,
                                                        default=lambda value: value.item()) + '\n')
                            print(key, row['status'], 'rank', row.get('rank'),
                                  'error', row.get('exact_error'), flush=True)
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    summary = dict(scheduled=96, observed=len(rows),
                   verified=sum(r['verified'] for r in rows),
                   statuses={name:sum(r['status']==name for r in rows)
                             for name in sorted({r['status'] for r in rows})},
                   source='results/iterativecur/pilot/runs.jsonl')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
