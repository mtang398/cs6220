"""Paired, multi-seed CUR studies with explicit post-return error verification."""
import argparse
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
from nystrom_project.iterative_cur_baselines import iterative_cur_fresh, sketched_lu_cur_doubling
from nystrom_project.iterative_cur_validated import iterative_cur_validated

PROFILES = {
    'paired': dict(sizes=[256, 512], blocks=[8, 16], tolerances=[1e-2, 1e-4],
                   seeds=list(range(5)), data_seeds=[6220, 6221], repeats=2,
                   methods=['recycled', 'fresh', 'doubling']),
    'stopping': dict(sizes=[512], blocks=[8, 16], tolerances=[1e-2, 1e-4],
                    seeds=list(range(10)), data_seeds=[6220, 6221], repeats=1,
                    methods=['recycled', 'independent', 'certified']),
    'scaling': dict(sizes=[1024, 2048, 4096, 8192], blocks=[32], tolerances=[1e-3],
                   seeds=[0, 1, 2], data_seeds=[6220], repeats=2,
                   methods=['recycled', 'fresh', 'doubling']),
}
FAMILIES = ['gap', 'decay', 'kernel_h1', 'kernel_h035']


def make_matrix(n, family, data_seed, scaling):
    rng = np.random.default_rng(data_seed + (0 if scaling else n))
    if family.startswith('kernel'):
        # Scaling uses a fixed lengthscale and nested samples.
        points = rng.standard_normal((max(n, 1024) if scaling else n, 3))
        h0 = np.median(pdist(points[:1024] if scaling else points))
        h = h0 * (0.35 if family.endswith('035') else 1.)
        A = np.exp(-cdist(points[:n], points[:n], 'sqeuclidean') / (2*h*h))
        return A, dict(h=float(h), h0=float(h0), dimension=3)
    k = min(512, n) if scaling else n
    left = linalg.qr(rng.standard_normal((n, k)), mode='economic')[0]
    right = linalg.qr(rng.standard_normal((3*n//2, k)), mode='economic')[0]
    if family == 'gap':
        q = k // 8
        spectrum = np.r_[np.geomspace(1., .1, q), np.full(k-q, 1e-6)]
    else:
        spectrum = np.exp(-np.linspace(0., 12., k))
    A = (left * spectrum) @ right.T
    return A, dict(singular_values=spectrum.tolist(), latent_dimension=k)


def clean(value):
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k):clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def run_method(name, A, tol, b, seed):
    if name == 'recycled':
        return iterative_cur(A, tol, b, seed=seed)
    if name == 'fresh':
        return iterative_cur_fresh(A, tol, b, seed=seed)
    if name == 'doubling':
        return sketched_lu_cur_doubling(A, tol, b, seed=seed)
    return iterative_cur_validated(A, tol, b, seed=seed,
                                  validation_seed=10000+seed,
                                  monitor_rows=128 if name == 'certified' else 64,
                                  adjusted=name == 'certified')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=PROFILES, required=True)
    args = parser.parse_args()
    config = dict(PROFILES[args.profile], families=FAMILIES, threads=1,
                  wall_time_limit=None, max_rank=None, profile=args.profile)
    out = ROOT / 'results/iterativecur' / args.profile
    out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), *sorted((ROOT/'src/nystrom_project').glob('iterative_cur*.py'))]
    manifest = dict(config=config, sources={str(p.relative_to(ROOT)):
                    hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    numpy=np.__version__)
    mp = out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise RuntimeError('Source or configuration changed; preserve this study and use a new version.')
    mp.write_text(json.dumps(manifest, indent=2)+'\n')
    raw = out/'runs.jsonl'
    previous = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    done = {r['key'] for r in previous}
    with threadpool_limits(limits=1):
        for n in config['sizes']:
            for data_seed in config['data_seeds']:
                for family in FAMILIES:
                    start = perf_counter()
                    A, metadata = make_matrix(n, family, data_seed, args.profile == 'scaling')
                    generation = perf_counter()-start
                    digest = hashlib.sha256(A.tobytes()).hexdigest()
                    for b in config['blocks']:
                        for tol in config['tolerances']:
                            for seed in config['seeds']:
                                for repeat in range(config['repeats']):
                                    order = config['methods'].copy()
                                    shift = seed % len(order)
                                    order = order[shift:] + order[:shift]
                                    if repeat % 2:
                                        order.reverse()
                                    for name in order:
                                        key = f'{family}/{n}/{data_seed}/{b}/{tol}/{seed}/{repeat}/{name}'
                                        if key in done:
                                            continue
                                        row = dict(key=key, method=name, family=family, n=n,
                                                   shape=list(A.shape), data_seed=data_seed, seed=seed,
                                                   repeat=repeat, block_size=b, tolerance=tol,
                                                   generation_seconds=generation, matrix_sha256=digest,
                                                   matrix_metadata=metadata)
                                        start = perf_counter()
                                        try:
                                            result = run_method(name, A, tol, b, seed)
                                            audit_start = perf_counter()
                                            error = relative_frobenius_error(A, result)
                                            audit = perf_counter()-audit_start
                                            accepted = result.status in ('estimated_tolerance', 'independent_tolerance', 'zero_matrix')
                                            verified = bool(np.isfinite(error) and error <= tol)
                                            status = ('verified_tolerance' if verified else
                                                      'false_stop' if accepted else result.status)
                                            row.update(status=status, algorithm_status=result.status,
                                                       verified=verified, exact_error=error,
                                                       estimate=result.estimated_relative_error,
                                                       rank=result.rank, sketch_rows=result.sketch_rows,
                                                       full_matrix_sketch_applications=result.full_matrix_sketch_applications,
                                                       factor_bytes=result.C.nbytes+result.U.nbytes+result.R.nbytes,
                                                       timings=result.timings, validation_seconds=audit,
                                                       verified_total_seconds=result.timings['total_seconds']+audit,
                                                       history=[asdict(step) for step in result.history])
                                            for attr in ['sketch_widths', 'requested_ranks', 'monitor_rows',
                                                         'test_count', 'horizon', 'delta', 'threshold',
                                                         'threshold_factor', 'monitor_error', 'adjusted']:
                                                if hasattr(result, attr):
                                                    row[attr] = getattr(result, attr)
                                        except Exception as exc:
                                            row.update(status='exception', verified=False,
                                                       exception=repr(exc), elapsed_seconds=perf_counter()-start)
                                        with raw.open('a') as stream:
                                            stream.write(json.dumps(clean(row), allow_nan=False)+'\n')
                                        print(key, row['status'], row.get('rank'), row.get('exact_error'), flush=True)
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    total = (len(config['sizes'])*len(FAMILIES)*len(config['data_seeds'])*len(config['blocks'])
             *len(config['tolerances'])*len(config['seeds'])*config['repeats']*len(config['methods']))
    summary = dict(scheduled=total, observed=len(rows), methods={name:
                   dict(runs=sum(r['method']==name for r in rows),
                        verified=sum(r['method']==name and r['verified'] for r in rows),
                        false_stops=sum(r['method']==name and r['status']=='false_stop' for r in rows))
                   for name in config['methods']})
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
