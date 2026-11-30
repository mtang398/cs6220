"""Isolated candidate-only evaluation paired with frozen conservative-monitor runs.

Runs the same 320 stochastic configurations as the completed stopping study.
Historical baseline timings are retained as historical, not same-session timings.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from nystrom_project.calibrated_cur import calibrated_cur
from nystrom_project.iterative_cur import relative_frobenius_error
from run_iterative_cur_study import make_matrix, clean


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    reference = ROOT / 'results/iterativecur/stopping'
    reference_manifest = json.loads((reference / 'manifest.json').read_text())
    for relative, expected in reference_manifest['sources'].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f'Frozen study source changed: {relative}')
    records = [json.loads(line) for line in (reference/'runs.jsonl').read_text().splitlines()]
    baselines = [r for r in records if r['method'] == 'certified']
    if len(baselines) != 320 or len({r['key'] for r in baselines}) != 320:
        raise RuntimeError('Expected 320 unique completed conservative-monitor configurations')
    if any(r.get('monitor_rows') != 128 or r.get('delta') != .05 or
           r.get('adjusted') is not True or r.get('status') == 'exception' for r in baselines):
        raise RuntimeError('Reference monitor configuration differs or has execution failures')
    out = ROOT / 'results/iterativecur/calibrated-stopping'
    out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT/'src/nystrom_project/calibrated_cur.py',
               *[ROOT/p for p in reference_manifest['sources']]]
    manifest = dict(
        method='chernoff_calibrated', scheduled=320, threads=1, monitor_rows=128,
        delta=.05, horizon='min(A.shape)', threshold='sqrt(q); q-1-log(q)=2log(T/delta)/w',
        validation_seed='10000+seed', max_rank=None, wall_time_limit=None,
        reference_manifest_sha256=digest(reference/'manifest.json'),
        reference_raw_sha256=digest(reference/'runs.jsonl'),
        baseline_timing='Historical stopping-study timings, not same-session reruns.',
        sources={str(p.relative_to(ROOT)):digest(p) for p in sources}, numpy=np.__version__)
    mp = out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise RuntimeError('Candidate configuration or source changed; use a new experiment version')
    mp.write_text(json.dumps(manifest, indent=2)+'\n')
    raw = out/'runs.jsonl'
    prior = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    done = {r['key'] for r in prior}
    matrix_key = None
    with threadpool_limits(limits=1):
        for base in baselines:
            key = base['key'].rsplit('/', 1)[0] + '/chernoff_calibrated'
            if key in done:
                continue
            next_matrix = (base['n'], base['family'], base['data_seed'])
            if matrix_key != next_matrix:
                started = perf_counter()
                A, metadata = make_matrix(*next_matrix, scaling=False)
                generation = perf_counter()-started
                matrix_hash = hashlib.sha256(A.tobytes()).hexdigest()
                matrix_key = next_matrix
            if matrix_hash != base['matrix_sha256']:
                raise RuntimeError('Candidate and reference matrix hashes differ')
            row = {k:base[k] for k in ['family','n','shape','data_seed','seed','repeat',
                                       'block_size','tolerance']}
            row.update(key=key, method='chernoff_calibrated', reference_key=base['key'],
                       matrix_sha256=matrix_hash, matrix_metadata=metadata,
                       generation_seconds=generation, calibration='Chernoff lower-tail bound')
            started = perf_counter()
            try:
                result = calibrated_cur(A, base['tolerance'], base['block_size'],
                                        seed=base['seed'], validation_seed=10000+base['seed'],
                                        monitor_rows=128, delta=.05)
                audit_start = perf_counter()
                error = relative_frobenius_error(A, result)
                audit = perf_counter()-audit_start
                verified = bool(np.isfinite(error) and error <= base['tolerance'])
                accepted = result.status in ('independent_tolerance','zero_matrix')
                row.update(status='verified_tolerance' if verified else
                           'false_stop' if accepted else result.status,
                           verified=verified, algorithm_status=result.status,
                           exact_error=error, estimate=result.estimated_relative_error,
                           rank=result.rank, rows=result.rows.tolist(), columns=result.columns.tolist(),
                           factor_bytes=result.C.nbytes+result.U.nbytes+result.R.nbytes,
                           sketch_rows=result.sketch_rows,
                           full_matrix_sketch_applications=result.full_matrix_sketch_applications,
                           timings=result.timings, validation_seconds=audit,
                           verified_total_seconds=result.timings['total_seconds']+audit,
                           history=[asdict(s) for s in result.history])
                for attr in ['monitor_rows','monitor_error','monitor_history','test_count','delta',
                             'horizon','threshold','threshold_factor','adjusted','validation_seed',
                             'cumulative_seconds']:
                    row[attr] = getattr(result, attr)
            except Exception as exc:
                row.update(status='exception', verified=False, exception=repr(exc),
                           elapsed_seconds=perf_counter()-started)
            with raw.open('a') as stream:
                stream.write(json.dumps(clean(row), allow_nan=False)+'\n')
            print(key, row['status'], row.get('rank'), row.get('exact_error'), flush=True)
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    summary = dict(scheduled=320, observed=len(rows), verified=sum(r['verified'] for r in rows),
                   false_stops=sum(r['status']=='false_stop' for r in rows))
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
