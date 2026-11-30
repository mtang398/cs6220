"""Aggregate the initial call and nine unchanged-constructor repetitions."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import shutil

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / 'results/iterativecur/single-seed/coverage-projection-launch2/c67-coverage-projection-single'
MORE = ROOT / 'results/iterativecur/repeats/coverage-projection/c67-coverage-projection-nine'
OUT = ROOT / 'results/iterativecur/coverage-comparison.json'
BASE = ROOT / 'results/iterativecur/paper/c67-comparison.json'


def verified_rows(run, expected):
    state = json.loads((run / 'execution-state.json').read_text())
    if state['status'] != 'completed':
        raise RuntimeError(f'{run.name}: {state["status"]}; final summary requires completion')
    path = run / 'raw/candidate-result.csv'
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == expected
    assert [int(r['sample']) for r in rows] == list(range(1, expected + 1))
    return rows, path


first, first_csv = verified_rows(FIRST, 1)
more, more_csv = verified_rows(MORE, 9)
manifests = [json.loads((r / 'preparation-manifest.json').read_text()) for r in (FIRST, MORE)]
assert manifests[0]['candidate_sha256'] == manifests[1]['candidate_sha256']
for key in ('matrix', 'tolerance', 'block_size', 'threads', 'maxit'):
    assert manifests[0][key] == manifests[1][key]
assert manifests[0]['dataset']['sha256'] == manifests[1]['dataset']['sha256']
# Preserve the evidence outside the disposable author build tree.
archive_names = [f'candidate-certificate-{i:02d}.mat' for i in range(1, 10)]
archive_names += ['candidate-execution.log', 'candidate-run-time.mat',
                  'coverage_projection_cur.m', 'validate_coverage_projection_cur.m',
                  'run_coverage_projection_nine.m']
for name in archive_names:
    archived = MORE / 'raw' / name
    source = MORE / 'build/author/src' / name
    if not archived.exists():
        shutil.copyfile(source, archived)
    elif source.exists() and archived.read_bytes() != source.read_bytes():
        raise RuntimeError(f'Archived evidence differs: {name}')
certs = [FIRST / 'raw/candidate-certificate.mat']
certs += [MORE / f'raw/candidate-certificate-{i:02d}.mat' for i in range(1, 10)]
reference = None
for path in certs:
    info = loadmat(path, simplify_cells=True)['info']
    indices = (np.asarray(info['selected_rows']), np.asarray(info['selected_columns']))
    if reference is None:
        reference = indices
    assert all(np.array_equal(x, y) for x, y in zip(reference, indices))
    previous = (np.array([], dtype=int), np.array([], dtype=int))
    for k, block in enumerate(info['history'], 1):
        current = (np.asarray(block['rows']), np.asarray(block['columns']))
        assert all(len(x) == 250*k and len(np.unique(x)) == len(x) for x in current)
        assert all(np.array_equal(x[:len(y)], y) for x, y in zip(current, previous))
        previous = current
    assert info['reached_target'] and info['relative_error_bound'] <= .01

rows = first + more
for i, row in enumerate(rows, 1):
    row['aggregate_call'] = i
    row['source_batch'] = 'initial' if i == 1 else 'additional_nine'


def summary(key):
    values = [float(r[key]) for r in rows]
    return {'median': statistics.median(values), 'minimum': min(values),
            'maximum': max(values), 'mean': statistics.mean(values)}


candidate = {key: summary(key) for key in ('time', 'overall_accuracy', 'n_cols', 'n_rows', 'total_trial_seconds')}
candidate.update(calls=10, targets_met=sum(float(r['overall_accuracy']) <= .01 for r in rows),
                 total_trial_seconds_sum=sum(float(r['total_trial_seconds']) for r in rows),
                 nested_blocks_verified=True, identical_indices=True, trials=rows)
baseline = json.loads(BASE.read_text())
result = {'experiment': 'Published c-67 task; ten calls per method', 'tolerance': .01,
          'block_size': 250, 'candidate': candidate,
          'baselines': {name: baseline['methods'][name]
                        for name in ('SVDSketch', 's-LUPP', 'IterativeCUR')},
          'constructor_sha256': manifests[0]['candidate_sha256'],
          'sampling': 'One initial call plus nine additional calls of the same deterministic constructor; no random-seed variance for candidate.',
          'timing': 'All construction operations inside unchanged author timer; original error evaluation outside.',
          'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in [first_csv, more_csv, BASE, *certs]}}
ref = baseline['methods']['IterativeCUR']
result['construction_median_ratio'] = ref['time']['median'] / candidate['time']['median']
result['attained_error_median_ratio'] = candidate['overall_accuracy']['median'] / ref['overall_accuracy']['median']
OUT.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ('construction_median_ratio', 'attained_error_median_ratio')}, indent=2))
print(json.dumps({k: candidate[k] for k in ('time', 'overall_accuracy', 'targets_met', 'total_trial_seconds_sum')}, indent=2))
