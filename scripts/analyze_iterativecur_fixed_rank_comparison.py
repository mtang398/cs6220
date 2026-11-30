"""Audit a completed fixed-rank baseline/candidate comparison; never run MATLAB.

Usage: python scripts/analyze_iterativecur_fixed_rank_comparison.py [result_root]
Both tasks must have completed successfully before any evidence is archived.
The initial audit requires the prepared build trees for source verification.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/iterativecur/paper/g7jac200-rank500'
UPSTREAM = ROOT / 'literature/IterativeCUR_code'
COMMIT = '847cdff7eed5968ebd499d14da68bdc2b91cd6de'
METHODS = {'SVDSketch': ('svd', 'svds'),
           's-LUPP': ('curslu', 'LUPP_sketch_cur'),
           'IterativeCUR': ('iterative_curlu', 'LUPP_iterative_cur')}
NUMERIC = ('time', 'n_cols', 'n_rows', 'left_accuracy',
           'right_accuracy', 'overall_accuracy')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def label(path):
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_bytes(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f'Checksum mismatch: {path}')
    return raw


def archive(source, target):
    """Preserve bytes, refusing to overwrite different historical evidence."""
    raw = source.read_bytes()
    if target.exists():
        require(target.read_bytes() == raw, f'Archive differs: {target}')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
    return {'source': label(source), 'archive': label(target),
            'sha256': sha(raw), 'size_bytes': len(raw)}


def completed_case(directory):
    state_path = directory / 'execution-state.json'
    state = read_json(state_path)
    require(state.get('status') == 'completed' and state.get('exit_code') == 0,
            f'{directory}: execution is not successfully completed')
    results_path = directory / 'results.json'
    results = read_json(results_path)
    require(results.get('tables_complete') is True,
            f'{directory}: runner has not validated all result tables')
    manifest_path = directory / 'preparation-manifest.json'
    manifest = read_json(manifest_path)
    require(manifest.get('upstream_commit', manifest.get('author_commit')) == COMMIT,
            f'{directory}: unexpected author commit')
    return {'directory': directory, 'manifest': manifest, 'state': state,
            'results': results, 'provenance': {
                'manifest': {'path': label(manifest_path), 'sha256': sha(manifest_path.read_bytes())},
                'execution_state': {'path': label(state_path), 'sha256': sha(state_path.read_bytes())},
                'runner_results': {'path': label(results_path), 'sha256': sha(results_path.read_bytes())},
            }, 'archive_plan': []}


def verify_sources(case):
    manifest, directory = case['manifest'], case['directory']
    prepared = directory / 'build/author'
    require(prepared.is_dir(), f'{directory}: prepared source tree is required for this audit')
    sources = []
    entries = manifest.get('copies', manifest.get('author_sources'))
    require(bool(entries), f'{directory}: missing source inventory')
    for entry in entries:
        upstream_hash = entry.get('upstream_sha256', entry.get('sha256'))
        working_hash = entry.get('working_sha256', entry.get('sha256'))
        raw = checked_bytes(UPSTREAM / entry['path'], upstream_hash)
        transform = entry.get('transformation')
        if transform:
            require(transform['operation'] == 'Move unchanged contiguous local-function block to end of script',
                    f'Unexpected source transformation: {entry["path"]}')
            a, b = transform['start_byte'], transform['end_byte_exclusive']
            block = raw[a:b]
            require(sha(block) == transform['block_sha256'], 'Relocated function block changed')
            raw = raw[:a] + raw[b:] + b'\n' + block
        require(sha(raw) == working_hash, f'Transformation does not reproduce {entry["path"]}')
        checked_bytes(prepared / entry['path'], working_hash)
        sources.append({'path': entry['path'], 'upstream_sha256': upstream_hash,
                        'prepared_sha256': working_hash, 'transformation': transform})
    dataset = manifest['dataset']
    raw = checked_bytes(prepared / dataset['path'], dataset['sha256'])
    checked_bytes(UPSTREAM / dataset['path'], dataset['sha256'])
    require(hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
            == dataset['git_blob_sha1'], 'Dataset Git blob identity differs')
    problem = loadmat(prepared / dataset['path'], simplify_cells=True)['Problem']
    require(list(problem['A'].shape) == dataset['shape'] and problem['A'].nnz == dataset['nnz'],
            'Dataset dimensions or nonzero count differ')
    config = manifest['configuration']
    require(config['shape'] == dataset['shape'] and config['nnz'] == dataset['nnz'],
            'Configuration/data shape mismatch')
    expected_driver = manifest.get('driver_sha256', manifest.get('wrapper_driver_sha256'))
    drivers = [p for p in (prepared / 'src').glob('*.m') if p.is_file() and sha(p.read_bytes()) == expected_driver]
    require(len(drivers) == 1, f'{directory}: expected one hash-matched driver')
    case['archive_plan'].append((drivers[0], directory / 'raw' / drivers[0].name))
    case['provenance'].update(author_sources=sources, dataset=dataset,
                              prepared_driver={'path': label(drivers[0]), 'sha256': expected_driver})
    if 'candidate_source' in manifest:
        files = [{'path': manifest['candidate_source'], 'sha256': manifest['candidate_sha256']}]
        files += manifest.get('extra_sources', [])
        for entry in files:
            source = prepared / 'src' / Path(entry['path']).name
            checked_bytes(source, entry['sha256'])
            # The prepared frozen copy is authoritative even if development continues.
            case['archive_plan'].append((source, directory / 'raw' / source.name))
        case['provenance']['candidate_sources'] = files


def validate_configuration(baseline, candidate):
    left, right = baseline['manifest']['configuration'], candidate['manifest']['configuration']
    shared = ('paper', 'section', 'matrix', 'shape', 'nnz', 'tolerance', 'block_size',
              'requested_rank', 'maxit_parameter', 'threads', 'rng_seed',
              'rng_algorithm', 'oversampling_rows', 'wall_time_limit')
    for key in shared:
        require(key in left and key in right and left[key] == right[key],
                f'Baseline/candidate configuration differs: {key}')
    require(left['section'] == '5.2' and left['block_size'] == 250,
            'Expected Section 5.2 with blocks of 250')
    require(left['requested_rank'] == left['block_size'] * left['maxit_parameter'],
            'Requested rank does not equal block size times iteration cap')
    require(left['wall_time_limit'] is None, 'Unexpected wall-time limit')
    require(baseline['manifest']['dataset'] == candidate['manifest']['dataset'],
            'Baseline/candidate dataset provenance differs')
    a = {v['path']: v['prepared_sha256'] for v in baseline['provenance']['author_sources']}
    b = {v['path']: v['prepared_sha256'] for v in candidate['provenance']['author_sources']}
    require(a == b, 'Baseline/candidate prepared author sources differ')
    return {key: left[key] for key in shared}


def table(case, filename, method_tag=None):
    directory, config = case['directory'], case['manifest']['configuration']
    records = [x for x in case['results']['tables'] if x['file'] == filename]
    require(len(records) == 1, f'{directory}: missing runner record for {filename}')
    path = directory / 'raw' / filename
    raw = checked_bytes(path, records[0]['sha256'])
    reader = csv.DictReader(raw.decode('utf-8-sig').splitlines())
    require(set(('sample',) + NUMERIC).issubset(reader.fieldnames or []),
            f'{path}: missing required result fields')
    rows = list(reader)
    calls = config.get('runs_per_method', config.get('runs'))
    require(len(rows) == calls and sorted(float(r['sample']) for r in rows) == list(range(1, calls + 1)),
            f'{path}: incomplete or duplicate sample identifiers')
    require(rows == records[0]['rows'], f'{path}: runner row records differ')
    values = {key: [float(row[key]) for row in rows] for key in NUMERIC}
    require(all(math.isfinite(v) and v >= 0 for series in values.values() for v in series),
            f'{path}: invalid numeric measurement')
    for key in ('n_cols', 'n_rows'):
        require(all(v.is_integer() and 0 < v <= config['requested_rank'] for v in values[key]),
                f'{path}: invalid returned count')
    if method_tag:
        require(all(row['method'] == method_tag and row['mat_label'] == config['matrix']
                    and float(row['threshold']) == config['tolerance'] for row in rows),
                f'{path}: method, matrix or threshold mismatch')
    summary = {key: {'minimum': min(series), 'median': median(series), 'maximum': max(series)}
               for key, series in values.items()}
    summary.update(calls=calls, requested_rank=config['requested_rank'], threshold=config['tolerance'],
                   targets_met=sum(v <= config['tolerance'] for v in values['overall_accuracy']),
                   calls_at_requested_count=sum(a == b == config['requested_rank']
                                                for a, b in zip(values['n_cols'], values['n_rows'])),
                   trials=rows, source=label(path), sha256=sha(raw))
    return summary, rows


def index_vector(value, dimension, context):
    vector = np.asarray(value, dtype=float).reshape(-1)
    require(np.all(np.isfinite(vector)) and np.all(vector == np.floor(vector))
            and np.all((vector >= 1) & (vector <= dimension)), f'{context}: invalid indices')
    require(len(np.unique(vector)) == len(vector), f'{context}: duplicate indices')
    return vector.astype(np.int64)


def validate_candidate(case, rows):
    directory, config = case['directory'], case['manifest']['configuration']
    src = directory / 'build/author/src'
    audits = []
    for row in sorted(rows, key=lambda r: int(r['sample'])):
        sample = int(row['sample'])
        path = src / f'candidate-certificate-{sample:02d}.mat'
        info = loadmat(path, simplify_cells=True)['info']
        require(int(info['block_size']) == config['block_size']
                and int(info['max_blocks']) == config['maxit_parameter']
                and float(info['relative_tolerance']) == config['tolerance'],
                f'{path}: constructor settings differ from manifest')
        require(bool(info['core_valid']) and not info['failed_update'], f'{path}: invalid constructor output')
        I = index_vector(info['selected_rows'], config['shape'][0], str(path))
        J = index_vector(info['selected_columns'], config['shape'][1], str(path))
        count = int(info['count'])
        require(len(I) == len(J) == count == int(row['n_cols']) == int(row['n_rows']),
                f'{path}: certificate/CSV size mismatch')
        history = info['history']
        history = [history] if isinstance(history, dict) else list(np.asarray(history, dtype=object).reshape(-1))
        require(len(history) == int(info['completed_blocks']) and count == len(history) * config['block_size'],
                f'{path}: block history/count mismatch')
        previous_I = previous_J = np.array([], dtype=np.int64)
        previous_P = previous_Q = set()
        for step, item in enumerate(history, start=1):
            i = index_vector(item['rows'], config['shape'][0], str(path))
            j = index_vector(item['columns'], config['shape'][1], str(path))
            require(len(i) == len(j) == int(item['count']) == step * config['block_size'],
                    f'{path}: history does not add exactly 250 rows and columns')
            require(np.array_equal(i[:len(previous_I)], previous_I)
                    and np.array_equal(j[:len(previous_J)], previous_J), f'{path}: nonnested selected indices')
            P = set(index_vector(item['cover_rows'], config['shape'][0], str(path)))
            Q = set(index_vector(item['cover_columns'], config['shape'][1], str(path)))
            require(previous_P <= P and previous_Q <= Q and len(P) + len(Q) == step * config['block_size'],
                    f'{path}: invalid nested coverage history')
            previous_I, previous_J, previous_P, previous_Q = i, j, P, Q
        require(np.array_equal(I, previous_I) and np.array_equal(J, previous_J),
                f'{path}: final indices differ from last block')
        reached = bool(info['reached_target'])
        require(count == config['requested_rank'] or reached, f'{path}: early output without certified stopping')
        if reached:
            require(float(info['relative_error_bound']) <= config['tolerance'],
                    f'{path}: reached_target inconsistent with bound')
        actual_met = float(row['overall_accuracy']) <= config['tolerance']
        if 'target_met' in row:
            require(row['target_met'].lower() in ('0', '1', 'false', 'true'), f'{path}: invalid CSV target flag')
            require((row['target_met'].lower() in ('1', 'true')) == actual_met, f'{path}: wrong CSV target flag')
        audits.append({'sample': sample, 'actual_count': count, 'completed_blocks': len(history),
                       'nested_exact_250_additions': True, 'core_valid': True,
                       'valid_output_under_fixed_rank_protocol': True,
                       'requested_count_attained': count == config['requested_rank'],
                       'actual_target_met': actual_met, 'constructor_certificate_passed': reached,
                       'relative_error_bound': float(info['relative_error_bound']),
                       'reason': str(info['reason']), 'certificate_sha256': sha(path.read_bytes())})
        case['archive_plan'].append((path, directory / 'raw' / path.name))
    for name in ('candidate-execution.log', 'candidate-run-time.mat'):
        require((src / name).is_file(), f'Missing candidate evidence: {src / name}')
        case['archive_plan'].append((src / name, directory / 'raw' / name))
    runtime = loadmat(src / 'candidate-run-time.mat', simplify_cells=True)
    seconds = float(runtime['run_seconds'])
    require(math.isfinite(seconds) and seconds >= sum(float(r['time']) for r in rows),
            'Candidate run elapsed time is invalid')
    return audits, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_root', nargs='?', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result_root = args.result_root.resolve()
    directories = sorted(p.parent for p in result_root.glob('*/preparation-manifest.json'))
    require(len(directories) == 2, 'Expected exactly one baseline task and one candidate task')
    # Gate both tasks before reading partial results or writing archives.
    cases = [completed_case(directory) for directory in directories]
    baseline = [case for case in cases if 'candidate_source' not in case['manifest']]
    candidate = [case for case in cases if 'candidate_source' in case['manifest']]
    require(len(baseline) == len(candidate) == 1, 'Cannot identify baseline/candidate tasks')
    baseline, candidate = baseline[0], candidate[0]
    for case in cases:
        verify_sources(case)
    common = validate_configuration(baseline, candidate)
    methods = {}
    for name, (prefix, tag) in METHODS.items():
        filename = (f'{prefix}_{common["matrix"]}_{common["shape"][0]}_'
                    f'{common["block_size"]}_{common["oversampling_rows"]}_{common["maxit_parameter"]}.csv')
        methods[name], _ = table(baseline, filename, tag)
    first_svd_count = int(methods['SVDSketch']['trials'][0]['n_cols'])
    require(all(int(r['n_cols']) == int(r['n_rows']) == first_svd_count
                for r in methods['s-LUPP']['trials']), 's-LUPP count does not follow first SVDSketch output')
    methods['coverage projection CUR'], candidate_rows = table(candidate, 'candidate-result.csv')
    audits, elapsed = validate_candidate(candidate, candidate_rows)
    methods['coverage projection CUR']['certificate_audits'] = audits
    methods['coverage projection CUR']['run_seconds_including_evaluation'] = elapsed
    for case in cases:
        for name in ('launcher.log',):
            source = case['directory'] / name
            require(source.is_file(), f'Missing launcher log: {source}')
            case['archive_plan'].append((source, case['directory'] / 'raw' / name))
        if case is baseline:
            log = case['directory'] / 'build/author/src/execution.log'
            require(log.is_file(), f'Missing author execution log: {log}')
            case['archive_plan'].append((log, case['directory'] / 'raw' / log.name))
    # All validation above is read-only; commit archives only after it succeeds.
    for case in cases:
        case['provenance']['archived_evidence'] = [archive(a, b) for a, b in case['archive_plan']]
    report = {
        'experiment': f'IterativeCUR v2 Section 5.2, {common["matrix"]}, requested rank {common["requested_rank"]}',
        'configuration': common,
        'timing': 'Construction seconds include candidate selection, certificate and core work. Original postconstruction error evaluation is excluded.',
        'fixed_rank_interpretation': 'A valid output at the requested cap need not meet the tolerance. Actual sizes and actual target attainment are reported separately.',
        'comparison': 'Method batches are unpaired. Counts and repetition numbers are measured, not assumed equal.',
        'methods': methods,
        'provenance': {'baseline': baseline['provenance'], 'candidate': candidate['provenance'],
                       'analysis_script_sha256': sha(Path(__file__).read_bytes())},
        'completed_execution': {'baseline': baseline['state'], 'candidate': candidate['state']},
        'complete_comparison': True,
    }
    output = result_root / 'comparison.json'
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(output)
    print(json.dumps({'output': label(output), 'methods': {
        name: {key: value[key] for key in ('calls', 'time', 'overall_accuracy', 'n_cols', 'n_rows', 'targets_met')}
        for name, value in methods.items()}}, indent=2))


if __name__ == '__main__':
    main()
