"""Audit the completed three-matrix component CUR comparison without running MATLAB.

Usage: python scripts/analyze_component_formal.py [formal_root] [--output FILE]
Requires all four new five-call cases to finish. Reuses only the original c-67
(10 calls/method) and Bayer01 rank500 (5 calls/method) baseline batches; pilot
candidate/G7 calls are never pooled. Writes one JSON summary after all audits.
Executed files are archived under each raw/ directory. Missing build trees
automatically use these archives; --archive-only forces this portable mode.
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

from analyze_iterativecur_fixed_rank_comparison import (
    ROOT, COMMIT, METHODS, checked_bytes, index_vector, label, read_json,
    require, sha,
)

SOURCE_HASH = '1fcd802a34522fb34320c4f97a34b95b27ab78fe67496f4972d4961523cc17b3'
DEFAULT = ROOT / 'results/iterativecur/formal-comparison'
TASKS = {
    'c-67': ('c67-component-five', None, ROOT / 'results/iterativecur/paper/c67', 10, .01, 0),
    'g7jac200': ('g7jac200-500-component-five', 'g7jac200-500-baselines-five', None, 5, 3e-7, 2),
    'bayer01': ('bayer01-500-component-five', None,
                ROOT / 'results/iterativecur/paper/bayer01-fixed-rank/rank-500', 5, 2e-7, 2),
}
ARCHIVE_ONLY = False
UPSTREAM = ROOT / 'literature/IterativeCUR_code'
FIELDS = ('time', 'n_cols', 'n_rows', 'left_accuracy', 'right_accuracy', 'overall_accuracy')


def provenance(path):
    return {'path': label(path), 'sha256': sha(path.read_bytes())}


def completion_gate(directory, modern):
    state_path = directory / 'execution-state.json'
    require(state_path.is_file(), f'Case has not been prepared: {directory}')
    state = read_json(state_path)
    require(state.get('status') == 'completed' and state.get('exit_code') == 0,
            f'Case is incomplete: {directory} ({state.get("status")})')
    require(state.get('wall_time_limit') is None, f'Unexpected wall-time limit: {directory}')
    if modern:
        results = read_json(directory / 'results.json')
        require(results.get('tables_complete') is True, f'Result tables incomplete: {directory}')


def open_case(directory, calls, candidate=False, modern=True):
    manifest_path = directory / 'preparation-manifest.json'
    manifest = read_json(manifest_path)
    require(manifest.get('upstream_commit') == COMMIT, f'Wrong author commit: {directory}')
    config = manifest['configuration']
    require(config['runs_per_method'] == calls, f'Wrong call count in manifest: {directory}')
    case = {'directory': directory, 'manifest': manifest, 'archive_plan': [],
            'provenance': {'manifest': provenance(manifest_path),
                           'execution_state': provenance(directory / 'execution-state.json')}}
    archive_path = directory / 'raw/archive-manifest.json'
    case['archive_index'] = read_json(archive_path) if archive_path.exists() else {
        'schema_version': 1, 'files': {}}
    verify_portable_sources(case)
    if modern:
        case['runner'] = read_json(directory / 'results.json')
        case['provenance']['runner_results'] = provenance(directory / 'results.json')
    if candidate:
        require(manifest.get('candidate_sha256') == SOURCE_HASH,
                f'Unexpected component constructor version: {directory}')
        require(Path(manifest['candidate_source']).name == 'component_core_cur.m',
                f'Unexpected candidate: {directory}')
        gate_path = ROOT / manifest['validation_prerequisite']
        gate = read_json(gate_path)
        require(gate.get('status') == 'passed' and
                gate.get('source_sha256', {}).get('component_core_cur.m') == SOURCE_HASH,
                f'Constructor validation gate differs: {directory}')
        case['provenance']['constructor_validation'] = provenance(gate_path)
    if not candidate:
        log = archived_file(case, 'log', directory / 'build/author/src/execution.log', 'execution.log')
        case['provenance']['execution_log'] = provenance(log)
    case['calls'] = calls
    return case


def archived_file(case, key, original, relative, expected=None):
    """Preserve verified executed bytes; archive-only mode never reads builds."""
    target = case['directory'] / 'raw' / relative
    index = case['archive_index']['files']
    if not ARCHIVE_ONLY and original.is_file():
        data = original.read_bytes()
        if expected:
            require(sha(data) == expected, f'Executed file checksum differs: {original}')
        if target.exists():
            require(target.read_bytes() == data, f'Archive differs from execution: {target}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        record = {'archive': relative, 'sha256': sha(data), 'size_bytes': len(data),
                  'executed_origin': label(original)}
        if key in index:
            require(index[key] == record, f'Archive provenance changed: {key}')
        else:
            index[key] = record
    require(key in index, f'Missing executed-file archive record: {key}')
    record = index[key]
    require(record['archive'] == relative, f'Archive path mismatch: {key}')
    data = checked_bytes(target, record['sha256'])
    require(len(data) == record['size_bytes'], f'Archive size differs: {target}')
    if expected:
        require(sha(data) == expected, f'Archived checksum differs: {target}')
    return target


def verify_portable_sources(case):
    manifest, directory = case['manifest'], case['directory']
    prepared = directory / 'build/author'
    sources = []
    for entry in manifest['copies']:
        name = entry['path']
        original = checked_bytes(UPSTREAM / name, entry['upstream_sha256'])
        transform = entry.get('transformation')
        if transform:
            require(transform['operation'] == 'Move unchanged contiguous local-function block to end of script',
                    f'Unexpected author transformation: {name}')
            a, b = transform['start_byte'], transform['end_byte_exclusive']
            block = original[a:b]
            require(sha(block) == transform['block_sha256'], f'Relocated block changed: {name}')
            original = original[:a] + original[b:] + b'\n' + block
        require(sha(original) == entry['working_sha256'], f'Transformed source differs: {name}')
        path = archived_file(case, 'author/' + name, prepared / name,
                             'executed-source/author/' + name, entry['working_sha256'])
        sources.append({'path': name, 'upstream_sha256': entry['upstream_sha256'],
                        'prepared_sha256': entry['working_sha256'], 'transformation': transform,
                        'executed_archive': provenance(path)})
    dataset = manifest['dataset']
    dataset_path = UPSTREAM / dataset['path']
    data = checked_bytes(dataset_path, dataset['sha256'])
    require(hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            == dataset['git_blob_sha1'], 'Dataset Git blob differs')
    if not ARCHIVE_ONLY and (prepared / dataset['path']).is_file():
        checked_bytes(prepared / dataset['path'], dataset['sha256'])
    problem = loadmat(dataset_path, simplify_cells=True)['Problem']
    require(list(problem['A'].shape) == dataset['shape'] and problem['A'].nnz == dataset['nnz'],
            'Pinned dataset dimensions/nonzeros differ')
    config = manifest['configuration']
    require(config['shape'] == dataset['shape'] and config['nnz'] == dataset['nnz'],
            'Dataset/configuration differs')
    expected = manifest['driver_sha256']
    if not ARCHIVE_ONLY and prepared.is_dir():
        drivers = [f for f in (prepared / 'src').glob('*.m') if f.is_file() and sha(f.read_bytes()) == expected]
        require(len(drivers) == 1, f'Expected one executed driver: {directory}')
        driver = drivers[0]
    else:
        record = case['archive_index']['files'].get('driver')
        require(record is not None, f'Missing driver archive: {directory}')
        driver = prepared / 'src' / Path(record['archive']).name
    archived_driver = archived_file(case, 'driver', driver,
                                   'executed-source/' + driver.name, expected)
    case['provenance'].update(author_sources=sources, dataset=dataset,
        dataset_verified_at=provenance(dataset_path),
        executed_driver=provenance(archived_driver),
        source_verification='archived execution bytes checked against pinned upstream and transformations')
    if 'candidate_source' in manifest:
        entries = [{'path': manifest['candidate_source'], 'sha256': manifest['candidate_sha256']}]
        entries += manifest.get('extra_sources', [])
        case['provenance']['candidate_sources'] = []
        for entry in entries:
            name = Path(entry['path']).name
            path = archived_file(case, 'candidate/' + name, prepared / 'src' / name,
                                 'executed-source/' + name, entry['sha256'])
            case['provenance']['candidate_sources'].append({**entry, 'executed_archive': provenance(path)})


def save_archive_index(case):
    path = case['directory'] / 'raw/archive-manifest.json'
    contents = json.dumps(case['archive_index'], indent=2) + '\n'
    if ARCHIVE_ONLY:
        require(read_json(path) == case['archive_index'], f'Archive-only audit would change index: {path}')
    else:
        path.write_text(contents, encoding='utf-8')
    case['provenance']['executed_file_archive'] = provenance(path)


def common_settings(baseline, candidate, matrix, epsilon, maxit):
    a, b = baseline['manifest']['configuration'], candidate['manifest']['configuration']
    keys = ('paper', 'section', 'matrix', 'shape', 'nnz', 'tolerance', 'block_size',
            'maxit_parameter', 'threads', 'rng_seed', 'rng_algorithm',
            'oversampling_rows', 'wall_time_limit')
    for key in keys:
        require(key in a and key in b and a[key] == b[key], f'{matrix}: config mismatch {key}')
    require(a['matrix'] == matrix and a['tolerance'] == epsilon and
            a['maxit_parameter'] == maxit and a['block_size'] == 250 and
            a['threads'] == 8 and a['rng_seed'] == 3 and a['rng_algorithm'] == 'twister'
            and a['oversampling_rows'] == 0 and a['wall_time_limit'] is None,
            f'{matrix}: unexpected experimental settings')
    if maxit:
        require(a['requested_rank'] == b['requested_rank'] == 500,
                f'{matrix}: unexpected requested rank')
    require(baseline['manifest']['dataset'] == candidate['manifest']['dataset'],
            f'{matrix}: dataset provenance mismatch')
    hashes = lambda case: {x['path']: x['prepared_sha256'] for x in case['provenance']['author_sources']}
    require(hashes(baseline) == hashes(candidate), f'{matrix}: author-source mismatch')
    result = {key: a[key] for key in keys}
    result['requested_rank'] = 500 if maxit else None
    result['effective_max_blocks'] = maxit or min(a['shape']) // (3 * a['block_size'])
    return result


def read_table(case, filename, tag=None):
    path = case['directory'] / 'raw' / filename
    raw = path.read_bytes()
    reader = csv.DictReader(raw.decode('utf-8-sig').splitlines())
    require(set(('sample',) + FIELDS) <= set(reader.fieldnames or []), f'Missing CSV fields: {path}')
    records = list(reader)
    require(len(records) == case['calls'], f'Wrong number of completed calls: {path}')
    samples = [int(row['sample']) for row in records]
    require(sorted(samples) == list(range(1, case['calls'] + 1)), f'Duplicate/missing calls: {path}')
    if 'runner' in case:
        tables = [x for x in case['runner']['tables'] if x['file'] == filename]
        require(len(tables) == 1 and tables[0]['sha256'] == sha(raw)
                and tables[0]['rows'] == records, f'Runner/CSV mismatch: {path}')
    else:
        # Earlier baseline batches predate results.json; compare their archived
        # raw table with the completed original author output instead.
        archived_file(case, 'result/' + filename,
                      case['directory'] / 'build/author/src/csvs' / filename, filename, sha(raw))
    c = case['manifest']['configuration']
    cap = (c['maxit_parameter'] or min(c['shape']) // (3 * c['block_size'])) * c['block_size']
    trials = []
    for row in sorted(records, key=lambda x: int(x['sample'])):
        values = {key: float(row[key]) for key in FIELDS}
        require(all(math.isfinite(v) and v >= 0 for v in values.values()) and values['time'] > 0,
                f'Invalid measurements: {path}')
        require(values['n_rows'] == values['n_cols'] and values['n_cols'].is_integer()
                and 0 < values['n_cols'] <= cap, f'Invalid selected count: {path}')
        if c['maxit_parameter']:
            require(values['n_cols'] == 500, f'Unexpected fixed-rank count: {path}')
        if tag:
            require(row['method'] == tag and row['mat_label'] == c['matrix'] and
                    float(row['threshold']) == c['tolerance'], f'Incorrect CSV method/setting: {path}')
        target = values['overall_accuracy'] <= c['tolerance']
        if 'target_met' in row:
            require(row['target_met'].lower() in ('0', '1', 'false', 'true') and
                    (row['target_met'].lower() in ('1', 'true')) == target,
                    f'Incorrect target flag: {path}')
        trial = {'sample': int(row['sample']), **values, 'actual_target_met': target}
        if 'total_trial_seconds' in row:
            elapsed = float(row['total_trial_seconds'])
            require(math.isfinite(elapsed) and elapsed >= values['time'], f'Invalid elapsed time: {path}')
            trial['total_trial_seconds'] = elapsed
        trials.append(trial)
    statistics = {key: {'min': min(r[key] for r in trials), 'median': median(r[key] for r in trials),
                        'max': max(r[key] for r in trials)} for key in FIELDS}
    return {'calls': len(trials), 'statistics': statistics, 'runs': trials,
            'actual_targets_met': sum(r['actual_target_met'] for r in trials),
            'csv': provenance(path)}


def certificate_audit(case, method, config):
    src = case['directory'] / 'build/author/src'
    audits, first_indices = [], None
    for trial in method['runs']:
        name = f'candidate-certificate-{trial["sample"]:02d}.mat'
        path = archived_file(case, 'certificate/' + name, src / name, name)
        info = loadmat(path, simplify_cells=True)['info']
        require(bool(info['core_valid']) and not info['failed_update'], f'Invalid component output: {path}')
        require(info['block_size'] == info['component_capacity'] == 250 and
                info['max_blocks'] == config['effective_max_blocks'] and
                info['relative_tolerance'] == config['tolerance'], f'Certificate settings differ: {path}')
        I = index_vector(info['selected_rows'], config['shape'][0], str(path))
        J = index_vector(info['selected_columns'], config['shape'][1], str(path))
        count = int(info['count'])
        require(len(I) == len(J) == count == trial['n_rows'] == trial['n_cols'], f'Count mismatch: {path}')
        history = info['history']
        history = [history] if isinstance(history, dict) else list(np.asarray(history, dtype=object).reshape(-1))
        require(count == 250 * len(history) and len(history) == info['completed_blocks'], f'Incomplete blocks: {path}')
        oldI = oldJ = np.array([], dtype=np.int64)
        bounds = []
        for step, h in enumerate(history, 1):
            hi = index_vector(h['rows'], config['shape'][0], str(path))
            hj = index_vector(h['columns'], config['shape'][1], str(path))
            require(len(hi) == len(hj) == h['count'] == 250 * step and
                    np.array_equal(hi[:len(oldI)], oldI) and np.array_equal(hj[:len(oldJ)], oldJ),
                    f'Non-nested or non-250 update: {path}')
            oldI, oldJ = hi, hj
            bounds.append({'count': int(h['count']), 'relative_bound': float(h['relative_bound'])})
        require(np.array_equal(I, oldI) and np.array_equal(J, oldJ), f'Last block differs: {path}')
        sizes = np.asarray(info['component_sizes'], dtype=int).reshape(-1)
        require(np.all((sizes > 0) & (sizes <= 250)) and sizes.sum() == count, f'Invalid components: {path}')
        reached = bool(info['reached_target'])
        bound = float(info['relative_error_bound'])
        require(math.isfinite(bound) and bound >= 0 and reached == (bound <= config['tolerance']),
                f'Invalid stopping certificate: {path}')
        require(trial['overall_accuracy'] <= bound + 100 * np.finfo(float).eps * max(1, bound),
                f'Actual error exceeds numerical certificate: {path}')
        if not config['maxit_parameter']:
            require(reached and trial['actual_target_met'], f'Adaptive target not attained: {path}')
        if first_indices is None:
            first_indices = (I, J)
        require(np.array_equal(I, first_indices[0]) and np.array_equal(J, first_indices[1]),
                f'Deterministic constructor returned different indices: {path}')
        audits.append({'sample': trial['sample'], 'certificate': provenance(path),
                       'count': count, 'component_count': len(sizes), 'largest_component': int(sizes.max()),
                       'capacity_rejections': int(info['rejected_component_capacity']),
                       'relative_error_bound': bound, 'certificate_target_met': reached,
                       'actual_target_met': trial['actual_target_met'], 'nested_250_updates': True,
                       'history': bounds})
    runtime_path = archived_file(case, 'runtime', src / 'candidate-run-time.mat', 'candidate-run-time.mat')
    log_path = archived_file(case, 'log', src / 'candidate-execution.log', 'candidate-execution.log')
    seconds = float(loadmat(runtime_path, simplify_cells=True)['run_seconds'])
    require(math.isfinite(seconds) and seconds >= sum(r['time'] for r in method['runs']), 'Invalid full run time')
    method.update(certificate_audits=audits, identical_selected_indices=True,
                  total_run_seconds_including_evaluation=seconds,
                  runtime=provenance(runtime_path), log=provenance(log_path))


def main():
    global ARCHIVE_ONLY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal_root', nargs='?', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--archive-only', action='store_true',
                        help='Verify only portable archives and pinned inputs; never read build trees')
    args = parser.parse_args()
    ARCHIVE_ONLY = args.archive_only
    root = args.formal_root.resolve()
    # Gate every case before loading datasets, reading partial tables, or writing.
    for _, (candidate, baseline, old, _, _, _) in TASKS.items():
        completion_gate(root / candidate, True)
        completion_gate(root / baseline if baseline else old, baseline is not None)
    output = {'schema_version': 1, 'comparison': 'component CUR formal three-benchmark comparison',
              'metric': 'complete construction seconds and actual relative Frobenius error',
              'candidate_sha256': SOURCE_HASH, 'pilot_calls_included': False,
              'repetitions': 'Timing repetitions; deterministic candidate, not five independent random seeds.',
              'analyzer': provenance(Path(__file__)), 'audit_helper': provenance(Path(__file__).with_name('analyze_iterativecur_fixed_rank_comparison.py')),
              'matrices': {}}
    for matrix, (candidate_id, baseline_id, old, calls, eps, maxit) in TASKS.items():
        baseline = open_case(root / baseline_id if baseline_id else old, calls, modern=baseline_id is not None)
        candidate = open_case(root / candidate_id, 5, candidate=True)
        config = common_settings(baseline, candidate, matrix, eps, maxit)
        methods = {}
        for name, (prefix, tag) in METHODS.items():
            filename = f'{prefix}_{matrix}_{config["shape"][0]}_250_0_{maxit}.csv'
            methods[name] = read_table(baseline, filename, tag)
        first = methods['SVDSketch']['runs'][0]['n_cols']
        require(all(x['n_cols'] == first for x in methods['s-LUPP']['runs']), f'{matrix}: s-LUPP rank rule differs')
        methods['Component CUR'] = read_table(candidate, 'candidate-result.csv')
        certificate_audit(candidate, methods['Component CUR'], config)
        save_archive_index(baseline)
        save_archive_index(candidate)
        ref, ours = methods['IterativeCUR']['statistics'], methods['Component CUR']['statistics']
        output['matrices'][matrix] = {'configuration': config, 'methods': methods,
            'iterativecur_median_time_ratio': ref['time']['median'] / ours['time']['median'],
            'relative_error_change_vs_iterativecur_median': ours['overall_accuracy']['median'] / ref['overall_accuracy']['median'] - 1,
            'baseline_provenance': baseline['provenance'], 'candidate_provenance': candidate['provenance']}
    destination = (args.output or root / 'component-formal-summary.json').resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(destination)
    print(label(destination))


if __name__ == '__main__':
    main()
