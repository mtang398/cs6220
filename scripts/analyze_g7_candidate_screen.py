"""Summarize completed candidate screens against the single-call G7 baselines."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.io import loadmat
from scipy import sparse
from analyze_iterativecur_fixed_rank_comparison import (
    ROOT, METHODS, completed_case, verify_sources, validate_configuration,
    table, index_vector, require, archive, sha, label,
)

SCREEN = ROOT / 'results/iterativecur/analysis/g7-candidate-screen'
BASE = ROOT / 'results/iterativecur/paper/g7jac200-rank500/g7jac200-500'
SOURCES = {
    'block_induced_matching_cur.m': 'Induced-matching CUR',
    'component_core_cur.m': 'Component-core CUR',
    'factorized_coverage_cur.m': 'Factorized coverage CUR',
}


def audit_output(case, rows):
    config = case['manifest']['configuration']
    source = Path(case['manifest']['candidate_source']).name
    src = case['directory'] / 'build/author/src'
    audits = []
    dataset = case['manifest']['dataset']
    A = loadmat(case['directory'] / 'build/author' / dataset['path'], simplify_cells=True)['Problem']['A'].tocsc()
    for row in rows:
        path = src / f'candidate-certificate-{int(row["sample"]):02d}.mat'
        info = loadmat(path, simplify_cells=True)['info']
        require(info['block_size'] == config['block_size'] and
                info['max_blocks'] == config['maxit_parameter'] and
                info['relative_tolerance'] == config['tolerance'], 'Constructor configuration mismatch')
        I = index_vector(info['selected_rows'], config['shape'][0], str(path))
        J = index_vector(info['selected_columns'], config['shape'][1], str(path))
        count = int(info['count'])
        require(len(I) == len(J) == count == int(row['n_rows']) == int(row['n_cols']), 'Output count mismatch')
        W = A[I-1, :][:, J-1].tocsc()
        if source == 'block_induced_matching_cur.m':
            difference = W - sparse.diags(np.atleast_1d(info['pivot_values']))
            difference.eliminate_zeros()
            require(difference.nnz == 0, 'Selected intersection is not the recorded diagonal core')
        elif source == 'component_core_cur.m':
            sizes = np.atleast_1d(info['component_sizes']).astype(int)
            positions = info['component_positions']
            positions = [positions] if len(sizes) == 1 else list(positions)
            labels = np.full(count, -1, dtype=int)
            require(np.all(sizes <= config['block_size']) and sizes.sum() == count, 'Invalid component sizes')
            for k, pos in enumerate(positions):
                idx = index_vector(pos, count, str(path))-1
                require(len(idx) == sizes[k] and np.all(labels[idx] == -1), 'Invalid component partition')
                labels[idx] = k
            require(np.all(labels >= 0), 'Incomplete component partition')
            wi, wj = W.nonzero()
            require(np.all(labels[wi] == labels[wj]), 'Selected core has cross-component entries')
        elif source == 'factorized_coverage_cur.m':
            L, V = info['mask_left_factor'], info['mask_right_factor']
            require(L.shape == (A.shape[0], count) and V.shape == (count, A.shape[1]), 'Mask factor shape mismatch')
            selected_p = np.zeros(A.shape[0], dtype=bool)
            selected_q = np.zeros(A.shape[1], dtype=bool)
            selected_p[np.atleast_1d(info['cover_rows']).astype(int)-1] = True
            selected_q[np.atleast_1d(info['cover_columns']).astype(int)-1] = True
            coordinates = A.tocoo()
            retain = selected_p[coordinates.row] | selected_q[coordinates.col]
            M = sparse.csc_matrix((coordinates.data[retain], (coordinates.row[retain], coordinates.col[retain])), shape=A.shape)
            difference = L @ V - M
            difference.eliminate_zeros()
            require(difference.nnz == 0 and L.nnz + V.nnz == M.nnz + count, 'Canonical sparse mask factor identity failed')
        reached = bool(info['reached_target'])
        require(count == config['requested_rank'] or reached, 'Uncertified incomplete output')
        require(count == config['block_size'] * int(info['completed_blocks']), 'Incomplete block')
        require(not info.get('failed_update', {}), 'Output contains failed update')
        nested = None
        if source == 'block_induced_matching_cur.m':
            history = np.asarray(info['history']).reshape(-1, 2)
            require(np.array_equal(history[:, 0], np.arange(1, len(history)+1)*config['block_size']),
                    'Induced-matching block counts differ')
            require(np.all(np.asarray(info['pivot_values']) != 0), 'Singular diagonal core')
        else:
            require(bool(info['core_valid']), 'Invalid core')
            history = info['history']
            history = [history] if isinstance(history, dict) else list(history)
            old_i = old_j = np.array([], dtype=int)
            for k, h in enumerate(history, 1):
                i = index_vector(h['rows'], config['shape'][0], str(path))
                j = index_vector(h['columns'], config['shape'][1], str(path))
                require(len(i) == len(j) == int(h['count']) == k*config['block_size'], 'Wrong block size')
                require(np.array_equal(i[:len(old_i)], old_i) and np.array_equal(j[:len(old_j)], old_j),
                        'Selections are not nested')
                old_i, old_j = i, j
            require(np.array_equal(old_i, I) and np.array_equal(old_j, J), 'Final history differs')
            nested = True
        require(len(history) == int(info['completed_blocks']), 'History length mismatch')
        bound = float(info['relative_error_bound'])
        if reached:
            require(math.isfinite(bound) and bound <= config['tolerance'], 'False bound attainment')
        actual_met = float(row['overall_accuracy']) <= config['tolerance']
        require((row['target_met'].lower() in ('1', 'true')) == actual_met, 'False actual attainment')
        audits.append({'count': count, 'completed_blocks': len(history),
                       'nested_indices_verified_from_history': nested,
                       'constructor_certificate_passed': reached, 'actual_target_met': actual_met,
                       'relative_error_bound': bound if math.isfinite(bound) else None,
                       'bound_is_finite': math.isfinite(bound), 'reason': str(info['reason']),
                       'certificate_sha256': sha(path.read_bytes())})
        case['archive_plan'].append((path, case['directory'] / 'raw' / path.name))
    for name in ('candidate-execution.log', 'candidate-run-time.mat'):
        case['archive_plan'].append((src / name, case['directory'] / 'raw' / name))
    runtime = loadmat(src / 'candidate-run-time.mat', simplify_cells=True)
    elapsed = float(runtime['run_seconds'])
    require(math.isfinite(elapsed) and elapsed >= sum(float(r['time']) for r in rows),
            'Candidate total elapsed time is inconsistent with construction times')
    return audits


def main():
    queue = json.loads((SCREEN / 'queue-state.json').read_text())
    require(queue['status'] == 'finished', 'Candidate screen is still running or awaits validation')
    baseline = completed_case(BASE)
    verify_sources(baseline)
    config = baseline['manifest']['configuration']
    methods, failures, cases = {}, {}, [baseline]
    for name, (prefix, tag) in METHODS.items():
        filename = f'{prefix}_g7jac200_59310_250_0_2.csv'
        methods[name], _ = table(baseline, filename, tag)
    first_svd_count = int(methods['SVDSketch']['trials'][0]['n_cols'])
    require(all(int(r['n_cols']) == int(r['n_rows']) == first_svd_count
                for r in methods['s-LUPP']['trials']),
            's-LUPP count does not follow first SVDSketch output')
    for task in queue['tasks']:
        directory = SCREEN / task / task
        state_path = directory / 'execution-state.json'
        if not state_path.is_file():
            records = [r for r in queue['completed_tasks'] if r['task'] == task]
            require(len(records) == 1 and records[0]['exit_code'] != 0,
                    f'Missing execution state without recorded launch failure: {task}')
            failures[task] = {'stage': 'preparation_or_launch',
                              'runner_exit_code': records[0]['exit_code'],
                              'log': label(SCREEN / 'queue.log')}
            continue
        state = json.loads(state_path.read_text())
        if state['status'] != 'completed':
            failures[task] = {'execution_state': state, 'log': label(directory / 'launcher.log')}
            continue
        case = completed_case(directory)
        verify_sources(case)
        validate_configuration(baseline, case)
        name = SOURCES[Path(case['manifest']['candidate_source']).name]
        methods[name], rows = table(case, 'candidate-result.csv')
        methods[name]['output_audit'] = audit_output(case, rows)
        cases.append(case)
    for case in cases:
        case['provenance']['archived_evidence'] = [archive(a, b) for a, b in case['archive_plan']]
    result = {'configuration': config, 'methods': methods, 'unsuccessful_executions': failures,
              'timing': 'Original construction timer; candidate wrapper certificate serialization and logging are included. Original error evaluation is outside the timer.',
              'repetitions': 'One baseline call and one call per candidate. Actual sizes and errors reported separately.',
              'provenance': [case['provenance'] for case in cases]}
    (SCREEN / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({name: {key: values[key] for key in ('calls','time','overall_accuracy','n_cols')}
                      for name, values in methods.items()}, indent=2))


if __name__ == '__main__':
    main()
