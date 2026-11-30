"""Prepare only: joint-replacement candidate on published Section 5.1 c-67."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AUTHOR=ROOT/'literature/IterativeCUR_code'
CANDIDATE=ROOT/'research/iterativecur/iterative_cur_with_joint_replacement.m'
JOINT=ROOT/'research/iterativecur/joint_cross_replacement.m'
OUT=ROOT/'results/iterativecur/paper/c67-joint-candidate'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_new_or_same(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.read_bytes()==data, f'Prepared file differs: {path}'
    else:
        path.write_bytes(data)


def main():
    manifest=json.loads((AUTHOR/'provenance.json').read_text())
    assert manifest['commit']=='847cdff7eed5968ebd499d14da68bdc2b91cd6de'
    working=OUT/'build/author'
    copied=[]
    for f in manifest['files']:
        data=(AUTHOR/f['path']).read_bytes()
        assert sha(data)==f['sha256']
        write_new_or_same(working/f['path'],data)
        copied.append(dict(path=f['path'],sha256=sha(data),modified=False))
    dataset=next(f for f in json.loads((AUTHOR/'dataset-provenance.json').read_text())['files'] if f['path'].endswith('/c-67.mat'))
    data=(AUTHOR/dataset['path']).read_bytes()
    assert sha(data)==dataset['sha256'] and dataset['shape']==[57975,57975]
    write_new_or_same(working/dataset['path'],data)
    candidate=CANDIDATE.read_bytes()
    write_new_or_same(working/'src/iterative_cur_with_joint_replacement.m',candidate)
    joint=JOINT.read_bytes()
    write_new_or_same(working/'src/joint_cross_replacement.m',joint)
    driver='''% Candidate-only evaluation on the published Section 5.1 c-67 settings.
% This file prepares no baseline output and does not change author routines.
diary('execution.log');
fprintf('MATLAB version: %s\\n', version);
w = warning('off','all');
addpath('./index_selection');
addpath('./over_sample_res');
addpath('./matrix_generation');
addpath('./curers');
addpath('./error_methods');
addpath('./pseudoInv_update.m/');
maxNumCompThreads(8);
rng(3, 'twister');
mat_lab = {'c-67'};
n = 57975;
ran = 0; % Not used by the c-67 branch of the unchanged mat_gen.
n_samples = 10;
C = Test_Constants;
C.epsilon = 1e-2;
C.block_size = 250;
C.over_sample = 0;
C.maxit = 0;
try
    A = mat_gen(mat_lab, ran, n);
    n = size(A, 1);
    nA = norm(A, 'fro');
    C.rel_epsilon = C.epsilon * nA;
    fprintf('Generated Matrix ');
    candidate_data = decomp_test(A, n_samples, @candidate_wrap, C, nA, false);
    candidate_data.('method') = repelem(["iterative_cur_with_joint_replacement"], [n_samples])';
    candidate_data.('threshold') = repelem([C.epsilon], [n_samples])';
    candidate_data.('mat_label') = repelem([mat_lab], [n_samples])';
    candidate_data.('selection_sketch_columns') = repelem([275], [n_samples])';
    writetable(candidate_data, 'csvs/joint_replacement_c-67_57975_250_0_0.csv');
    fprintf('Candidate evaluation finished\\n');
catch execution_error
    fprintf(2, '%s\\n', getReport(execution_error, 'extended'));
    diary off;
    rethrow(execution_error);
end
diary off;

function [C, U, T, R] = candidate_wrap(A, constants)
    % All candidate sketches, score calculations and core operations occur
    % within this call, timed by the unchanged author decomp_test function.
    % Width fixed before candidate outcomes; equals the author left width.
    s = ceil(1.1 * constants.block_size);
    [~, C, U, T, R, ~] = iterative_cur_with_joint_replacement(A, constants.block_size, ...
        constants.rel_epsilon, constants.maxit, s);
end
'''
    write_new_or_same(working/'src/run_candidate.m',driver.encode())
    (working/'src/csvs').mkdir(parents=True,exist_ok=True)
    config=dict(paper='arXiv:2509.21963v2',section='5.1',matrix='c-67',shape=[57975,57975],
        nnz=530229,tolerance=.01,block_size=250,runs=10,threads=8,rng_seed=3,
        rng_algorithm='twister',oversampling_rows=0,maxit_parameter=0,
        joint_calls_per_append_block=1,proposal_count='min(block_size,n-current_selected_rank)',
        skip_policy='none; exactly one joint call after each appended block, including t=0',
        candidate_selection_width=275,candidate_selection_width_rule='ceil(1.1*block_size)',
        width_rationale='Fixed before candidate results; equals the author left-sketch width. Candidate algorithm parameter, not a benchmark modification or tuned value.',
        timing='Unchanged author decomp_test; complete candidate call timed; original BigNorm evaluations outside construction time',
        random_stream_note='Candidate-only batch starts after rng3 and original mat_gen; not matched per-trial random streams to IterativeCUR after author preceding SVDSketch/s-LUPP batches.',
        baseline_outputs='None copied or generated; original baseline campaign is separate',
        available_matlab='R2023b Update6',paper_matlab='R2025a',wall_time_limit=None,
        status='prepared; not executed; pending parent algebra review')
    provenance=dict(configuration=config,author_commit=manifest['commit'],author_sources=copied,
        dataset=dataset,candidate_source=str(CANDIDATE.relative_to(ROOT)),candidate_sha256=sha(candidate),
        joint_source=str(JOINT.relative_to(ROOT)),joint_sha256=sha(joint),
        wrapper_driver_sha256=sha(driver.encode()),preparation_script_sha256=sha(Path(__file__).read_bytes()))
    write_new_or_same(OUT/'preparation-manifest.json',(json.dumps(provenance,indent=2)+'\n').encode())
    windows=str((working/'src/run_candidate.m').resolve()).replace('/mnt/c/','C:/',1)
    command='"C:\\Program Files\\MATLAB\\R2023b\\bin\\matlab.exe" -batch "run(\''+windows+'\')"'
    write_new_or_same(OUT/'RUN.txt',(command+'\n\nPrepared only. Do not launch before algebra review and baseline completion. No time cap.\n').encode())
    print(json.dumps(config,indent=2))
    print('Prepared',OUT,'candidate SHA256',sha(candidate),'joint SHA256',sha(joint))


if __name__=='__main__':
    main()
