% Candidate-only evaluation on the published Section 5.1 c-67 settings.
% This file prepares no baseline output and does not change author routines.
diary('execution.log');
fprintf('MATLAB version: %s\n', version);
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
    fprintf('Candidate evaluation finished\n');
catch execution_error
    fprintf(2, '%s\n', getReport(execution_error, 'extended'));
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
