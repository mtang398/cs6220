% Deterministic integration checks; no benchmark or timing measurements.
integration_A = [12 1 2 1 3 2; 2 13 1 3 1 2; 1 2 14 2 1 3; ...
                 3 1 2 15 2 1; 2 3 1 2 16 1; 1 2 3 1 2 17; ...
                 1 3 2 4 1 2; 3 1 4 2 3 1];
integration_b = 2;
integration_s = 3;
integration_seed = 19;
rng(integration_seed, 'twister');
[e1, C1, U1, T1, R1, info1] = residual_objective_cur( ...
    integration_A, integration_b, 0, 1, integration_s);
rng(integration_seed, 'twister');
[e2, C2, U2, T2, R2, info2] = residual_objective_cur( ...
    integration_A, integration_b, 0, 2, integration_s);

assert(info1.rank == 2 && info2.rank == 4);
assert(isequal(info1.block_sizes, 2));
assert(isequal(info2.block_sizes, [2; 2]));
assert(strcmp(info1.reason, 'iteration_cap'));
assert(strcmp(info2.reason, 'iteration_cap'));
assert(numel(unique(info2.row_indices)) == 4);
assert(numel(unique(info2.column_indices)) == 4);
assert(isequal(info1.row_indices, info2.row_indices(1:2)));
assert(isequal(info1.column_indices, info2.column_indices(1:2)));
assert(isequal(C2, integration_A(:, info2.column_indices)));
assert(isequal(R2, integration_A(info2.row_indices, :)));
assert(isequal(C1, C2(:, 1:2)) && isequal(R1, R2(1:2, :)));
assert(norm(U2 * T2 - integration_A(info2.row_indices, info2.column_indices), ...
    'fro') < 1e-10);
assert(norm(U2' * U2 - eye(4), 'fro') < 1e-10);
integration_cross = C2 * (integration_A(info2.row_indices, ...
    info2.column_indices) \ R2);
integration_qr_cross = C2 * (T2 \ (U2' * R2));
assert(norm(integration_cross - integration_qr_cross, 'fro') < 1e-9);
assert(norm(C1 * (T1 \ (U1' * R1)) - ...
    C1 * (integration_A(info1.row_indices, info1.column_indices) \ R1), ...
    'fro') < 1e-9);
assert(abs(e1(1) - e2(1)) < 1e-10);

% Recover the unchanged author's S and S2 draws. These occur before the
% candidate's additional selection sketch. Compare every returned stop error
% with the same two-sided sketch applied to its actual global cross residual.
rng(integration_seed, 'twister');
integration_S = randn(ceil(1.1 * integration_b), 8) ...
    / sqrt(ceil(1.1 * integration_b));
integration_S2 = randn(6, 10) / sqrt(10);
integration_left = integration_S * integration_A;
integration_previous_J = zeros(4, 1);
for integration_step = 1:2
    integration_rank = integration_step * integration_b;
    [integration_expected_J, ~] = idx_LU(integration_left, integration_b, ...
        integration_previous_J, integration_rank - integration_b + 1);
    assert(isequal(integration_expected_J(integration_rank-1:integration_rank), ...
        info2.column_indices(integration_rank-1:integration_rank)));
    integration_I = info2.row_indices(1:integration_rank);
    integration_J = info2.column_indices(1:integration_rank);
    integration_residual = integration_A - integration_A(:, integration_J) * ...
        (integration_A(integration_I, integration_J) \ integration_A(integration_I, :));
    integration_stop_error = norm(integration_S * integration_residual * ...
        integration_S2, 'fro');
    assert(abs(e2(integration_step) - integration_stop_error) ...
        < 1e-9 * max(1, integration_stop_error));
    integration_left = integration_S * integration_residual;
    integration_previous_J(1:integration_rank) = integration_J;
end

% Exact zero input has no admissible nonzero pivot. It must return an empty
% cross with explicit breakdown metadata rather than claim convergence.
rng(integration_seed, 'twister');
[ez, Cz, Uz, Tz, Rz, infoz] = residual_objective_cur(zeros(8, 6), 2, 0, 2, 3);
assert(infoz.rank == 0 && isempty(ez));
assert(strcmp(infoz.reason, 'zero_pivot_column'));
assert(isequal(size(Cz), [8 0]) && isequal(size(Rz), [0 6]));
assert(isempty(Uz) && isempty(Tz));
disp('Residual-objective CUR integration checks passed.');
