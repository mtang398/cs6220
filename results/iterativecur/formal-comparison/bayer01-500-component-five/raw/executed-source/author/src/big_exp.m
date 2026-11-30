addpath("./index_selection")
addpath("./over_sample_res")
addpath("./matrix_generation")
addpath("./curers")
addpath("./error_methods")
addpath("./pseudoInv_update.m/")

block_size = 50;
nblocks = [4];
load("matrix_generation/sparse_matrices/mawi_201512012345.mat");
A = Problem.A;
S = randn(size(A,1), 10) ./ sqrt(10);
times_it = zeros(length(nblocks), 1);
times_s = zeros(length(nblocks), 1);
times_svd = zeros(length(nblocks), 1);
res_it = zeros(length(nblocks), 1);
res_s = zeros(length(nblocks), 1);
res_svd = zeros(length(nblocks), 1);
nA = norm(A, "fro");
for i = 1:length(nblocks)
    tic; [err, C, U, T, R] = IterativeCUR(A, block_size, 1e-16,0, @zero_residual, @idx_LU, @idx_LU, @idx_LU, @approx_error, nblocks(i)); times_it(i) = toc;
    res_it(i) = norm(A * S - C * (T \ (U' * (R * S))), "fro") / nA;
end

for i = 1:length(nblocks)
    r = nblocks(i) * block_size;
    tic; [C, U, T, R] = cur(A, r, r, r, @idx_LU, @idx_LU); times_s(i) = toc;
    res_s(i) = norm(A * S - C * (T \ (U' * (R * S))), "fro") / nA;
end

for i = 1:length(nblocks)
    r = nblocks(i) * block_size;
     tic; [U, S, V, ~] = svdsketch(A, 1e-7, 'BlockSize', block_size, 'MaxIterations', nblocks(i), 'MaxSubspaceDimension', nblocks(i) * block_size); times_svd(i) = toc;
    res_svd(i) = sqrt(nA^2 - norm(S, 'fro')^2) / nA;
end