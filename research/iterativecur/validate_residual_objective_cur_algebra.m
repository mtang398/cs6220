% Deterministic algebra validation only; no timing or benchmark comparison.
% Checks score expansion, coupled residual updates, and block/global cross
% equivalence. The tiny explicit matrix is not an experimental dataset.
A = [4 1 2 0; 1 5 0 2; 2 1 6 1; 1 0 2 7];
Omega = [1 0; 0 1; 1 -1; 2 1] / 2;
J = [1 3];
E = A;
B = E(:, J);
Q = E * Omega;
I = zeros(1, 2);
used = false(4, 1);
for k = 1:2
    c = B(:, k);
    candidates = find(~used & c ~= 0);
    v = Q * (Q' * c);
    scores = 2 * v(candidates) ./ c(candidates) ...
        - (c' * c) * sum(Q(candidates, :).^2, 2) ./ c(candidates).^2;
    for p = 1:numel(candidates)
        i = candidates(p);
        trial = Q - c * (Q(i, :) / c(i));
        direct_gain = norm(Q, 'fro')^2 - norm(trial, 'fro')^2;
        assert(abs(scores(p) - direct_gain) < 1e-11);
    end
    [~, p] = max(scores);
    i = candidates(p);
    I(k) = i;
    used(i) = true;
    Q = Q - c * (Q(i, :) / c(i));
    B(:, k+1:end) = B(:, k+1:end) - c * (B(i, k+1:end) / c(i));
    E = E - c * (E(i, :) / c(i));
    assert(norm(Q - E * Omega, 'fro') < 1e-11);
    assert(norm(B(:, k+1:end) - E(:, J(k+1:end)), 'fro') < 1e-11);
end
global_residual = A - A(:, J) * (A(I, J) \ A(I, :));
assert(norm(E - global_residual, 'fro') < 1e-11);
disp('Residual score and coupled cross-update algebra checks passed.');
