function [errors, C, U, T, R, info] = residual_objective_cur(A, block_size, threshold, max_it, s)
%RESIDUAL_OBJECTIVE_CUR Cross approximation with residual-based row selection.
% Research candidate; no novelty or performance claim is made here.
% A must be a finite real matrix. s is an explicit positive integer: the
% number of Gaussian right-sketch columns used for SELECTION, not stopping.
% threshold is an ABSOLUTE stopping threshold, as in the author's function.
% max_it=0 selects the author's floor(min(size(A))/(3*block_size)) cap.
% Outputs represent Ahat = C * (T \ (U' * R)); U,T are the core QR factors.
% info records selected indices, actual block sizes, and the return reason.
%
% Attribution: Pritchard, Park, Nakatsukasa, Martinsson, IterativeCUR,
% arXiv:2509.21963v2, Algorithm 3.1 and Lemma 4.2. Baseline column selection,
% QR core, left sketch, stopping estimator, and cap guard follow the author
% MATLAB source at https://github.com/nathanielpritchard/IterativeCUR_code
% commit 847cdff7eed5968ebd499d14da68bdc2b91cd6de (MIT license).
% Requires the unchanged author idx_LU.m and approx_error.m on the path.
% The changed row rule is derived in docs/iterativecur-candidate-analysis.md.
%
% Algorithm:
% 1. Draw the author's normalized left sketch S and separate right stopping
%    sketch S2 (10 columns), in the author's order. Draw independent Omega
%    with s columns and variance 1/s; cache SA=S*A and rightY=A*Omega.
% 2. Choose an ordered block of columns with original idx_LU on the current
%    left residual. Form their actual residual columns B. Rebuild the right
%    residual Q=rightY-C*(T\(U'*rightY(I,:))) from the current global core.
% 3. For each column c of the successively eliminated B, score every unused
%    row i with c(i)~=0 using
%      2*(Q*(Q'*c))(i)/c(i) - (c'*c)*sum(Q(i,:).^2)/c(i)^2.
%    Choose the maximum, even if negative; exact ties use the smallest index.
%    Save its current Q row and B row. Apply the same rank-one elimination
%    to Q and the unprocessed columns of B, then append the selected row.
% 4. Form C=A(:,J), R=A(I,:), recompute the author's QR core and left
%    residual through approx_error, and apply the author's stopping guard.
%    No pivot is clipped; no empirical singular-value cutoff is introduced.
%    If no unused nonzero pivot exists, commit the completed partial block
%    and return with reason 'zero_pivot_column'. This is not convergence.
%
% The rank-one updates represent exact cross elimination in exact arithmetic
% for nonsingular pivots. Maximizing the score minimizes the sketched next
% residual for that fixed column; it need not decrease the actual norm.
% Reusing Omega makes later residuals dependent on Omega. No independent-
% sketch guarantee is asserted for this adaptive sequence.
%
% Additional cost relative to the author algorithm (m-by-n input, rank r):
% forming rightY costs O(m*n*s) dense or O(nnz(A)*s) sparse. rightY and Q
% require O(m*s) each and Q is generally DENSE even when A is sparse.
% Sequential scoring and Q updates cost O(m*s*r). Eliminating B costs
% O(m*b^2) per full block. Rebuilding Q at rank k costs O(m*k*s+k^2*s)
% per block, hence O(m*s*r^2/b+s*r^3/b) over the run. These rebuild costs
% are intentional and counted; this implementation does not claim the
% incremental-only O(m*s*r) total overhead. Baseline column extraction,
% residual products, left-sketch updates, and full core QR remain necessary;
% repeated core refactorization alone has aggregate O(r^4/b) cost.
%
% License notice for the author-code portions:
% MIT License. Copyright (c) 2025 Nathaniel Pritchard
% Permission is hereby granted, free of charge, to any person obtaining a copy
% of this software and associated documentation files (the "Software"), to deal
% in the Software without restriction, including without limitation the rights
% to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
% copies of the Software, and to permit persons to whom the Software is
% furnished to do so, subject to the following conditions:
% The above copyright notice and this permission notice shall be included in all
% copies or substantial portions of the Software.
% THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
% IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
% FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
% AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
% LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
% OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
% SOFTWARE.

    narginchk(5, 5);
    validateattributes(A, {'double'}, {'2d', 'real', 'finite', 'nonempty'}, mfilename, 'A');
    validateattributes(block_size, {'numeric'}, {'scalar', 'integer', 'positive'}, mfilename, 'block_size');
    validateattributes(s, {'numeric'}, {'scalar', 'integer', 'positive'}, mfilename, 's');
    validateattributes(threshold, {'numeric'}, {'scalar', 'real', 'finite', 'nonnegative'}, mfilename, 'threshold');
    validateattributes(max_it, {'numeric'}, {'scalar', 'integer', 'nonnegative'}, mfilename, 'max_it');
    [m, n] = size(A);
    if block_size > min(m, n)
        error('residual_objective_cur:BlockSize', 'block_size exceeds the smaller matrix dimension.');
    end
    naive_maxit = floor(min(m, n) / (3 * block_size));
    if max_it == 0
        maxit = naive_maxit;
    else
        maxit = max_it;
    end
    if maxit < 1 || maxit * block_size > min(m, n)
        error('residual_objective_cur:IterationCount', 'The requested cap must allow at least one block and cannot exceed the matrix dimensions.');
    end

    S = randn(ceil(1.1 * block_size), m) ./ sqrt(ceil(1.1 * block_size));
    S2 = randn(n, 10) ./ sqrt(10);
    Omega = randn(n, s) ./ sqrt(s);
    SA = S * A;
    rightY = A * Omega;
    clear Omega;
    ResL = SA;
    J = zeros(maxit * block_size, 1);
    I = zeros(maxit * block_size, 1);
    used = false(m, 1);
    errors = zeros(maxit, 1);
    block_sizes = zeros(maxit, 1);
    rank_now = 0;
    completed_blocks = 0;
    reason = 'iteration_cap';
    C = A(:, []);
    R = A([], :);
    U = zeros(0, 0);
    T = zeros(0, 0);

    for step = 1:maxit
        [proposed_J, ~] = idx_LU(ResL, block_size, J, rank_now + 1);
        new_columns = proposed_J(rank_now + (1:block_size));
        if numel(unique(new_columns)) ~= numel(new_columns) ...
                || any(ismember(new_columns, J(1:rank_now)))
            error('residual_objective_cur:RepeatedColumn', ...
                'Original column selector returned repeated indices; candidate construction cannot continue.');
        end
        if rank_now == 0
            B = full(A(:, new_columns));
            Q = rightY;
        else
            B = full(A(:, new_columns) - C * (T \ (U' * R(:, new_columns))));
            Q = rightY - C * (T \ (U' * rightY(I(1:rank_now), :)));
        end
        accepted = 0;
        for k = 1:block_size
            c = B(:, k);
            candidates = find(~used & c ~= 0);
            if isempty(candidates)
                reason = 'zero_pivot_column';
                break;
            end
            row_norms = sum(Q.^2, 2);
            v = Q * (Q' * c);
            a = c' * c;
            pivots = c(candidates);
            scores = 2 * v(candidates) ./ pivots ...
                   - a * (row_norms(candidates) ./ (pivots.^2));
            if any(~isfinite(scores))
                error('residual_objective_cur:NonfiniteScore', ...
                    'Row scores are nonfinite; no pivot clipping or replacement policy was applied.');
            end
            [~, best] = max(scores);
            row = candidates(best);
            pivot = c(row);
            saved_Q_row = Q(row, :);
            saved_B_row = B(row, k+1:end);
            Q = Q - c * (saved_Q_row / pivot);
            B(:, k+1:end) = B(:, k+1:end) - c * (saved_B_row / pivot);
            accepted = accepted + 1;
            I(rank_now + accepted) = row;
            used(row) = true;
        end
        if accepted == 0
            break;
        end
        J(rank_now + (1:accepted)) = new_columns(1:accepted);
        rank_now = rank_now + accepted;
        cidx = J(1:rank_now);
        ridx = I(1:rank_now);
        C = A(:, cidx);
        R = A(ridx, :);
        [errors(step), ResL, U, T] = approx_error(SA, ResL, S2, S, ...
            C, U, T, R, cidx, ridx, block_size, 0, accepted, accepted);
        completed_blocks = completed_blocks + 1;
        block_sizes(completed_blocks) = accepted;
        if strcmp(reason, 'zero_pivot_column')
            break;
        end
        % Deliberately matches the author implementation's effective-cap test.
        if errors(step) < threshold && maxit == naive_maxit
            reason = 'stopping_threshold';
            break;
        end
    end
    errors = errors(1:completed_blocks);
    info = struct('row_indices', I(1:rank_now), ...
                  'column_indices', J(1:rank_now), ...
                  'block_sizes', block_sizes(1:completed_blocks), ...
                  'selection_sketch_columns', s, ...
                  'reason', reason, 'rank', rank_now, ...
                  'effective_iteration_cap', maxit);
end
