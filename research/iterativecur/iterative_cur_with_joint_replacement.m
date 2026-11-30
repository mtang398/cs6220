function [errors, C, U, T, R, info] = iterative_cur_with_joint_replacement(A, block_size, threshold, max_it, s)
%ITERATIVE_CUR_WITH_JOINT_REPLACEMENT Original append followed by one exchange.
% Research candidate; no novelty, accuracy improvement, or speed claim.
% s is the explicit positive selection-sketch width. threshold is ABSOLUTE.
% Returns Ahat=C*(T\(U'*R)). Requires the unchanged author idx_LU.m and
% approx_error.m, plus joint_cross_replacement.m, on the MATLAB path.
%
% Pritchard, Park, Nakatsukasa, Martinsson, IterativeCUR, arXiv:2509.21963v2,
% Algorithm 3.1; author MATLAB repository:
% https://github.com/nathanielpritchard/IterativeCUR_code
% commit 847cdff7eed5968ebd499d14da68bdc2b91cd6de (MIT notice below).
% The separate joint exchange is specified in candidate-analysis.md section9.
% This function does NOT use residual_objective_cur's row-selection rule.
%
% Algorithm:
% 1. Draw original S (ceil(1.1*b) normalized Gaussian rows) and independent
%    original stopping S2 (10 normalized Gaussian columns), in that order.
%    Draw Omega with s normalized Gaussian columns; cache rightY=A*Omega.
% 2. Select b columns by original idx_LU on the left residual. Form their
%    actual residual columns and select b rows by original idx_LU, excluding
%    previously selected indices exactly as in the author's append procedure.
% 3. Form C,R, and call original approx_error to rebuild the QR cross core
%    and left residual. Its intermediate stopping estimate is not acted on.
% 4. Restrict this left residual to currently unselected columns. Propose
%    t=min(b,n-r) columns through original idx_LU with a zero local index
%    buffer, mapping local indices back to the full matrix. Make exactly ONE
%    joint_cross_replacement call, including when t=0. No near-convergence
%    skip, tuned proposal budget, or altered baseline stopping test is used.
% 5. Adopt returned indices, rebuild C,R, and call original approx_error
%    again. Apply the original threshold and effective-cap stopping guard.
%    Nonaccepted searches still incur their entire measured construction cost.
%
% For final rank r with L=r/b completed blocks, charge all original append
% work, the extra sketch O(m*n*s) dense / O(nnz(A)*s) sparse, and every
% replacement call at k=b,2b,...,r. Per call, with t_k=min(b,n-k):
%   O(m*n) dense input-validation scan (O(nnz(A)) sparse),
%   O(k^3+m*k^2+m*k*s+k^2*s),
%   O(t_k*(m*k+m*s+k^2+k*s)), plus
%   O(k^3+m*k*s+k^2*s) when directly checking a proposed winner.
% Proposal LU costs O(n*b^2); the second original core/left-residual rebuild
% costs O(k^3+b*k^2+b*k*n+b*n*10), whether a replacement was accepted or not.
% Sum these expressions over ALL completed blocks. In particular repeated
% O(m*k^2) work totals O(m*r^3/b), and input scans total O(L*m*n) dense.
% Original repeated full core QR contributes O(r^4/b), not O(r^3).
% Additional dense storage includes rightY O(m*s), and the current search's
% O(m*k+m*s+k*s+k^2+t_k*k^2) products and score diagnostics. This wrapper
% retains only O(L) scalar diagnostics, not every search's score tables.
%
% License notice for author-code portions:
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

    narginchk(5,5);
    validateattributes(A, {'double'}, {'2d','real','finite','nonempty'});
    validateattributes(block_size, {'numeric'}, {'scalar','integer','positive','finite'});
    validateattributes(s, {'numeric'}, {'scalar','integer','positive','finite'});
    validateattributes(threshold, {'numeric'}, {'scalar','real','finite','nonnegative'});
    validateattributes(max_it, {'numeric'}, {'scalar','integer','nonnegative','finite'});
    [m,n] = size(A);
    naive_maxit = floor(min(m,n)/(3*block_size));
    if max_it==0, maxit=naive_maxit; else, maxit=max_it; end
    if maxit<1 || maxit*block_size>min(m,n)
        error('iterative_cur_with_joint_replacement:IterationCount', ...
            'The cap must allow at least one block and fit the matrix dimensions.');
    end
    S = randn(ceil(1.1*block_size),m)/sqrt(ceil(1.1*block_size));
    S2 = randn(n,10)/sqrt(10);
    Omega = randn(n,s)/sqrt(s);
    SA = S*A;
    rightY = A*Omega;
    clear Omega;
    ResL = SA;
    I = zeros(maxit*block_size,1);
    J = zeros(maxit*block_size,1);
    C = A(:,[]); R = A([],:); U = zeros(0); T = zeros(0);
    errors = zeros(maxit,1);
    call_accepted = false(maxit,1);
    call_proposals = zeros(maxit,1);
    call_evaluated = zeros(maxit,1);
    call_reasons = cell(maxit,1);
    reason = 'iteration_cap';
    completed = 0;
    rank_now = 0;
    for step=1:maxit
        [proposedJ,~] = idx_LU(ResL,block_size,J,rank_now+1);
        newJ = proposedJ(rank_now+(1:block_size));
        if numel(unique(newJ))~=block_size || any(ismember(newJ,J(1:rank_now)))
            error('iterative_cur_with_joint_replacement:RepeatedColumn', ...
                'Original column selector returned repeated indices.');
        end
        if rank_now==0
            ResR = A(:,newJ);
        else
            ResR = A(:,newJ)-C*(T\(U'*R(:,newJ)));
        end
        [proposedI,~] = idx_LU(ResR',block_size,I,rank_now+1);
        newI = proposedI(rank_now+(1:block_size));
        if numel(unique(newI))~=block_size || any(ismember(newI,I(1:rank_now)))
            error('iterative_cur_with_joint_replacement:RepeatedRow', ...
                'Original row selector returned repeated indices.');
        end
        rank_now = rank_now+block_size;
        I = proposedI; J = proposedJ;
        ridx = I(1:rank_now); cidx = J(1:rank_now);
        C = A(:,cidx); R = A(ridx,:);
        [~,ResL,U,T] = approx_error(SA,ResL,S2,S,C,U,T,R, ...
            cidx,ridx,block_size,0,block_size,block_size);
        if any(diag(T)==0)
            error('iterative_cur_with_joint_replacement:ZeroCoreDiagonal', ...
                'Append core QR has an exactly zero diagonal; no clipping was applied.');
        end

        unused_columns = true(n,1); unused_columns(cidx)=false;
        available = find(unused_columns);
        t = min(block_size,numel(available));
        if t==0
            candidateJ = zeros(0,1);
        else
            [localJ,~] = idx_LU(ResL(:,available),t,zeros(t,1),1);
            candidateJ = available(localJ);
            if numel(unique(candidateJ))~=t || any(ismember(candidateJ,cidx))
                error('iterative_cur_with_joint_replacement:RepeatedProposal', ...
                    'Restricted original selector returned repeated candidate columns.');
            end
        end
        [ridx,cidx,U,T,search] = joint_cross_replacement(A,ridx,cidx,rightY,candidateJ);
        call_accepted(step) = search.accepted;
        call_proposals(step) = t;
        call_reasons{step} = search.reason;
        for proposal=1:numel(search.proposals)
            call_evaluated(step) = call_evaluated(step)+~search.proposals{proposal}.skipped;
        end
        clear search;
        % Clear unused buffer positions so removed indices cannot be treated
        % as selected by the next unchanged idx_LU call.
        I(:)=0; J(:)=0;
        I(1:rank_now)=ridx; J(1:rank_now)=cidx;
        C = A(:,cidx); R = A(ridx,:);
        [errors(step),ResL,U,T] = approx_error(SA,ResL,S2,S,C,U,T,R, ...
            cidx,ridx,block_size,0,block_size,block_size);
        completed=step;
        if errors(step)<threshold && maxit==naive_maxit
            reason='stopping_threshold';
            break;
        end
    end
    errors=errors(1:completed);
    info=struct('row_indices',I(1:rank_now),'column_indices',J(1:rank_now), ...
        'rank',rank_now,'reason',reason,'effective_iteration_cap',maxit, ...
        'selection_sketch_columns',s,'replacement_calls',completed, ...
        'column_proposals',sum(call_proposals(1:completed)), ...
        'evaluated_augmentations',sum(call_evaluated(1:completed)), ...
        'accepted_replacements',sum(call_accepted(1:completed)), ...
        'call_accepted',call_accepted(1:completed), ...
        'call_proposals',call_proposals(1:completed), ...
        'call_evaluated',call_evaluated(1:completed), ...
        'call_reasons',{call_reasons(1:completed)});
end
