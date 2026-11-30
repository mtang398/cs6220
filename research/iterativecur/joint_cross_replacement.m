function [Inew, Jnew, U, T, info] = joint_cross_replacement(A, I, J, rightY, candidateJ)
%JOINT_CROSS_REPLACEMENT One fixed-rank joint cross replacement search.
% Explicit candidateJ avoids changing the author's proposal pipeline.
% rightY=A*Omega must use the same fixed right sketch for all candidates.
% Returns cross A(:,Jnew)*(T\(U'*A(Inew,:))); no stopping test is changed.
% Each candidate column proposes the largest absolute unused residual row.
% All nonsingular deletion pairs in that augmented cross are scored using
% docs/iterativecur-candidate-analysis.md section 9.8. Original cross included.
% Only the best expanded-score candidate is directly recomputed; acceptance
% requires its DIRECT squared sketch residual to be strictly smaller.
% Cancellation can change candidate ordering; rejecting the recomputed winner
% does not establish that no improving candidate exists. No score is clipped.
% No novelty, true-error decrease, or performance guarantee is asserted.
%
% Once-per-call algebra: O(k^3+m*k^2+m*k*s+k^2*s).
% Input finiteness validation additionally scans A: O(m*n) dense or
% O(nnz(A)) sparse, on EVERY call; rightY validation costs O(m*s).
% Per proposed column: O(m*k+m*s+k^2+k*s), including all deletion pairs.
% Accepted-candidate verification/core reconstruction: O(k^3+m*k*s+k^2*s).
% rightY construction, original left-sketch proposal and stopping updates are
% external costs. Dense workspace O(m*k+m*s+k*s+k^2); diagnostic score tables
% retained for every proposal add O(numel(candidateJ)*k^2) storage.
% Sparse A still produces dense products; no full m-by-n residual is formed.

validateattributes(A, {'double'}, {'2d','real','finite','nonempty'});
validateattributes(rightY, {'double'}, {'2d','real','finite','nonempty'});
[m,n] = size(A);
I = I(:); J = J(:); candidateJ = candidateJ(:);
validateattributes(I, {'numeric'}, {'integer','positive','finite','nonempty'});
validateattributes(J, {'numeric'}, {'integer','positive','finite','nonempty'});
validateattributes(candidateJ, {'numeric'}, {'integer','positive','finite'});
k = numel(I);
assert(numel(J)==k && numel(unique(I))==k && numel(unique(J))==k, ...
    'Cross indices must be unique and have equal cardinality.');
assert(all(I<=m) && all(J<=n) && size(rightY,1)==m, 'Invalid dimensions.');
assert(all(candidateJ<=n) && numel(unique(candidateJ))==numel(candidateJ) ...
    && ~any(ismember(candidateJ,J)), 'Candidate columns must be distinct and unused.');
C = A(:,J);
[U,T] = qr(full(A(I,J)));
assert(all(diag(T)~=0), 'Initial core is singular.');
Z = T\U';
L = C*Z;
P = Z*rightY(I,:);
Q = rightY-C*P;
D0 = L'*Q; F0 = D0*P';
ell = sum(L.^2,1)'; pnorm = sum(P.^2,2);
old_objective = norm(Q,'fro')^2;
assert(isfinite(old_objective), 'Initial sketch residual is nonfinite.');
Inew = I; Jnew = J;
best_score = old_objective;
bestI = I; bestJ = J;
records = cell(numel(candidateJ),1);
unused = true(m,1); unused(I)=false;
for t = 1:numel(candidateJ)
    j = candidateJ(t);
    a = Z*A(I,j);
    c = full(A(:,j)-C*a);
    eligible = find(unused);
    if isempty(eligible)
        records{t} = struct('column',j,'skipped',true,'reason','no_unused_row');
        continue;
    end
    [pivot_size,loc] = max(abs(c(eligible)));
    if pivot_size==0
        records{t} = struct('column',j,'skipped',true,'reason','zero_residual_column');
        continue;
    end
    i = eligible(loc); rho = c(i);
    beta = A(i,J)*Z;
    delta = Q(i,:)/rho;
    g = L'*c; h = c'*c; v = c'*Q;
    z = (v-h*delta)/rho;
    K = [Z+a*beta/rho, -a/rho; -beta/rho, 1/rho];
    x = D0*delta'; y = delta*P'; zz = z*P';
    e = delta*delta'; f = z*delta';
    F = [F0-x*a'-g*y+e*g*a'-beta'*zz+f*beta'*a', ...
         x-e*g-f*beta'; zz-f*a', f];
    ellplus = [ell-2*(beta'.*g)/rho+(beta'.^2)*h/rho^2; h/rho^2];
    pnormplus = [pnorm-2*a.*(P*delta')+(a.^2)*e; e];
    qnormplus = old_objective-2*v*delta'+h*e;
    assert(all(isfinite(K(:))) && all(isfinite(F(:))) ...
        && all(isfinite(ellplus)) && all(isfinite(pnormplus)) ...
        && isfinite(qnormplus), 'Nonfinite bordered products.');
    Ip = [I;i]; Jp = [J;j];
    scores = NaN(k+1,k+1); % row p deleted, column q deleted
    for p = 1:k+1
        for q = 1:k+1
            denominator = K(q,p);
            if denominator==0
                continue;
            end
            score = qnormplus+2*F(p,q)/denominator ...
                +ellplus(p)*pnormplus(q)/denominator^2;
            assert(isfinite(score), 'Nonfinite deletion score.');
            scores(p,q)=score;
            % The unchanged cross is already included with its direct norm.
            if p==k+1 && q==k+1
                continue;
            end
            if score < best_score
                best_score=score;
                bestI=Ip([1:p-1,p+1:k+1]);
                bestJ=Jp([1:q-1,q+1:k+1]);
            end
        end
    end
    records{t}=struct('column',j,'row',i,'skipped',false, ...
        'augmented_rows',Ip,'augmented_columns',Jp,'scores',scores);
end
accepted = false;
verified_objective = old_objective;
winner_direct = old_objective;
reason = 'no_expanded_score_improvement';
if best_score < old_objective
    [winnerU,winnerT] = qr(full(A(bestI,bestJ)));
    assert(all(diag(winnerT)~=0), 'Winning retained core is singular.');
    winnerQ = rightY-A(:,bestJ)*(winnerT\(winnerU'*rightY(bestI,:)));
    winner_direct = norm(winnerQ,'fro')^2;
    assert(isfinite(winner_direct), 'Winning direct residual is nonfinite.');
    if winner_direct < old_objective
        accepted=true; reason='accepted';
        Inew=bestI; Jnew=bestJ; U=winnerU; T=winnerT;
        verified_objective=winner_direct;
    else
        reason='expanded_winner_failed_direct_check';
    end
end
info=struct('accepted',accepted,'reason',reason,'rank',k, ...
    'old_objective',old_objective,'new_objective',verified_objective, ...
    'best_expanded_objective',best_score,'winner_direct_objective',winner_direct, ...
    'score_discrepancy',winner_direct-best_score,'proposals',{records});
end
