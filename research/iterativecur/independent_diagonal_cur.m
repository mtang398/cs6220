function [C,U,T,R,info] = independent_diagonal_cur(A,relative_tolerance)
% CUR for real symmetric sparse matrices using a diagonal principal core.
% Select an independent set in the off-diagonal sparsity graph, in decreasing
% absolute diagonal order. Stop when an exact-arithmetic Frobenius bound
% reaches the requested relative tolerance. No positive-definiteness assumed.
% Every scan, sort, certificate check and factor construction is charged to
% this function. Failure to certify is returned explicitly in info.
    [n,m] = size(A);
    if n~=m || ~issparse(A) || ~isreal(A) || ~isequal(A,A')
        error('IndependentDiagonalCUR:Input', ...
            'Input must be a real symmetric sparse square matrix.');
    end
    if ~isscalar(relative_tolerance) || ~isfinite(relative_tolerance) ...
            || relative_tolerance<=0 || relative_tolerance>=1
        error('IndependentDiagonalCUR:Tolerance','Require 0<tolerance<1.');
    end
    if any(~isfinite(nonzeros(A)))
        error('IndependentDiagonalCUR:Input','Input must be finite.');
    end
    d=full(diag(A));
    O=A-spdiags(d,0,n,n);
    s=full(sum(O.^2,1))';
    nA=norm(A,'fro');
    [~,order]=sort(abs(d),'descend');
    blocked=false(n,1); selected=false(n,1);
    J=zeros(n,1); count=0; removed_energy=0; correction_bound=0;
    reached=(nA==0); residual_bound=nA;
    target=relative_tolerance*nA;
    if ~reached
        for q=1:n
            j=order(q);
            if d(j)==0 || blocked(j)
                continue;
            end
            count=count+1; J(count)=j; selected(j)=true;
            blocked(j)=true;
            blocked(find(O(:,j)))=true;
            removed_energy=removed_energy+d(j)^2+2*s(j);
            correction_bound=correction_bound+s(j)/abs(d(j));
            residual_bound=sqrt(max(0,nA^2-removed_energy))+correction_bound;
            if residual_bound<=target
                % Recompute the remaining norm directly before accepting.
                % This avoids cancellation in total-minus-selected energy.
                K=find(~selected);
                residual_bound=norm(A(K,K),'fro')+correction_bound;
                if residual_bound<=target
                    reached=true;
                    break;
                end
            end
        end
    end
    J=J(1:count);
    if ~reached
        K=find(~selected);
        residual_bound=norm(A(K,K),'fro')+correction_bound;
        reached=(residual_bound<=target);
    end
    C=A(:,J); R=A(J,:);
    U=speye(count); T=spdiags(d(J),0,count,count);
    info=struct('selected_indices',J,'count',count, ...
        'relative_tolerance',relative_tolerance,'matrix_frobenius_norm',nA, ...
        'absolute_error_bound',residual_bound, ...
        'relative_error_bound',residual_bound/max(nA,realmin), ...
        'correction_bound',correction_bound,'reached_target',reached, ...
        'certificate','triangle bound for diagonal-core CUR, exact arithmetic');
    if reached
        info.reason='requested error bound attained';
    elseif count==0
        info.reason='no nonzero diagonal pivot; requested error bound not attained';
    else
        info.reason='greedy independent set exhausted; requested error bound not attained';
    end
end
