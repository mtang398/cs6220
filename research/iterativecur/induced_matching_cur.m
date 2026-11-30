function [C,U,T,R,info] = induced_matching_cur(A,relative_tolerance)
% CUR of a real sparse rectangular matrix with an induced-matching core.
% Nonzero entries are considered in decreasing absolute magnitude. Selected
% rows and columns intersect in a nonsingular diagonal matrix. A Frobenius
% error bound controls stopping. A failed certificate is returned explicitly.
% All sorting, transpose construction, scans and factor extraction are part
% of this constructor; the symmetric independent_diagonal_cur is unchanged.
    [m,n]=size(A);
    if ~issparse(A) || ~isreal(A)
        error('InducedMatchingCUR:Input','Input must be a real sparse matrix.');
    end
    if ~isscalar(relative_tolerance) || ~isfinite(relative_tolerance) ...
            || relative_tolerance<=0 || relative_tolerance>=1
        error('InducedMatchingCUR:Tolerance','Require 0<tolerance<1.');
    end
    [edge_rows,edge_cols,edge_values]=find(A);
    if any(~isfinite(edge_values))
        error('InducedMatchingCUR:Input','Input must be finite.');
    end
    At=A'; % Column access to At supplies sparse row adjacency of A.
    [~,order]=sort(abs(edge_values),'descend');
    nA=norm(A,'fro'); target=relative_tolerance*nA;
    blocked_rows=false(m,1); blocked_cols=false(n,1);
    selected_rows=false(m,1); selected_cols=false(n,1);
    capacity=min(m,n);
    I=zeros(capacity,1); J=zeros(capacity,1); d=zeros(capacity,1);
    count=0; removed_energy=0; correction_bound=0;
    residual_bound=nA; reached=(nA==0);
    if ~reached
        for q=1:numel(order)
            e=order(q); i=edge_rows(e); j=edge_cols(e); pivot=edge_values(e);
            if pivot==0 || blocked_rows(i) || blocked_cols(j)
                continue;
            end
            [col_neighbors,~,col_entries]=find(A(:,j));
            [row_neighbors,~,row_entries]=find(At(:,i));
            % Compute norms from actual nonpivot entries, not energy-d^2.
            col_off_norm=norm(col_entries(col_neighbors~=i));
            row_off_norm=norm(row_entries(row_neighbors~=j));
            count=count+1; I(count)=i; J(count)=j; d(count)=pivot;
            selected_rows(i)=true; selected_cols(j)=true;
            blocked_rows(col_neighbors)=true;
            blocked_cols(row_neighbors)=true;
            removed_energy=removed_energy+pivot^2+col_off_norm^2+row_off_norm^2;
            correction_bound=correction_bound ...
                +(col_off_norm/abs(pivot))*row_off_norm;
            residual_bound=sqrt(max(0,nA^2-removed_energy))+correction_bound;
            if residual_bound<=target
                residual_bound=norm(A(~selected_rows,~selected_cols),'fro') ...
                    +correction_bound;
                if residual_bound<=target
                    reached=true;
                    break;
                end
            end
        end
    end
    I=I(1:count); J=J(1:count); d=d(1:count);
    if ~reached
        residual_bound=norm(A(~selected_rows,~selected_cols),'fro') ...
            +correction_bound;
        reached=(residual_bound<=target);
    end
    C=A(:,J); R=A(I,:);
    U=speye(count);
    T=sparse((1:count)',(1:count)',d,count,count);
    info=struct('selected_rows',I,'selected_columns',J,'pivot_values',d, ...
        'count',count,'relative_tolerance',relative_tolerance, ...
        'matrix_frobenius_norm',nA,'absolute_error_bound',residual_bound, ...
        'relative_error_bound',residual_bound/max(nA,realmin), ...
        'correction_bound',correction_bound,'reached_target',reached, ...
        'certificate','triangle bound for induced-matching CUR, exact arithmetic');
    if reached
        info.reason='requested error bound attained';
    else
        info.reason='greedy induced matching exhausted; requested error bound not attained';
    end
end
