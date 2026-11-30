function validate_factorized_coverage_cur()
% Small algebra tests only; no benchmark input or timing comparison.
    D=spdiags([10;9;8;7;6;5;4;3;zeros(16,1)],0,24,24);
    compare_explicit(D,0.3,4,0,true);
    A=sparse([10,0,0,0,0,0;9,0,0,0,0,0;0,-8,0,0,0,0; ...
        0,0,7,0,0,0;0,0,0,0,0.1,0;0,0,0,0,0,0.01]);
    compare_explicit(A,0.02,2,2,true);
    % Fixed-cap result remains valid even when the requested tolerance fails.
    compare_explicit(D,1e-12,2,2,false);
    % Rectangular, signed, overlapping supports with distinct energy priorities.
    B=sparse([19,2,0,0,0,0,0,0;0,15,-1,0,0,0,0,0; ...
        0,0,11,3,0,0,0,0;0,0,0,8,-2,0,0,0; ...
        0,0,0,0,5,1,0,0;0,0,0,0,0,2,0.4,0.1]);
    compare_explicit(B,1e-12,2,2,false);
    % Empty coordinates must not expand the dense residual-panel width.
    padded=sparse(200,300); padded(1:size(B,1),1:size(B,2))=B;
    compare_explicit(padded,1e-12,2,2,false);
    [~,~,~,~,bad]=factorized_coverage_cur(sparse(ones(6)),0.1,2,1);
    assert(~bad.reached_target && bad.count==0 && ~isempty(fieldnames(bad.failed_update)));
    fprintf('Factorized coverage CUR: mask, implicit IDs, trace norms, nested selections, and cap checks passed.\n');
end

function compare_explicit(A,tol,b,maxit,should_pass)
    [C,U,T,R,f]=factorized_coverage_cur(A,tol,b,maxit);
    [~,~,~,~,e]=coverage_projection_cur(A,tol,b,maxit);
    assert(f.core_valid && isempty(fieldnames(f.failed_update)));
    assert(f.reached_target==should_pass);
    assert(isequal(f.selected_rows,e.selected_rows) && isequal(f.selected_columns,e.selected_columns));
    I=f.selected_rows; J=f.selected_columns; r=f.count;
    M=A; op=true(size(A,1),1); oq=true(size(A,2),1);
    op(f.cover_rows)=false; oq(f.cover_columns)=false; M(op,oq)=0;
    assert(norm(M-f.mask_left_factor*f.mask_right_factor,'fro')<=1e-13*norm(A,'fro'));
    assert(nnz(f.mask_left_factor)+nnz(f.mask_right_factor)==nnz(M)+r);
    X=f.column_id.inverse*f.column_id.basis; X(:,J)=eye(r);
    Z=f.row_id.inverse*f.row_id.basis; Z(:,I)=eye(r);
    oc=true(1,size(A,2)); oc(J)=false; or=true(1,size(A,1)); or(I)=false;
    ec=norm(M-M(:,J)*X,'fro'); er=norm(M-Z'*M(I,:),'fro');
    assert(abs(norm(X(:,oc),'fro')-f.column_off_norm)<=1e-10*max(1,f.column_off_norm));
    assert(abs(norm(Z(:,or),'fro')-f.row_off_norm)<=1e-10*max(1,f.row_off_norm));
    % Separate rounded products need absolute slack near machine precision.
    if should_pass
        assert(abs(ec-f.absolute_column_id_defect)<=1e-12*norm(A,'fro'));
        assert(abs(er-f.absolute_row_id_defect)<=1e-12*norm(A,'fro'));
    else
        assert(isnan(f.absolute_column_id_defect) && isnan(f.absolute_row_id_defect));
    end
    actual=norm(A-C*(T\(U'*R)),'fro')/norm(A,'fro');
    assert(actual<=f.relative_error_bound+1e-11);
    if should_pass, assert(actual<=tol); else, assert(f.count==b*maxit); end
    for k=1:numel(f.history)
        h=f.history(k); assert(h.count==k*b);
        assert(isequal(h.rows,I(1:k*b)) && isequal(h.columns,J(1:k*b)));
        assert(numel(unique(h.rows))==k*b && numel(unique(h.columns))==k*b);
        assert(h.column_candidate_width<=nnz(any(A,1)));
        assert(h.row_candidate_width<=nnz(any(A,2)));
        assert(h.column_panel_width<=h.column_candidate_width);
        assert(h.row_panel_width<=h.row_candidate_width);
    end
end
