function validate_coverage_projection_cur()
% Algebraic validation only; these small matrices are not benchmark results.
    A=spdiags([10;9;8;7;6;5;4;3;zeros(16,1)],0,24,24);
    [C,U,T,R,info]=coverage_projection_cur(A,0.3,4,0);
    assert(info.reached_target && info.count==8 && info.completed_blocks==2);
    assert(info.core_valid);
    check_id_and_blocks(A,info);
    actual=norm(A-C*(T\(U'*R)),'fro')/norm(A,'fro');
    assert(actual<=info.relative_error_bound+1e-12 && actual<=0.3);
    % Nonsymmetric signed couplings exercise rank updates on both sides.
    B=sparse([10,0,0,0,0,0;9,0,0,0,0,0;0,-8,0,0,0,0; ...
        0,0,7,0,0,0;0,0,0,0,0.1,0;0,0,0,0,0,0.01]);
    [C,U,T,R,info]=coverage_projection_cur(B,0.02,2,2);
    assert(info.reached_target && info.count==4 && info.core_valid);
    assert(~isempty(info.cover_rows) && ~isempty(info.cover_columns));
    check_id_and_blocks(B,info);
    actual=norm(B-C*(T\(U'*R)),'fro')/norm(B,'fro');
    assert(actual<=info.relative_error_bound+1e-11 && actual<=0.02);
    % An all-ones matrix has rank one: a rank-two block must fail explicitly.
    [~,~,~,~,info]=coverage_projection_cur(sparse(ones(6)),0.1,2,1);
    assert(~info.reached_target && info.count==0 && info.completed_blocks==0);
    assert(contains(info.reason,'rank-deficient'));
    assert(~isempty(fieldnames(info.failed_update)));
    fprintf('Coverage projection CUR algebra and full-block checks passed.\n');
end

function check_id_and_blocks(A,info)
    M=A; outside_rows=true(size(A,1),1); outside_columns=true(size(A,2),1);
    outside_rows(info.cover_rows)=false; outside_columns(info.cover_columns)=false;
    M(outside_rows,outside_columns)=0;
    X=info.column_interpolation; Z=info.transposed_row_interpolation;
    assert(norm(M-M(:,info.selected_columns)*X,'fro')<=1e-11*norm(A,'fro'));
    assert(norm(M-Z'*M(info.selected_rows,:),'fro')<=1e-11*norm(A,'fro'));
    assert(norm(X(:,info.selected_columns)-speye(info.count),'fro')==0);
    assert(norm(Z(:,info.selected_rows)-speye(info.count),'fro')==0);
    assert(isfinite(info.absolute_column_id_defect) && isfinite(info.absolute_row_id_defect));
    assert(info.relative_error_bound>=info.relative_ideal_error_bound-1e-13);
    oldI=zeros(1,0); oldJ=zeros(1,0);
    for k=1:numel(info.history)
        h=info.history(k);
        assert(h.count==k*info.block_size);
        assert(isequal(h.rows(1:numel(oldI)),oldI));
        assert(isequal(h.columns(1:numel(oldJ)),oldJ));
        assert(numel(unique(h.rows))==h.count && numel(unique(h.columns))==h.count);
        oldI=h.rows; oldJ=h.columns;
    end
end
