function validate_component_moment_cur()
% Small algebraic checks only, not additional experimental benchmarks.
    A=spdiags([10;9;8;7;6;5;4;3;zeros(16,1)],0,24,24);
    [C,U,T,R,info]=component_moment_cur(A,0.3,4,0);
    assert(info.reached_target && info.count==8 && info.completed_blocks==2);
    assert(all(info.component_sizes==1));
    check_output(A,C,U,T,R,info);

    % Each coupled 2-by-2 block needs both pivots. A singleton intersection
    % leaves residual norm 2 per block, whereas the component core is exact.
    W=sparse([1,1;1,-1]);
    A=blkdiag(W,W,1e-4*speye(8));
    [C,U,T,R,info]=component_moment_cur(A,1e-3,2,2);
    assert(info.reached_target && info.count==4 && all(info.component_sizes==2));
    check_output(A,C,U,T,R,info);
    oldI=[1,3]; oldJ=[1,3]; oldCore=A(oldI,oldJ);
    singleton_error=norm(A-A(:,oldJ)*(oldCore\A(oldI,:)),'fro')/norm(A,'fro');
    assert(singleton_error>0.999);

    % The third pivot merges two earlier components. Rectangular dimensions,
    % signed nonsymmetric couplings and nontrivial QR updates are exercised.
    A=sparse([4,2,0,0,0;1,-3,1,0,0;0,2,5,0,0; ...
              0,0,0,0.01,0;0,0,0,0,0.001;0,0,0,0,0]);
    [C,U,T,R,info]=component_moment_cur(A,0.01,3,1);
    assert(info.reached_target && info.count==3 && isequal(info.component_sizes,3));
    check_output(A,C,U,T,R,info);

    % A singular border must not become a completed rank-two block.
    [~,~,~,~,info]=component_moment_cur(sparse(ones(6)),0.1,2,1);
    assert(~info.reached_target && info.count==0 && info.completed_blocks==0);
    assert(info.attempted_count==1 && info.rejected_numerical_rank>0);
    assert(~isempty(fieldnames(info.failed_update)));

    % Capacity rejection preserves the last complete block and reports that
    % a further full block was unavailable, rather than padding indices.
    A=blkdiag(sparse([4,2,0;1,-3,1;0,2,5]),sparse(5,5));
    [C,U,T,R,info]=component_moment_cur(A,1e-8,2,2);
    assert(~info.reached_target && info.count==2 && info.completed_blocks==1);
    assert(info.rejected_component_capacity>0 && ~isempty(fieldnames(info.failed_update)));
    check_output(A,C,U,T,R,info);
    % Finite entries can still have an overflowing Frobenius norm.
    rejected=false;
    try
        component_moment_cur(1e308*speye(6),0.1,2,1);
    catch err
        rejected=strcmp(err.identifier,'ComponentMomentCUR:Input');
    end
    assert(rejected);
    % Signed rectangular exterior panels, shared exterior neighbors across
    % initially disconnected components, and rank-deficient Gram matrices.
    A=sparse([20,0,2,1,0;0,-18,3,0,1;1,2,15,0,0; ...
              1,2,0,0,0;2,4,0,0,0;0,0,0,0.01,0]);
    [C,U,T,R,info]=component_moment_cur(A,1e-8,3,1);
    assert(info.count==3 && max(info.component_sizes)==3);
    check_output(A,C,U,T,R,info);
    % First two selected components share exterior neighbors. The third
    % diagonal pivot merges them; both final exterior Gram matrices have rank 1.
    A=sparse([10,0,2,3;0,9,4,5;6,7,8,1;1,2,3,0]);
    [C,U,T,R,info]=component_moment_cur(A,1e-8,3,1);
    assert(isequal(info.selected_rows,[1,2,3]) && isequal(info.selected_columns,[1,2,3]));
    check_output(A,C,U,T,R,info);
    % Large selected diagonal entries must not be subtracted from a full
    % global Gram matrix to recover tiny exterior moments.
    A=sparse([1e12,1,1e-3,0;2,9e11,0,1e-3;1e-3,0,0,0;0,1e-3,0,0]);
    [C,U,T,R,info]=component_moment_cur(A,1e-8,2,1);
    assert(info.count==2);
    check_output(A,C,U,T,R,info);
    fprintf('Component moment CUR algebra, maintained moments and failure checks passed.\n');
end

function check_output(A,C,U,T,R,info)
    r=info.count; W=A(info.selected_rows,info.selected_columns);
    assert(info.core_valid && istriu(T));
    assert(norm(W-U*T,'fro')<=1e-11*max(norm(W,'fro'),1));
    assert(norm(U'*U-speye(r),'fro')<=1e-11*max(r,1));
    actual=norm(A-C*(T\(U'*R)),'fro')/norm(A,'fro');
    assert(actual<=info.relative_error_bound+1e-11);
    assert(sum(info.component_sizes)==r && all(info.component_sizes<=info.block_size));
    labels=zeros(1,r);
    for k=1:numel(info.component_positions), labels(info.component_positions{k})=k; end
    [wi,wj,~]=find(W);
    assert(all(labels(wi)==labels(wj)));
    outsideI=true(size(A,1),1); outsideI(info.selected_rows)=false;
    outsideJ=true(size(A,2),1); outsideJ(info.selected_columns)=false;
    for k=1:numel(info.component_positions)
        pos=info.component_positions{k};
        B=A(outsideI,info.selected_columns(pos));
        F=A(info.selected_rows(pos),outsideJ);
        moments=info.component_exterior_grams{k};
        exactB=full(B'*B); exactF=full(F*F');
        assert(all(abs(moments.B(:)-exactB(:))<=moments.error_B(:)+1e-12*max(norm(exactB,'fro'),1)));
        assert(all(abs(moments.F(:)-exactF(:))<=moments.error_F(:)+1e-12*max(norm(exactF,'fro'),1)));
        direct=norm(full(B)*(full(W(pos,pos))\full(F)),'fro');
        assert(direct<=info.component_correction_norms(k)+1e-11*max(direct,1));
        if ~info.component_qr_fallback(k)
            % Raw moment equality is checked only at a tolerance compatible
            % with the explicitly accumulated moment uncertainty.
            raw=info.component_moment_norms(k);
            assert(abs(raw-direct)<=info.component_correction_norms(k)-min(raw,direct)+1e-10*max(direct,1));
        end
    end
    oldI=zeros(1,0); oldJ=zeros(1,0);
    for k=1:numel(info.history)
        h=info.history(k);
        assert(h.count==k*info.block_size && numel(h.rows)==h.count && numel(h.columns)==h.count);
        assert(isequal(h.rows(1:numel(oldI)),oldI) && isequal(h.columns(1:numel(oldJ)),oldJ));
        assert(numel(unique(h.rows))==h.count && numel(unique(h.columns))==h.count);
        oldI=h.rows; oldJ=h.columns;
    end
end
