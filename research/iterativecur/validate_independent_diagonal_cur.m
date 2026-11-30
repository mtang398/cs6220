function validate_independent_diagonal_cur()
% Algebra and explicit failure cases, not performance experiments.
    rng(81,'twister');
    d=[12;-11;10;-9]; B=0.1*randn(7,4);
    F=randn(7); F=(F+F')/2;
    A=sparse([diag(d),B';B,F]);
    J=1:4; C=A(:,J); R=A(J,:);
    E=full(A-C*(diag(d)\R));
    expected=zeros(11); expected(5:end,5:end)=F-B*(diag(d)\B');
    assert(norm(E-expected,'fro')<1e-12*max(1,norm(E,'fro')));
    bound=norm(F,'fro')+sum(sum(B.^2,1)'./abs(d));
    assert(norm(E,'fro')<=bound+1e-12);
    [C,U,T,R,info]=independent_diagonal_cur(A,0.5);
    J=info.selected_indices;
    W=A(J,J);
    assert(nnz(W-spdiags(diag(W),0,length(J),length(J)))==0);
    E=A-C*(T\(U'*R));
    assert(norm(E,'fro')<=info.absolute_error_bound+1e-11);
    if info.reached_target
        assert(norm(E,'fro')<=0.5*norm(A,'fro')+1e-11);
    end
    % Signed diagonal input is recovered without a positive-definite premise.
    A=spdiags([4;-3;2;0],0,4,4);
    [C,U,T,R,info]=independent_diagonal_cur(A,1e-10);
    assert(info.reached_target && info.count==3);
    assert(norm(A-C*(T\(U'*R)),'fro')==0);
    % An indefinite matrix with zero diagonal cannot use this construction.
    [~,~,~,~,info]=independent_diagonal_cur(sparse([0,1;1,0]),0.1);
    assert(~info.reached_target && info.count==0);
    % Nonzero pivots do not ensure that the error certificate is attainable.
    [~,~,~,~,info]=independent_diagonal_cur(sparse([1,10;10,-1]),0.01);
    assert(~info.reached_target && info.count==1);
    [~,~,~,~,info]=independent_diagonal_cur(sparse(3,3),0.01);
    assert(info.reached_target && info.count==0);
    fprintf('Independent diagonal CUR algebra checks passed.\n');
end
