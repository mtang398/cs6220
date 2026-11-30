function validate_induced_matching_cur()
% Algebra and explicit failure cases. No timing or benchmark evidence.
    D=diag([20,-15]);
    B=[0.2,-0.1;0.1,0.3;-0.2,0.1];
    F=[0.1,0.2,-0.1,0.1,0; -0.1,0.1,0.2,0,-0.1];
    H=[0.03,0.02,0,0.01,0; 0,0.02,0.01,0,0.01; 0.01,0,0.01,0.02,0];
    A0=sparse([D,F;B,H]);
    rp=[4,1,5,2,3]; cp=[6,3,2,7,1,5,4];
    A=A0(rp,cp); % Rectangular, nonsymmetric, and useful pivots off diagonal.
    [C,U,T,R,info]=induced_matching_cur(A,0.01);
    assert(info.reached_target && info.count==2);
    I=info.selected_rows; J=info.selected_columns;
    assert(isequal(C,A(:,J)) && isequal(R,A(I,:)));
    assert(isequal(A(I,J),T));
    approx=C*(T\(U'*R)); E=A-approx;
    assert(norm(E,'fro')<=info.absolute_error_bound+1e-12);
    assert(norm(E,'fro')<=0.01*norm(A,'fro')+1e-12);
    K=setdiff(1:size(A,1),I); L=setdiff(1:size(A,2),J);
    expected=sparse(size(A,1),size(A,2));
    expected(K,L)=A(K,L)-A(K,J)*(T\A(I,L));
    assert(norm(E-expected,'fro')<1e-12);
    re=full(sum(A.^2,2)); ce=full(sum(A.^2,1))';
    remaining=norm(A,'fro')^2-sum(re(I))-sum(ce(J))+sum(info.pivot_values.^2);
    assert(abs(remaining-norm(A(K,L),'fro')^2)<1e-10);
    % Removing input permutations leaves the represented approximation unchanged.
    [C0,U0,T0,R0,info0]=induced_matching_cur(A0,0.01);
    approx0=C0*(T0\(U0'*R0));
    assert(info0.count==info.count);
    assert(norm(approx-approx0(rp,cp),'fro')<1e-12);
    % Dense support permits just one pivot; the conservative bound can fail.
    [~,~,~,~,info]=induced_matching_cur(sparse([1,2,3;4,5,7]),1e-8);
    assert(~info.reached_target && info.count==1);
    % Zero diagonal is admissible: the pivots need not be principal.
    A=sparse([0,2,0;3,0,0]);
    [C,U,T,R,info]=induced_matching_cur(A,1e-12);
    assert(info.reached_target && info.count==2);
    assert(norm(A-C*(T\(U'*R)),'fro')==0);
    % Large pivots must not cancel the nonpivot column/row energies.
    A=sparse([1e12,1;1,0]);
    [~,~,~,~,info]=induced_matching_cur(A,1e-26);
    assert(info.correction_bound>0 && ~info.reached_target);
    for dims={[3,5],[0,5],[3,0],[0,0]}
        shape=dims{1}; A=sparse(shape(1),shape(2));
        [C,U,T,R,info]=induced_matching_cur(A,0.01);
        assert(info.reached_target && info.count==0 && info.absolute_error_bound==0);
        assert(isequal(size(C),[shape(1),0]) && isequal(size(R),[0,shape(2)]));
        assert(isequal(size(U),[0,0]) && isequal(size(T),[0,0]));
    end
    caught=false;
    try
        induced_matching_cur(eye(2),0.1);
    catch err
        caught=strcmp(err.identifier,'InducedMatchingCUR:Input');
    end
    assert(caught);
    fprintf('Induced matching CUR algebra checks passed.\n');
end
