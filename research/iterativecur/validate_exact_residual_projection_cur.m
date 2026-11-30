function validate_exact_residual_projection_cur()
% Algebra checks only; these are not benchmark observations.
    rng(17,'twister');
    A = randn(31,27); b=4;
    I = [2,7,15]; J = [1,8,13];
    C=A(:,J); R=A(I,:); K=randn(3,3);
    E=A-C*K*R;
    jj=[3,5,11,17]; ii=[4,9,20,25];
    B=E(:,jj); F=E(ii,:);
    [QB,TB]=qr(B,0); [QF,TF]=qr(F',0);
    H=QB'*(A*QF)-((QB'*C)*K)*(R*QF);
    X=(TB\H)/TF';
    D=QB*H*QF';
    assert(norm(D-B*X*F,'fro')<1e-10*norm(D,'fro'));
    assert(norm(X-pinv(B)*E*pinv(F),'fro')<1e-10*norm(X,'fro'));
    Enew=E-D;
    assert(abs(norm(E,'fro')^2-norm(Enew,'fro')^2-norm(H,'fro')^2) ...
        <1e-10*norm(E,'fro')^2);
    LB=[-K*R(:,jj);eye(b)]; RF=[-C(ii,:)*K,eye(b)];
    Knew=LB*X*RF; Knew(1:3,1:3)=Knew(1:3,1:3)+K;
    Cnew=A(:,[J,jj]); Rnew=A([I,ii],:);
    assert(norm(A-Cnew*Knew*Rnew-Enew,'fro')<1e-10*norm(Enew,'fro'));
    G=randn(9,31); GA=G*A;
    assert(norm(GA-GA(:,[J,jj])*Knew*Rnew-G*Enew,'fro') ...
        <1e-10*norm(G*Enew,'fro'));
    fprintf('Exact residual projection algebra checks passed.\n');
end
