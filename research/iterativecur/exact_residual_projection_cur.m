function [errors,C,U,T,R,history] = exact_residual_projection_cur(A,b,threshold,max_it)
% Experimental CUR with exact least-squares residual block corrections.
% Columns and rows use the author's LUPP selection. Each selected residual
% block is coupled by its Frobenius-optimal core rather than interpolation.
% All construction, including final conversion, belongs inside the timer.
    [m,n] = size(A);
    naive_maxit = floor(min(m,n)/(3*b));
    if max_it == 0
        maxit = naive_maxit;
    else
        maxit = max_it;
    end
    G = randn(ceil(1.1*b),m)/sqrt(ceil(1.1*b));
    S2 = randn(n,10)/sqrt(10);
    GA = G*A;
    clear G;
    Res = GA;
    I = zeros(b*maxit,1); J = zeros(b*maxit,1);
    is = 1; js = 1;
    C = A(:,[]); R = A([],:); K = zeros(0,0);
    errors = zeros(maxit,1);
    history = zeros(maxit,3); % count, stopping estimate, exact decrease
    for it = 1:maxit
        oldr = size(K,1);
        [J,js] = idx_LU(Res,b,J,js);
        jj = J((it-1)*b+1:it*b);
        B = full(A(:,jj) - C*(K*R(:,jj)));
        [I,is] = idx_LU(B',b,I,is);
        ii = I((it-1)*b+1:it*b);
        F = full(A(ii,:) - (C(ii,:)*K)*R);
        [QB,TB] = qr(B,0);
        [QF,TF] = qr(F',0);
        H = QB'*(A*QF) - ((QB'*C)*K)*(R*QF);
        % B*X*F = QB*H*QF' is the unique projected matrix, provided
        % B and F have full column/row rank. No rank truncation is used.
        X = (TB\H)/TF';
        LB = [-K*R(:,jj); eye(b)];
        RF = [-C(ii,:)*K, eye(b)];
        Knew = LB*X*RF;
        Knew(1:oldr,1:oldr) = Knew(1:oldr,1:oldr)+K;
        K = Knew;
        C = A(:,J(1:it*b)); R = A(I(1:it*b),:);
        Res = GA-(GA(:,J(1:it*b))*K)*R;
        errors(it) = norm(Res*S2,'fro');
        history(it,:) = [it*b,errors(it),norm(H,'fro')^2];
        fprintf('exact residual projection: count=%d estimate=%.16g decrease=%.16g\n', ...
            it*b,errors(it),history(it,3));
        if ~isfinite(errors(it)) || any(~isfinite(K(:)))
            error('ExactResidualProjection:Nonfinite','Nonfinite core or residual.');
        end
        if errors(it)<threshold && maxit==naive_maxit
            errors=errors(1:it); history=history(1:it,:);
            break;
        end
    end
    % Original BigNormCUR evaluates C*(T\(U'*R)).
    U = K'; T = eye(size(K,1));
end
