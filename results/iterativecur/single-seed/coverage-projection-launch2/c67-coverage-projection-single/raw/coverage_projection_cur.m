function [C,U,T,R,info] = coverage_projection_cur(A,relative_tolerance,block_size,max_it)
% Experimental support-coverage selection followed by global projection CUR.
% Each successful block adds exactly block_size original rows and columns.
% A deficient update is an explicit failure, not a truncated or padded block.
% The certificate is an exact-arithmetic bound evaluated in double precision.
    validateattributes(A,{'double'},{'2d','real','finite'});
    if ~issparse(A), error('CoverageProjectionCUR:Input','Require sparse A.'); end
    validateattributes(relative_tolerance,{'double'},{'scalar','finite','>',0,'<',1});
    validateattributes(block_size,{'numeric'},{'scalar','integer','positive'});
    validateattributes(max_it,{'numeric'},{'scalar','integer','nonnegative'});
    [m,n]=size(A); nA=norm(A,'fro');
    if nA==0, error('CoverageProjectionCUR:Input','Require a nonzero matrix.'); end
    if max_it==0, max_blocks=floor(min(m,n)/(3*block_size)); else, max_blocks=max_it; end
    if max_blocks<1 || max_blocks*block_size>min(m,n)
        error('CoverageProjectionCUR:Cap','Invalid block cap.');
    end
    weights=(A/nA).^2; weightsT=weights';
    row_energy=full(sum(weights,2)); column_energy=full(sum(weights,1))';
    P=false(m,1); Q=false(n,1);
    I=zeros(1,0); J=zeros(1,0); X=sparse(0,n); Z=sparse(0,m);
    history=struct('count',{},'rows',{},'columns',{},'cover_rows',{}, ...
        'cover_columns',{},'relative_bound',{},'relative_ideal_bound',{}, ...
        'relative_column_id_defect',{},'relative_row_id_defect',{},'relative_uncovered_norm',{}, ...
        'column_update_relative_defect',{},'row_update_relative_defect',{});
    reached=false; bound=nA; ideal_bound=nA; completed=0; ec=NaN; er=NaN;
    reason='block cap reached without requested certificate';
    failed_update=struct();
    for step=1:max_blocks
        oldP=P; oldQ=Q;
        for k=1:block_size
            [row_best,i]=max(row_energy); [col_best,j]=max(column_energy);
            if max(row_best,col_best)<=0
                reason='uncovered support exhausted before a complete block';
                break;
            end
            if row_best>=col_best
                [neighbors,~,values]=find(weightsT(:,i));
                active=~Q(neighbors);
                column_energy(neighbors(active))=column_energy(neighbors(active))-values(active);
                P(i)=true; row_energy(i)=-Inf;
            else
                [neighbors,~,values]=find(weights(:,j));
                active=~P(neighbors);
                row_energy(neighbors(active))=row_energy(neighbors(active))-values(active);
                Q(j)=true; column_energy(j)=-Inf;
            end
        end
        newP=find(P & ~oldP); newQ=find(Q & ~oldQ);
        if numel(newP)+numel(newQ)~=block_size
            P=oldP; Q=oldQ; break;
        end
        % M_new-M_old=L*V: new rows first, then new columns outside P_new.
        p=numel(newP); q=numel(newQ);
        Lrows=sparse(newP,1:p,ones(1,p),m,p);
        Lcols=A(:,newQ); Lcols(P,:)=0;
        Vrows=A(newP,:); Vrows(:,oldQ)=0;
        Vcols=sparse(1:q,newQ,ones(1,q),q,n);
        L=[Lrows,Lcols]; V=[Vrows;Vcols];
        [newJ,newX,col_audit]=extend_id(L,V,J,X,block_size);
        [newI,newZ,row_audit]=extend_id(V',L',I,Z,block_size);
        if ~col_audit.full_block || ~row_audit.full_block
            failed_update=struct('block',step,'columns',col_audit,'rows',row_audit, ...
                'cover_rows',find(P),'cover_columns',find(Q));
            reason='rank-deficient ID update; exact block not available';
            P=oldP; Q=oldQ; break;
        end
        J=newJ; I=newI; X=newX; Z=newZ; completed=step;
        remainder_columns=true(1,n); remainder_columns(J)=false;
        remainder_rows=true(1,m); remainder_rows(I)=false;
        xoff=norm(X(:,remainder_columns),'fro'); zoff=norm(Z(:,remainder_rows),'fro');
        % Direct norm avoids subtracting almost all of the input energy.
        uncovered=norm(A(~P,~Q),'fro');
        ideal_bound=uncovered*sqrt(2+xoff^2+zoff^2); bound=ideal_bound;
        ec=NaN; er=NaN;
        if ideal_bound<=relative_tolerance*nA
            % Include accumulated interpolation defects, not just the local
            % QR residuals. Construct the mask by retaining actual nonzeros.
            [ai,aj,av]=find(A); retained=P(ai) | Q(aj);
            M=sparse(ai(retained),aj(retained),av(retained),m,n);
            ec=norm(M-M(:,J)*X,'fro');
            er=norm(M-Z'*M(I,:),'fro');
            bound=hypot(ec+uncovered*sqrt(1+xoff^2), ...
                        er+uncovered*sqrt(1+zoff^2));
        end
        history(step)=struct('count',numel(J),'rows',I,'columns',J, ...
            'cover_rows',find(P),'cover_columns',find(Q), ...
            'relative_bound',bound/nA,'relative_ideal_bound',ideal_bound/nA, ...
            'relative_column_id_defect',ec/nA,'relative_row_id_defect',er/nA, ...
            'relative_uncovered_norm',uncovered/nA, ...
            'column_update_relative_defect',col_audit.relative_defect, ...
            'row_update_relative_defect',row_audit.relative_defect);
        fprintf('Coverage block: count=%d bound=%.16g uncovered=%.16g\n',numel(J),bound/nA,uncovered/nA);
        if bound<=relative_tolerance*nA
            reached=true; reason='requested projection error bound attained'; break;
        end
    end
    C=A(:,J); R=A(I,:); r=numel(J); T=speye(r); U=zeros(r,r);
    core_valid=true; normal_defect=NaN;
    if r>0
        cn=sqrt(full(sum(C.^2,1))); rn=sqrt(full(sum(R.^2,2)));
        Cn=C*spdiags((1./cn)',0,r,r); Rn=spdiags(1./rn,0,r,r)*R;
        Gc=full(Cn'*Cn); Gr=full(Rn*Rn');
        [Lc,pc]=chol(Gc,'lower'); [Lr,pr]=chol(Gr,'lower');
        if pc~=0 || pr~=0
            core_valid=false; reached=false;
            reason='normalized Gram Cholesky failed; projection core not returned';
        else
            cross=full(Cn'*A*Rn');
            left=Lc'\(Lc\cross);
            normalized_core=(Lr'\(Lr\left'))';
            normal_defect=norm(Gc*normalized_core*Gr-cross,'fro')/max(norm(cross,'fro'),realmin);
            core=bsxfun(@rdivide,bsxfun(@rdivide,normalized_core,cn'),rn');
            U=core';
        end
    end
    info=struct('selected_rows',I,'selected_columns',J,'count',r, ...
        'block_size',block_size,'max_blocks',max_blocks,'completed_blocks',completed, ...
        'relative_tolerance',relative_tolerance,'matrix_frobenius_norm',nA, ...
        'absolute_error_bound',bound,'relative_error_bound',bound/nA, ...
        'absolute_ideal_error_bound',ideal_bound,'relative_ideal_error_bound',ideal_bound/nA, ...
        'absolute_column_id_defect',ec,'absolute_row_id_defect',er, ...
        'reached_target',reached,'reason',reason,'history',history, ...
        'cover_rows',find(P),'cover_columns',find(Q),'column_interpolation',X, ...
        'transposed_row_interpolation',Z,'failed_update',failed_update, ...
        'core_valid',core_valid,'relative_normal_equation_defect',normal_defect, ...
        'certificate','coverage and interpolation bound including accumulated ID defects; exact-arithmetic inequality evaluated in double precision');
end

function [indices_next,coefficients_next,audit]=extend_id(L,V,indices,coefficients,b)
% M_new=M_old+L*V, M_old=M_old(:,indices)*coefficients.
% QR is applied only on active supports of the rank-b residual update.
    indices_next=indices; coefficients_next=coefficients;
    audit=struct('full_block',false,'relative_defect',NaN,'minimum_qr_pivot',0, ...
        'rank_threshold',NaN,'active_rows',0,'active_columns',0);
    active_rows=find(any(L,2));
    residual=V-V(:,indices)*coefficients;
    residual(:,indices)=0; % Exact identity columns of the maintained ID.
    active_columns=find(any(residual,1));
    audit.active_rows=numel(active_rows); audit.active_columns=numel(active_columns);
    if numel(active_rows)<b || numel(active_columns)<b, return; end
    [~,smallR]=qr(full(L(active_rows,:)),0);
    G=smallR*full(residual(:,active_columns));
    [~,Rg,pivots]=qr(G,'vector');
    diagonal=abs(diag(Rg(:,1:b)));
    threshold=max(size(G))*eps*norm(Rg,'inf');
    audit.minimum_qr_pivot=min(diagonal); audit.rank_threshold=threshold;
    if any(~isfinite(diagonal)) || min(diagonal)<=threshold, return; end
    K=active_columns(pivots(1:b));
    local=zeros(b,numel(active_columns));
    local(:,pivots)=Rg(:,1:b)\Rg;
    local(:,pivots(1:b))=eye(b); % Preserve defining interpolation identities.
    audit.relative_defect=norm(G-G(:,pivots(1:b))*local,'fro')/max(norm(G,'fro'),realmin);
    extension=sparse(b,size(V,2)); extension(:,active_columns)=sparse(local);
    coefficients_next=[coefficients-coefficients(:,K)*extension;extension];
    indices_next=[indices,reshape(K,1,[])];
    coefficients_next(:,indices_next)=speye(numel(indices_next));
    audit.full_block=true;
end
