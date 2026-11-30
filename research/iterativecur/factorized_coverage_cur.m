function [C,U,T,R,info] = factorized_coverage_cur(A,relative_tolerance,block_size,max_it)
% Coverage CUR with implicit interpolative decompositions of the sparse mask.
% M=L*V, nnz(L)+nnz(V)=nnz(M)+r. Interpolation matrices are never formed.
% Small inverse factors and Gram traces evaluate their norms and ID defects.
% Exact-arithmetic error inequalities are evaluated in ordinary double precision.
    validateattributes(A,{'double'},{'2d','real','finite'});
    if ~issparse(A), error('FactorizedCoverage:Input','Require sparse A.'); end
    validateattributes(relative_tolerance,{'double'},{'scalar','finite','>',0,'<',1});
    validateattributes(block_size,{'numeric'},{'scalar','integer','positive'});
    validateattributes(max_it,{'numeric'},{'scalar','integer','nonnegative'});
    [m,n]=size(A); nA=norm(A,'fro');
    if nA==0, error('FactorizedCoverage:Input','Require a nonzero matrix.'); end
    if max_it==0, max_blocks=floor(min(m,n)/(3*block_size)); else, max_blocks=max_it; end
    if max_blocks<1 || max_blocks*block_size>min(m,n)
        error('FactorizedCoverage:Cap','Invalid block cap.');
    end
    weights=(A/nA).^2; weightsT=weights';
    row_energy=full(sum(weights,2)); column_energy=full(sum(weights,1))';
    P=false(m,1); Q=false(n,1); I=zeros(1,0); J=zeros(1,0);
    L=sparse(m,0); V=sparse(0,n);
    col_id=empty_id(n); row_id=empty_id(m);
    history=struct('count',{},'rows',{},'columns',{},'cover_rows',{}, ...
        'cover_columns',{},'relative_bound',{},'relative_ideal_bound',{}, ...
        'relative_column_id_defect',{},'relative_row_id_defect',{}, ...
        'relative_uncovered_norm',{},'column_off_norm',{},'row_off_norm',{}, ...
        'mask_factor_nnz',{},'column_panel_width',{},'row_panel_width',{}, ...
        'column_candidate_width',{},'row_candidate_width',{});
    reached=false; bound=nA; ideal_bound=nA; completed=0;
    ec=NaN; er=NaN; xoff=NaN; yoff=NaN;
    reason='block cap reached without requested certificate'; failed_update=struct();
    for step=1:max_blocks
        oldP=P; oldQ=Q;
        for k=1:block_size
            [rb,i]=max(row_energy); [cb,j]=max(column_energy);
            if max(rb,cb)<=0
                reason='uncovered support exhausted before a complete block'; break;
            end
            if rb>=cb
                [neighbors,~,values]=find(weightsT(:,i)); active=~Q(neighbors);
                column_energy(neighbors(active))=column_energy(neighbors(active))-values(active);
                P(i)=true; row_energy(i)=-Inf;
            else
                [neighbors,~,values]=find(weights(:,j)); active=~P(neighbors);
                row_energy(neighbors(active))=row_energy(neighbors(active))-values(active);
                Q(j)=true; column_energy(j)=-Inf;
            end
        end
        newP=find(P & ~oldP); newQ=find(Q & ~oldQ);
        if numel(newP)+numel(newQ)~=block_size, P=oldP; Q=oldQ; break; end
        p=numel(newP); q=numel(newQ);
        left_rows=sparse(newP,1:p,ones(1,p),m,p);
        left_cols=A(:,newQ); left_cols(P,:)=0;
        right_rows=A(newP,:); right_rows(:,oldQ)=0;
        right_cols=sparse(1:q,newQ,ones(1,q),q,n);
        updateL=[left_rows,left_cols]; updateV=[right_rows;right_cols];
        [newJ,ca]=extend_indices(updateL,updateV,J,col_id,block_size);
        [newI,ra]=extend_indices(updateV',updateL',I,row_id,block_size);
        if ~ca.full_block || ~ra.full_block
            failed_update=struct('block',step,'columns',ca,'rows',ra);
            reason='rank-deficient residual update; exact block not available';
            P=oldP; Q=oldQ; break;
        end
        [newL,newV]=mask_factors(A,P,Q);
        new_col=implicit_id(newV,newJ); new_row=implicit_id(newL',newI);
        if ~new_col.valid || ~new_row.valid
            failed_update=struct('block',step,'column_skeleton_valid',new_col.valid, ...
                'row_skeleton_valid',new_row.valid);
            reason='rank-deficient covered-matrix skeleton';
            P=oldP; Q=oldQ; break;
        end
        L=newL; V=newV; col_id=new_col; row_id=new_row;
        I=newI; J=newJ; completed=step;
        % M=(L*diag(column-ID row scales))*column-ID basis.
        % M'=(V'*diag(row-ID row scales))*row-ID basis.
        [xoff,col_gram,cvalid]=id_off_norm(col_id,J);
        [yoff,row_gram,rvalid]=id_off_norm(row_id,I);
        uncovered=norm(A(~P,~Q),'fro');
        ideal_bound=uncovered*sqrt(2+xoff^2+yoff^2);
        bound=ideal_bound; ec=NaN; er=NaN;
        if ~cvalid || ~rvalid
            bound=Inf;
        elseif ideal_bound<=relative_tolerance*nA
            % As in the explicit-ID constructor, evaluate ID defects only
            % when the preliminary bound could permit acceptance.
            col_left=L*spdiags(col_id.scales,0,numel(J),numel(J));
            row_left=V'*spdiags(row_id.scales,0,numel(I),numel(I));
            [ec,cvalid]=id_defect(col_left,col_id,col_gram);
            [er,rvalid]=id_defect(row_left,row_id,row_gram);
            bound=hypot(ec+uncovered*sqrt(1+xoff^2),er+uncovered*sqrt(1+yoff^2));
            if ~cvalid || ~rvalid, bound=Inf; end
        end
        history(step)=struct('count',numel(J),'rows',I,'columns',J, ...
            'cover_rows',find(P),'cover_columns',find(Q),'relative_bound',bound/nA, ...
            'relative_ideal_bound',ideal_bound/nA,'relative_column_id_defect',ec/nA, ...
            'relative_row_id_defect',er/nA,'relative_uncovered_norm',uncovered/nA, ...
            'column_off_norm',xoff,'row_off_norm',yoff,'mask_factor_nnz',nnz(L)+nnz(V), ...
            'column_panel_width',ca.active_columns,'row_panel_width',ra.active_columns, ...
            'column_candidate_width',ca.candidate_columns,'row_candidate_width',ra.candidate_columns);
        fprintf('Factorized coverage block: count=%d bound=%.16g uncovered=%.16g\n', ...
            numel(J),bound/nA,uncovered/nA);
        if isfinite(bound) && bound<=relative_tolerance*nA
            reached=true; reason='requested projection error bound attained'; break;
        end
    end
    % Complete projection core, in the original author C*(T\(U'*R)) interface.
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
            cross=full(Cn'*A*Rn'); left=Lc'\(Lc\cross);
            normalized_core=(Lr'\(Lr\left'))';
            normal_defect=norm(Gc*normalized_core*Gr-cross,'fro')/max(norm(cross,'fro'),realmin);
            U=bsxfun(@rdivide,bsxfun(@rdivide,normalized_core,cn'),rn')';
            if any(~isfinite(U(:)))
                core_valid=false; reached=false; reason='nonfinite projection core';
            end
        end
    end
    info=struct('selected_rows',I,'selected_columns',J,'count',r, ...
        'block_size',block_size,'max_blocks',max_blocks,'completed_blocks',completed, ...
        'relative_tolerance',relative_tolerance,'matrix_frobenius_norm',nA, ...
        'absolute_error_bound',bound,'relative_error_bound',bound/nA, ...
        'absolute_ideal_error_bound',ideal_bound,'relative_ideal_error_bound',ideal_bound/nA, ...
        'absolute_column_id_defect',ec,'absolute_row_id_defect',er, ...
        'column_off_norm',xoff,'row_off_norm',yoff,'reached_target',reached,'reason',reason, ...
        'history',history,'cover_rows',find(P),'cover_columns',find(Q), ...
        'mask_left_factor',L,'mask_right_factor',V,'column_id',col_id,'row_id',row_id, ...
        'failed_update',failed_update,'core_valid',core_valid, ...
        'relative_normal_equation_defect',normal_defect, ...
        'certificate','coverage and implicit-ID Gram-trace bound with ID defects; exact arithmetic evaluated in double precision');
end

function id=empty_id(n)
    id=struct('basis',sparse(0,n),'inverse',zeros(0),'scales',zeros(0,1), ...
        'skeleton',zeros(0),'valid',true,'minimum_qr_pivot',NaN,'rank_threshold',NaN);
end

function [L,V]=mask_factors(A,P,Q)
    [m,n]=size(A); ip=find(P); jq=find(Q); p=numel(ip); q=numel(jq);
    tail=A(:,jq); tail(P,:)=0;
    L=[sparse(ip,1:p,ones(1,p),m,p),tail];
    V=[A(ip,:);sparse(1:q,jq,ones(1,q),q,n)];
end

function id=implicit_id(basis,indices)
% Row equilibration changes the factor coordinates, not interpolation.
    r=size(basis,1); id=empty_id(size(basis,2)); id.valid=false;
    scales=sqrt(full(sum(basis.^2,2)));
    if any(~isfinite(scales)) || any(scales==0), return; end
    basis=spdiags(1./scales,0,r,r)*basis; K=full(basis(:,indices));
    [Q,R,p]=qr(K,'vector'); diagonal=abs(diag(R));
    threshold=r*eps*norm(R,'inf');
    id.minimum_qr_pivot=min(diagonal); id.rank_threshold=threshold;
    if any(~isfinite(diagonal)) || min(diagonal)<=threshold, return; end
    B=zeros(r); B(p,:)=R\Q';
    if any(~isfinite(B(:))), return; end
    id.basis=basis; id.inverse=B; id.scales=scales; id.skeleton=K; id.valid=true;
end

function [indices_next,audit]=extend_indices(L,V,indices,id,b)
    indices_next=indices;
    audit=struct('full_block',false,'minimum_qr_pivot',0,'rank_threshold',NaN, ...
        'active_rows',0,'active_columns',0,'candidate_columns',0);
    % Outside this exact union both V and the old basis vanish, hence so
    % does the residual. Restrict BEFORE either dense matrix product.
    candidates=union(find(any(V,1)),find(any(id.basis,1)));
    audit.candidate_columns=numel(candidates);
    residual=full(V(:,candidates));
    if ~isempty(indices)
        % Parenthesization is essential: form only a b-by-r intermediate.
        residual=residual-(V(:,indices)*id.inverse)*id.basis(:,candidates);
    end
    [present,locations]=ismember(indices,candidates);
    assert(all(present),'Existing skeleton columns must occur in the factor support.');
    residual(:,locations)=0; % Conceptual ID has exact identity columns.
    active_rows=find(any(L,2)); keep=find(any(residual,1));
    active_columns=candidates(keep); residual=residual(:,keep);
    audit.active_rows=numel(active_rows); audit.active_columns=numel(active_columns);
    if numel(active_rows)<b || numel(active_columns)<b, return; end
    [~,RL]=qr(full(L(active_rows,:)),0);
    G=RL*residual; [~,RG,p]=qr(G,'vector');
    diagonal=abs(diag(RG(:,1:b))); threshold=max(size(G))*eps*norm(RG,'inf');
    audit.minimum_qr_pivot=min(diagonal); audit.rank_threshold=threshold;
    if any(~isfinite(diagonal)) || min(diagonal)<=threshold, return; end
    indices_next=[indices,reshape(active_columns(p(1:b)),1,[])]; audit.full_block=true;
end

function [offnorm,G,valid]=id_off_norm(id,indices)
% Conceptual interpolation: X(:,indices)=I; X(:,others)=B*basis(:,others).
% Exact identity: ||Xoff||F^2=tr(B G B'). Retain G for a later defect check.
    other=true(1,size(id.basis,2)); other(indices)=false;
    outside=id.basis(:,other); G=full(outside*outside');
    G=(G+G')/2; B=id.inverse;
    off2=sum(sum((B*G).*B));
    valid=isfinite(off2) && off2>=0;
    if valid, offnorm=sqrt(off2); else, offnorm=Inf; end
end

function [defect,valid]=id_defect(left,id,G)
% ||M-M(:,indices)X||F^2=tr(GL F G F'), F=I-K B.
    B=id.inverse;
    F=eye(size(B,1))-id.skeleton*B;
    GL=full(left'*left); GL=(GL+GL')/2;
    FG=F*G*F'; defect2=sum(sum(GL.*FG'));
    valid=isfinite(defect2) && defect2>=0;
    if valid, defect=sqrt(defect2); else, defect=Inf; end
end
