function [C,U,T,R,info] = component_moment_cur(A,relative_tolerance,block_size,max_it)
% CUR with bounded components and maintained exterior Gram moments.
% The component capacity equals block_size; there is no additional tuning
% parameter. Each accepted pair may merge touched components. Their bordered
% QR factors are updated with Givens rotations, without a global inverse.
% C=A(:,J), R=A(I,:), and A(I,J)=U*T with sparse orthogonal U and upper T.
% The component correction certificate is an exact-arithmetic inequality
% evaluated in double precision. All work below belongs to construction.
    validateattributes(A,{'double'},{'2d','real','finite'});
    if ~issparse(A), error('ComponentMomentCUR:Input','Require sparse A.'); end
    validateattributes(relative_tolerance,{'double'},{'scalar','finite','>',0,'<',1});
    validateattributes(block_size,{'numeric'},{'scalar','integer','positive'});
    validateattributes(max_it,{'numeric'},{'scalar','integer','nonnegative'});
    [m,n]=size(A); nA=norm(A,'fro');
    if ~isfinite(nA), error('ComponentMomentCUR:Input','Require a finite Frobenius norm.'); end
    if nA==0, error('ComponentMomentCUR:Input','Require a nonzero matrix.'); end
    if max_it==0, max_blocks=floor(min(m,n)/(3*block_size)); else, max_blocks=max_it; end
    max_count=max_blocks*block_size;
    if max_blocks<1 || max_count>min(m,n)
        error('ComponentMomentCUR:Cap','Invalid block cap for matrix dimensions.');
    end
    At=A';
    [edge_rows,edge_columns,edge_values]=find(A);
    [~,order]=sort(abs(edge_values),'descend');
    row_position=zeros(m,1); column_position=zeros(n,1);
    I=zeros(1,max_count); J=zeros(1,max_count);
    component_of=zeros(1,max_count); components=cell(1,max_count);
    complete_components=components; complete_component_of=component_of;
    count=0; completed=0; last_complete=0; reached=false;
    bound=nA; remaining_norm=nA; correction_sum=0;
    examined=0; rejected_capacity=0; rejected_rank=0; tested_cores=0;
    failure=struct();
    history=struct('count',{},'rows',{},'columns',{},'component_sizes',{}, ...
        'relative_bound',{},'relative_remaining_norm',{},'relative_correction_bound',{});
    reason='available entries exhausted before the next complete block';
    for edge_index=reshape(order,1,[])
        examined=examined+1;
        i=edge_rows(edge_index); j=edge_columns(edge_index);
        if row_position(i)~=0 || column_position(j)~=0, continue; end
        [neighbors,~,~]=find(A(:,j));
        row_hits=row_position(neighbors); row_hits=row_hits(row_hits~=0);
        [neighbors,~,~]=find(At(:,i));
        column_hits=column_position(neighbors); column_hits=column_hits(column_hits~=0);
        touched=unique(component_of([reshape(row_hits,1,[]),reshape(column_hits,1,[])]));
        old_positions=zeros(1,0);
        for id=reshape(touched,1,[])
            old_positions=[old_positions,components{id}.positions]; %#ok<AGROW>
        end
        if numel(old_positions)+1>block_size
            rejected_capacity=rejected_capacity+1; continue;
        end
        old_positions=sort(old_positions);
        old_size=numel(old_positions);
        Qold=zeros(old_size); Rold=zeros(old_size);
        for id=reshape(touched,1,[])
            comp=components{id};
            [~,local]=ismember(comp.positions,old_positions);
            Qold(local,local)=comp.factor_Q;
            Rold(local,local)=comp.factor_R;
        end
        column_border=full(A(I(old_positions),j));
        row_border=full(A(i,J(old_positions)));
        [Qnew,Rnew]=bordered_qr(Qold,Rold,column_border,row_border,edge_values(edge_index));
        tested_cores=tested_cores+1;
        % Standard scale-dependent floating-point rank check, not an
        % approximation tolerance or a fitted acceptance parameter.
        rank_threshold=size(Rnew,1)*eps*norm(Rnew,'inf');
        diagonal=abs(diag(Rnew));
        if any(~isfinite(diagonal)) || ~isfinite(rank_threshold) || min(diagonal)<=rank_threshold
            rejected_rank=rejected_rank+1; continue;
        end
        count=count+1; I(count)=i; J(count)=j;
        row_position(i)=count; column_position(j)=count;
        positions=[old_positions,count];
        [GB,EB,GF,EF]=merge_moments(A,At,I(1:count),J(1:count), ...
            old_positions,touched,components,row_border,column_border);
        for id=reshape(touched,1,[]), components{id}=[]; end
        components{count}=struct('positions',positions,'factor_Q',Qnew, ...
            'factor_R',Rnew,'correction_norm',NaN, ...
            'gram_B',GB,'error_B',EB,'gram_F',GF,'error_F',EF, ...
            'moment_norm',NaN,'used_qr_fallback',false);
        component_of(positions)=count;
        if mod(count,block_size)==0
            completed=completed+1;
            [bound,remaining_norm,correction_sum,components,sizes]= ...
                certificate(A,I(1:count),J(1:count),component_of(1:count),components);
            history(completed)=struct('count',count,'rows',I(1:count),'columns',J(1:count), ...
                'component_sizes',sizes,'relative_bound',bound/nA, ...
                'relative_remaining_norm',remaining_norm/nA, ...
                'relative_correction_bound',correction_sum/nA);
            last_complete=count;
            complete_components=components; complete_component_of=component_of;
            fprintf('Component CUR block: count=%d components=%d largest=%d bound=%.16g\n', ...
                count,numel(sizes),max(sizes),bound/nA);
            if bound<=relative_tolerance*nA
                reached=true; reason='requested component error bound attained'; break;
            end
        end
        if count==max_count
            reason='block cap reached without requested error bound'; break;
        end
    end
    attempted_count=count;
    if ~reached && count<max_count
        failure=struct('block',completed+1,'accepted_in_incomplete_block',count-last_complete, ...
            'required_additions',block_size,'reason',reason);
        % Keep the last complete output. Unfinished additions are recorded,
        % never presented as a full block or silently padded.
        count=last_complete; components=complete_components;
        component_of=complete_component_of;
    end
    I=I(1:count); J=J(1:count);
    ids=unique(component_of(1:count));
    component_positions=cell(1,numel(ids)); component_sizes=zeros(1,numel(ids));
    component_terms=zeros(1,numel(ids));
    moment_norms=zeros(1,numel(ids)); fallback=false(1,numel(ids));
    exterior_grams=cell(1,numel(ids));
    U=spalloc(count,count,count*block_size); T=spalloc(count,count,count*block_size);
    for k=1:numel(ids)
        comp=components{ids(k)}; pos=comp.positions;
        U(pos,pos)=sparse(comp.factor_Q); T(pos,pos)=sparse(comp.factor_R);
        component_positions{k}=pos; component_sizes(k)=numel(pos);
        component_terms(k)=comp.correction_norm;
        moment_norms(k)=comp.moment_norm; fallback(k)=comp.used_qr_fallback;
        exterior_grams{k}=struct('B',comp.gram_B,'F',comp.gram_F, ...
            'error_B',comp.error_B,'error_F',comp.error_F);
    end
    C=A(:,J); R=A(I,:);
    W=A(I,J);
    factor_defect=norm(W-U*T,'fro')/max(norm(W,'fro'),realmin);
    info=struct('selected_rows',I,'selected_columns',J,'count',count, ...
        'block_size',block_size,'component_capacity',block_size, ...
        'max_blocks',max_blocks,'completed_blocks',completed, ...
        'relative_tolerance',relative_tolerance,'matrix_frobenius_norm',nA, ...
        'absolute_error_bound',bound,'relative_error_bound',bound/nA, ...
        'absolute_remaining_norm',remaining_norm,'absolute_correction_bound',correction_sum, ...
        'reached_target',reached,'reason',reason,'history',history, ...
        'component_positions',{component_positions},'component_sizes',component_sizes, ...
        'component_correction_norms',component_terms,'failed_update',failure, ...
        'component_moment_norms',moment_norms,'component_qr_fallback',fallback, ...
        'component_exterior_grams',{exterior_grams}, ...
        'attempted_count',attempted_count,'core_valid',count>0 && isfinite(factor_defect), ...
        'relative_core_factorization_defect',factor_defect, ...
        'examined_entries',examined,'tested_cores',tested_cores, ...
        'rejected_component_capacity',rejected_capacity,'rejected_numerical_rank',rejected_rank, ...
        'numerical_rank_rule','min(abs(diag(R))) > size(R,1)*eps*norm(R,inf)', ...
        'certificate','norm(H,F)+sum local correction bounds from maintained exterior Gram moments with roundoff allowances and QR fallback');
end

function [Q,R]=bordered_qr(Qold,Rold,u,v,a)
% Existing components have disjoint supports and ascending global positions,
% so their assembled Rold is upper triangular even before a new merge.
    s=size(Rold,1); Q=blkdiag(Qold,1);
    R=[Rold,Qold'*u;v,a];
    for k=1:s
        x=R(k,k); y=R(s+1,k);
        if y==0, continue; end
        radius=hypot(x,y); cosine=x/radius; sine=y/radius;
        upper=R(k,k:end); lower=R(s+1,k:end);
        R(k,k:end)=cosine*upper+sine*lower;
        R(s+1,k:end)=-sine*upper+cosine*lower;
        R(s+1,k)=0;
        first=Q(:,k); last=Q(:,s+1);
        Q(:,k)=cosine*first+sine*last;
        Q(:,s+1)=-sine*first+cosine*last;
    end
end

function [bound,remaining,correction,components,sizes]=certificate(A,I,J,component_of,components)
    selected_rows=false(size(A,1),1); selected_rows(I)=true;
    selected_columns=false(size(A,2),1); selected_columns(J)=true;
    remaining=norm(A(~selected_rows,~selected_columns),'fro');
    ids=unique(component_of); correction=0; sizes=zeros(1,numel(ids));
    for k=1:numel(ids)
        id=ids(k); comp=components{id}; pos=comp.positions; sizes(k)=numel(pos);
        % An unchanged component has zero connections to all subsequently
        % selected rows/columns. Its correction norm is therefore unchanged.
        if isnan(comp.correction_norm)
            [term,raw,valid]=moment_norm(comp,full(A(I(pos),J(pos))));
            comp.moment_norm=raw;
            if ~valid
                % Invalid/negative moment arithmetic cannot authorize stopping.
                % Recompute the original-entry correction using orthogonal factors.
                B=A(~selected_rows,J(pos)); Ft=A(I(pos),~selected_columns)';
                if nnz(B)==0 || nnz(Ft)==0
                    term=0;
                else
                    activeB=find(any(B,2)); activeF=find(any(Ft,2));
                    [~,RB]=qr(full(B(activeB,:)),0);
                    [~,RF]=qr(full(Ft(activeF,:)),0);
                    term=norm(RB*(comp.factor_R\(comp.factor_Q'*RF')),'fro');
                end
                comp.used_qr_fallback=true;
            end
            if ~isfinite(term), term=Inf; end
            comp.correction_norm=term; components{id}=comp;
        end
        correction=correction+comp.correction_norm;
    end
    bound=remaining+correction;
end


function [GB,EB,GF,EF]=merge_moments(A,At,I,J,old,touched,components,v,u)
% Cached blocks exclude all previously selected rows/columns. Distinct core
% components have zero cross entries in the selected intersection. Hence their
% as-yet uncomputed cross moments equal the full original column/row products.
% Every pair of selected indices receives a cross moment at most once.
    [GB,EB]=merge_side(A,J,old,touched,components,'gram_B','error_B',I,v);
    [GF,EF]=merge_side(At,I,old,touched,components,'gram_F','error_F',J,u');
end

function [G,E]=merge_side(M,indices,old,touched,components,gfield,efield,selected,v)
    s=numel(old); G=zeros(s+1); E=zeros(s+1);
    locations=cell(1,numel(touched));
    for a=1:numel(touched)
        comp=components{touched(a)};
        [~,loc]=ismember(comp.positions,old); locations{a}=loc;
        G(loc,loc)=comp.(gfield); E(loc,loc)=comp.(efield);
    end
    for a=1:numel(touched)
        ca=components{touched(a)}; ia=locations{a};
        for b=a+1:numel(touched)
            cb=components{touched(b)}; ib=locations{b};
            [cross,error_cross]=sparse_moment(M(:,indices(ca.positions)),M(:,indices(cb.positions)));
            G(ia,ib)=cross; G(ib,ia)=cross';
            E(ia,ib)=error_cross; E(ib,ia)=error_cross';
        end
    end
    if s>0
        vv=v'*v; previous=G(1:s,1:s);
        G(1:s,1:s)=previous-vv;
        E(1:s,1:s)=E(1:s,1:s)+gamma_bound(2)*(abs(previous)+abs(vv));
    end
    % Form the appended moments directly from exterior entries, avoiding
    % subtraction of the often much larger diagonal/core contribution.
    new_column=M(:,indices(end)); new_column(selected)=0;
    [cross,error_cross]=sparse_moment(M(:,indices(old)),new_column);
    G(1:s,end)=cross; G(end,1:s)=cross';
    E(1:s,end)=error_cross; E(end,1:s)=error_cross';
    [diagonal,error_diagonal]=sparse_moment(new_column,new_column);
    G(end,end)=diagonal; E(end,end)=error_diagonal;
    E=E*(1+gamma_bound(4));
end

function [G,E]=sparse_moment(X,Y)
    G=full(X'*Y);
    % Bound each sparse dot product by its actual maximum possible number
    % of nonzero summands, not by the ambient matrix dimension.
    countsX=full(sum(spones(X),1)); countsY=full(sum(spones(Y),1));
    counts=min(countsX',countsY);
    absolute_product=full(abs(X)'*abs(Y));
    g=gamma_bound(2*counts+1);
    E=(g./(1-g)).*absolute_product;
end

function [upper,raw,valid]=moment_norm(comp,W)
    G=comp.gram_B; H=comp.gram_F; E=comp.error_B; F=comp.error_F;
    s=size(W,1); upper=Inf; raw=NaN; valid=false;
    if any(~isfinite([G(:);H(:);E(:);F(:)])) || ...
            any(diag(G)<0) || any(diag(H)<0), return; end
    L=comp.factor_R\comp.factor_Q';
    P=L'*G*L; q2=sum(sum(P.*H));
    if ~isfinite(q2) || q2<0, return; end
    raw=sqrt(q2);
    if any((diag(E)>0 & diag(G)<=diag(E))) || ...
            any((diag(F)>0 & diag(H)<=diag(F))), return; end
    absL=abs(L); absG=abs(G); absH=abs(H);
    % Moment perturbation plus absolute (not relative-to-trace) rounding
    % allowance handles cancellation in the trace without clipping it.
    allowance=sum(sum((absL'*E*absL).*absH))+ ...
        sum(sum((absL'*(absG+E)*absL).*F));
    arithmetic=sum(sum((absL'*(absG+E)*absL).*(absH+F)));
    allowance=(allowance+gamma_bound(6*s+4)*arithmetic)*(1+gamma_bound(4));
    if allowance>0 && q2<=allowance, return; end
    % A posteriori inverse residual: W^{-1}-L=L[(WL)^{-1}-I].
    % ||I-WL||_2 <= eta < 1 implies ||W^{-1}-L||_2
    % <= ||L||_F eta/(1-eta). Include matrix-product rounding in eta.
    eta=(norm(eye(s)-W*L,'fro')+ ...
        gamma_bound(2*s+3)*norm(eye(s)+abs(W)*absL,'fro'))*(1+gamma_bound(s*s+2));
    if ~isfinite(eta) || eta>=1, return; end
    nb2=(sum(diag(G))+sum(diag(E)))*(1+gamma_bound(s+2));
    nf2=(sum(diag(H))+sum(diag(F)))*(1+gamma_bound(s+2));
    if nb2<0 || nf2<0, return; end
    inverse_allowance=norm(L,'fro')*(1+gamma_bound(s*s+2))*eta/(1-eta);
    upper=(sqrt(q2+allowance)+sqrt(nb2)*sqrt(nf2)*inverse_allowance)* ...
        (1+gamma_bound(6));
    valid=isfinite(upper) && upper>=raw;
end

function g=gamma_bound(k)
% eps (twice unit roundoff) gives conservative first-order accumulation
% allowances. These checks are floating-point safeguards, not fitted tolerances.
    t=k*eps; g=t./(1-t); g(t>=1)=Inf;
end
