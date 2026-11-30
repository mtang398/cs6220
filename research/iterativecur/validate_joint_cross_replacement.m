% Tiny deterministic identities only; not a timing or application benchmark.
% Requires joint_cross_replacement.m on the MATLAB path.
A = [6 1 2 0 1; 1 7 0 2 1; 2 1 8 1 0; 1 0 2 9 1; 0 1 1 2 10; 2 0 1 1 3];
Omega = [1 0 2; 0 1 -1; 1 -1 0; 2 1 1; -1 2 1]/3;
I=[1;2]; J=[1;2]; Y=A*Omega;
[In,Jn,U,T,info]=joint_cross_replacement(A,I,J,Y,[3;4;5]);
for t=1:numel(info.proposals)
    record=info.proposals{t};
    if record.skipped, continue; end
    Ip=record.augmented_rows; Jp=record.augmented_columns;
    for p=1:numel(Ip)
        for q=1:numel(Jp)
            if isnan(record.scores(p,q)), continue; end
            ii=Ip([1:p-1,p+1:end]); jj=Jp([1:q-1,q+1:end]);
            direct=norm(Y-A(:,jj)*(A(ii,jj)\Y(ii,:)),'fro')^2;
            assert(abs(record.scores(p,q)-direct)<1e-9*max(1,direct));
        end
    end
end
X=A(:,Jn)*(T\(U'*A(In,:)));
Xdirect=A(:,Jn)*(A(In,Jn)\A(In,:));
assert(norm(X-Xdirect,'fro')<1e-10*max(1,norm(Xdirect,'fro')));
assert(abs(info.new_objective-norm((A-X)*Omega,'fro')^2)<1e-9);
assert(info.new_objective<=info.old_objective);

% Exact joint trap from section 9.7: no single-coordinate improvement.
A=[3 1 1;1 2 2;1 2 2]; Y=A; % Omega=identity: sketch objective is exact error.
[In,Jn,U,T,info]=joint_cross_replacement(A,1,1,Y,2);
assert(info.accepted && In~=1 && Jn~=1);
assert(abs(info.old_objective-100/9)<1e-10);
assert(abs(info.new_objective-25/4)<1e-10);
scores=info.proposals{1}.scores;
assert(abs(scores(1,2)-50)<1e-10 && abs(scores(2,1)-50)<1e-10);
assert(abs(scores(1,1)-25/4)<1e-10 && abs(scores(2,2)-100/9)<1e-10);
assert(norm(U*T-A(In,Jn),'fro')<1e-10);

% Empty neighborhood retains the original cross and its factors.
[In,Jn,U,T,info]=joint_cross_replacement(A,1,1,Y,[]);
assert(~info.accepted && In==1 && Jn==1);
assert(abs(info.new_objective-100/9)<1e-10);
disp('Joint replacement identities and deterministic integration checks passed.');
