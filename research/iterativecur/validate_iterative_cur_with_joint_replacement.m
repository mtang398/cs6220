% Tiny deterministic integration checks, not a benchmark or timing study.
joint_A=[12 1 2 1 3 2;2 13 1 3 1 2;1 2 14 2 1 3; ...
    3 1 2 15 2 1;2 3 1 2 16 1;1 2 3 1 2 17;1 3 2 4 1 2;3 1 4 2 3 1];
joint_seed=19;
rng(joint_seed,'twister');
[je1,jC1,jU1,jT1,jR1,ji1]=iterative_cur_with_joint_replacement(joint_A,2,0,1,3);
rng(joint_seed,'twister');
[je2,jC2,jU2,jT2,jR2,ji2]=iterative_cur_with_joint_replacement(joint_A,2,0,2,3);
assert(ji1.rank==2 && ji2.rank==4);
assert(ji1.replacement_calls==1 && ji2.replacement_calls==2);
assert(ji2.column_proposals==4 && isequal(ji2.call_proposals,[2;2]));
assert(ji2.accepted_replacements==sum(ji2.call_accepted));
assert(ji2.evaluated_augmentations<=ji2.column_proposals);
assert(abs(je1(1)-je2(1))<1e-10);
assert(ji1.call_accepted(1)==ji2.call_accepted(1));
assert(numel(unique(ji2.row_indices))==4 && numel(unique(ji2.column_indices))==4);
assert(isequal(jC2,joint_A(:,ji2.column_indices)));
assert(isequal(jR2,joint_A(ji2.row_indices,:)));
assert(norm(jU2*jT2-joint_A(ji2.row_indices,ji2.column_indices),'fro')<1e-10);
jX=jC2*(jT2\(jU2'*jR2));
assert(norm(jX-jC2*(joint_A(ji2.row_indices,ji2.column_indices)\jR2),'fro')<1e-9);

% Reproduce the first ORIGINAL column and row selection, then the separately
% specified one-call joint search. This checks that candidate1's new row rule
% is not used, and that replacement precedes the original stopping estimate.
rng(joint_seed,'twister');
jS=randn(3,8)/sqrt(3); jS2=randn(6,10)/sqrt(10); jOmega=randn(6,3)/sqrt(3);
jSA=jS*joint_A; jY=joint_A*jOmega;
[jJ,~]=idx_LU(jSA,2,zeros(2,1),1);
[jI,~]=idx_LU(joint_A(:,jJ)',2,zeros(2,1),1);
[~,jLeft,jU,jT]=approx_error(jSA,jSA,jS2,jS,joint_A(:,jJ),[],[], ...
    joint_A(jI,:),jJ,jI,2,0,2,2);
jAvail=find(~ismember((1:6)',jJ));
[jLocal,~]=idx_LU(jLeft(:,jAvail),2,zeros(2,1),1);
[jI,jJ,~,~,jSearch]=joint_cross_replacement(joint_A,jI,jJ,jY,jAvail(jLocal));
assert(isequal(jI,ji1.row_indices) && isequal(jJ,ji1.column_indices));
assert(jSearch.accepted==ji1.call_accepted(1));
jResidual1=joint_A-joint_A(:,jJ)*(joint_A(jI,jJ)\joint_A(jI,:));
assert(abs(je1(1)-norm(jS*jResidual1*jS2,'fro'))<1e-9);
assert(abs(je2(end)-norm(jS*(joint_A-jX)*jS2,'fro'))<1e-9);
assert(norm(jC1*(jT1\(jU1'*jR1))-(joint_A-jResidual1),'fro')<1e-9);
disp('Original append plus joint replacement integration checks passed.');
