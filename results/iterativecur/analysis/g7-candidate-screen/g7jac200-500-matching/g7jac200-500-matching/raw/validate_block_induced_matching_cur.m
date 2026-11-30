function validate_block_induced_matching_cur()
 A=spdiags([10;9;8;7;6;5;4;3;zeros(16,1)],0,24,24);
 [C,U,T,R,info]=block_induced_matching_cur(A,0.3,4,0);
 assert(info.reached_target && info.count==8 && info.completed_blocks==2);
 assert(all(mod(info.history(:,1),4)==0));
 assert(norm(A-C*(T\(U'*R)),'fro') <=0.3*norm(A,'fro'));
 fprintf('Block stopping integration check passed.\n');
end
