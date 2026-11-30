diary('candidate-execution.log');
addpath('./index_selection','./over_sample_res','./matrix_generation','./curers','./error_methods','./pseudoInv_update.m');
maxNumCompThreads(8);
validate_block_induced_matching_cur;
run_timer=tic;
fprintf('MATLAB %s; single c67 trial; seed3\n',version);
A=mat_gen('c-67',0,57975);
C=Test_Constants; C.epsilon=1e-2; C.block_size=250; C.over_sample=0; C.maxit=0;
C.rel_epsilon=C.epsilon*norm(A,'fro');
fprintf('Target absolute error %.16g\n',C.rel_epsilon);
trial_timer=tic;
try
 result=decomp_test(A,1,@candidate_wrap,C,norm(A,'fro'),false);
 result.total_trial_seconds=toc(trial_timer);
 result.target_met=result.overall_accuracy <= C.epsilon;
 result.seed=3;
 writetable(result,'candidate-result.csv');
 run_seconds=toc(run_timer);
 save('candidate-run-time.mat','run_seconds');
 fprintf('COMPLETED construction=%.9g seconds total_trial=%.9g seconds relative_error=%.16g count=%d target_met=%d\n',result.time,result.total_trial_seconds,result.overall_accuracy,result.n_cols,result.target_met);
catch err
 fprintf(2,'%s\n',getReport(err,'extended'));
 diary off;
 rethrow(err);
end
diary off;
function [C,U,T,R]=candidate_wrap(A,constants)
 [C,U,T,R,info]=block_induced_matching_cur(A,constants.epsilon,constants.block_size,constants.maxit);
 save('candidate-certificate.mat','info');
 fprintf('Construction returned count %d; relative error bound %.16g; certified=%d. Starting original error checks.\n',size(C,2),info.relative_error_bound,info.reached_target);
end
