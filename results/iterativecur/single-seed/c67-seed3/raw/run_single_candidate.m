diary('candidate-execution.log');
addpath('./index_selection','./over_sample_res','./matrix_generation','./curers','./error_methods','./pseudoInv_update.m');
maxNumCompThreads(8);
validate_exact_residual_projection_cur;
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
 [errors,C,U,T,R,history]=exact_residual_projection_cur(A,constants.block_size,constants.rel_epsilon,constants.maxit);
 save('candidate-trajectory.mat','errors','history');
 fprintf('Construction returned count %d. Starting original error checks.\n',size(C,2));
end
