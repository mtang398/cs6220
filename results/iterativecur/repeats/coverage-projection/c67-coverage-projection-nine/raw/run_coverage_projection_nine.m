diary('candidate-execution.log');
addpath('./index_selection','./over_sample_res','./matrix_generation', ...
    './curers','./error_methods','./pseudoInv_update.m');
maxNumCompThreads(8);
validate_coverage_projection_cur;
rng(3,'twister');
run_timer=tic;
fprintf('MATLAB %s; nine additional c67 coverage-projection calls; seed3\n',version);
A=mat_gen('c-67',0,57975);
constants=Test_Constants;
constants.epsilon=1e-2; constants.block_size=250;
constants.over_sample=0; constants.maxit=0;
constants.rel_epsilon=constants.epsilon*norm(A,'fro');
try
    all_results=table();
    for repetition=1:9
        trial_timer=tic;
        result=decomp_test(A,1,@coverage_wrap,constants,norm(A,'fro'),false);
        result.total_trial_seconds=toc(trial_timer);
        result.target_met=result.overall_accuracy<=constants.epsilon;
        result.seed=3;
        result.sample=repetition;
        all_results=[all_results;result];
        writetable(all_results,'candidate-result.csv');
        movefile('candidate-certificate.mat',sprintf('candidate-certificate-%02d.mat',repetition));
        fprintf('COMPLETED additional_call=%d construction=%.9g total_trial=%.9g error=%.16g count=%d target_met=%d\n', ...
            repetition,result.time,result.total_trial_seconds,result.overall_accuracy,result.n_cols,result.target_met);
    end
    run_seconds=toc(run_timer);
    save('candidate-run-time.mat','run_seconds');
catch err
    fprintf(2,'%s\n',getReport(err,'extended'));
    diary off;
    rethrow(err);
end
diary off;

function [C,U,T,R]=coverage_wrap(A,constants)
    [C,U,T,R,info]=coverage_projection_cur(A,constants.epsilon, ...
        constants.block_size,constants.maxit);
    save('candidate-certificate.mat','info');
    if ~info.reached_target
        error('CoverageProjection:NoCertificate', ...
            'Candidate did not certify the requested tolerance; inspect saved info.');
    end
    assert(size(C,2)==size(R,1) && mod(size(C,2),constants.block_size)==0);
    fprintf('Construction returned %d rows/columns; starting original error checks.\n',size(C,2));
end
