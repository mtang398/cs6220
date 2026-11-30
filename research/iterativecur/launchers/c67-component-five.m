diary('candidate-execution.log');
addpath('./index_selection','./over_sample_res','./matrix_generation', ...
    './curers','./error_methods','./pseudoInv_update.m');
maxNumCompThreads(8);
rng(3,'twister');
run_timer=tic;
fprintf('MATLAB %s; five c-67 adaptive component core CUR call; seed3\n',version);
A=mat_gen('c-67',0,57975);
constants=Test_Constants;
constants.epsilon=0.01; constants.block_size=250;
constants.over_sample=0; constants.maxit=0;
constants.rel_epsilon=constants.epsilon*norm(A,'fro');
try
    all_results=table();
    for repetition=1:5
        trial_timer=tic;
        result=decomp_test(A,1,@coverage_wrap,constants,norm(A,'fro'),false);
        result.total_trial_seconds=toc(trial_timer);
        result.target_met=result.overall_accuracy<=constants.epsilon;
        result.seed=3;
        result.sample=repetition;
        all_results=[all_results;result];
        writetable(all_results,'candidate-result.csv');
        movefile('candidate-certificate.mat',sprintf('candidate-certificate-%02d.mat',repetition));
        fprintf('COMPLETED adaptive_call=%d construction=%.9g total_trial=%.9g error=%.16g count=%d target_met=%d\n', ...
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
    [C,U,T,R,info]=component_core_cur(A,constants.epsilon, ...
        constants.block_size,constants.maxit);
    save('candidate-certificate.mat','info');
    if ~info.core_valid || (~isempty(fieldnames(info.failed_update)))
        error('CandidateCUR:InvalidAdaptiveOutput', '%s', info.reason);
    end
    assert(size(C,2)==size(R,1));
    original_cap=floor(min(size(A))/(3*constants.block_size));
    assert(info.max_blocks==original_cap && original_cap==77);
    assert(info.count>0 && info.count<=original_cap*constants.block_size);
    assert(mod(info.count,constants.block_size)==0 && size(C,2)==info.count);
    if ~info.reached_target
        error('CandidateCUR:TargetNotReached','Original adaptive cap reached: %s',info.reason);
    end
    fprintf('Construction returned %d rows/columns; starting original error checks.\n',size(C,2));
end
