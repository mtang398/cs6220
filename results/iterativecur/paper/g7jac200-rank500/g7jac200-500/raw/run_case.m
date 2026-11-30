% Published Section 5.2, g7jac200; preparation does not launch this script.
% All algorithm and error-evaluation functions are the pinned author source.
diary('execution.log');
fprintf('MATLAB version: %s\n', version);
fprintf('SVDSketch: %s\n', which('svdsketch'));
mat_lab = {'g7jac200'};
n = 59310;
ran = 0; % Unused by the g7jac200 branch of author mat_gen.
n_samples = 1; % Initial one-call screen; author records contain five calls.
C = Test_Constants;
C.epsilon = 3e-7;
C.block_size = 250;
C.over_sample = 0;
C.maxit = 2;
try
    rigorous_test;
catch execution_error
    fprintf(2, '%s\n', getReport(execution_error, 'extended'));
    diary off;
    rethrow(execution_error);
end
diary off;
