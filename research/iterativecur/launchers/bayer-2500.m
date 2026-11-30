% Published Section 5.2, bayer01; preparation does not launch this script.
% All algorithm and error-evaluation functions are the pinned author source.
diary('execution.log');
fprintf('MATLAB version: %s\n', version);
fprintf('SVDSketch: %s\n', which('svdsketch'));
mat_lab = {'bayer01'};
n = 57735;
ran = 0; % Unused by the bayer01 branch of author mat_gen.
n_samples = 5;
C = Test_Constants;
C.epsilon = 2e-7;
C.block_size = 250;
C.over_sample = 0;
C.maxit = 10;
try
    rigorous_test;
catch execution_error
    fprintf(2, '%s\n', getReport(execution_error, 'extended'));
    diary off;
    rethrow(execution_error);
end
diary off;
