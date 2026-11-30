% Published Section 5.1, c-67; preparation does not launch this script.
% All algorithm and error-evaluation functions are the pinned author source.
diary('execution.log');
fprintf('MATLAB version: %s\n', version);
fprintf('SVDSketch: %s\n', which('svdsketch'));
mat_lab = {'c-67'};
n = 57975;
ran = 0; % Unused by the c-67 branch of author mat_gen.
n_samples = 10;
C = Test_Constants;
C.epsilon = 1e-2;
C.block_size = 250;
C.over_sample = 0;
C.maxit = 0;
try
    rigorous_test;
catch execution_error
    fprintf(2, '%s\n', getReport(execution_error, 'extended'));
    diary off;
    rethrow(execution_error);
end
diary off;
