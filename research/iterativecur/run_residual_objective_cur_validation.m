function run_residual_objective_cur_validation()
% Run only the tiny deterministic algebra and integration checks.
% Resolves dependencies relative to this file, preserving caller path/RNG.
    validation_directory = fileparts(mfilename('fullpath'));
    validation_project = fileparts(fileparts(validation_directory));
    validation_author = fullfile(validation_project, 'literature', ...
        'IterativeCUR_code', 'src');
    validation_old_path = path;
    validation_old_rng = rng;
    validation_path_cleanup = onCleanup(@() path(validation_old_path)); %#ok<NASGU>
    validation_rng_cleanup = onCleanup(@() rng(validation_old_rng)); %#ok<NASGU>
    addpath(validation_directory, fullfile(validation_author, 'index_selection'), ...
        fullfile(validation_author, 'error_methods'), ...
        fullfile(validation_author, 'pseudoInv_update.m'));
    run(fullfile(validation_directory, 'validate_residual_objective_cur_algebra.m'));
    run(fullfile(validation_directory, 'validate_residual_objective_cur_integration.m'));
    run(fullfile(validation_directory, 'validate_joint_cross_replacement.m'));
    run(fullfile(validation_directory, 'validate_iterative_cur_with_joint_replacement.m'));
end
