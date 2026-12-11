%% Empirical analysis
% Choose "refit" to estimate the selected model, or "search" to repeat selection.
% Results are saved in results/runs/Empirical, in a new folder for each run.

%% Settings
mode = "refit";          % "refit" or "search"
num_starts = 3;          % Starting points for each refit

package_folder = fileparts(mfilename('fullpath'));
mode = validatestring(mode, {'refit', 'search'});
previous_path = path;
addpath(fullfile(package_folder, 'Functions'));

try
    if strcmp(mode, 'search')
        % The search includes screening, tau selection and copula benchmarks.
        results_folder = empirical_search;
        path(previous_path);
        fprintf('Results saved in: %s\n', results_folder);
        return
    end

    %% Prepare the training and holdout samples
    % Pool the source files, then recreate the original 70/30 split.
    % Stratifying by zero counts and counts of three or more preserves these groups.
    observations = [readtable(fullfile(package_folder, 'data', 'raw', 'train.csv')); ...
                    readtable(fullfile(package_folder, 'data', 'raw', 'test.csv'))];
    stratum = double(observations.dvisit > 0) + 2 * double(observations.ndvisit > 0) ...
            + 4 * double(observations.dvisit >= 3) + 8 * double(observations.ndvisit >= 3);
    stream = RandStream('mt19937ar', 'Seed', 20260926);
    training_rows = false(height(observations), 1);
    for group = unique(stratum)'
        rows = find(stratum == group);
        rows = rows(randperm(stream, numel(rows)));
        training_rows(rows(1:floor(0.70 * numel(rows)))) = true;
    end
    training = observations(training_rows, :);
    holdout = observations(~training_rows, :);

    % Use training means and standard deviations for both samples.
    variable = ["bmi"; "income"; "age"; "education"];
    center = zeros(4, 1);
    scale = zeros(4, 1);
    for j = 1:numel(variable)
        name = variable(j);
        center(j) = mean(training.(name));
        scale(j) = std(training.(name));
        training.(name) = (training.(name) - center(j)) / scale(j);
        holdout.(name) = (holdout.(name) - center(j)) / scale(j);
    end
    scaling = table(variable, center, scale);

    %% Set up the selected model
    % Means: all covariates except income.
    % Dispersions: income, age, education, gender, hypertension, hyperlipidemia.
    % Association: intercept only. Both margins are NB2; tau is estimated.
    train_data = selected_design(training);
    holdout_data = selected_design(holdout);
    full_data = selected_design([training; holdout]);
    options = {'K', 1, 'MarginFamily', {'NB2', 'NB2'}, ...
               'EstimateTau', true, 'Tau', 1, 'NumStarts', num_starts, ...
               'Seed', 20261011, 'ComputeInference', true, ...
               'MaxIterations', 1000, 'MaxFunctionEvaluations', 100000};

    results_folder = fullfile(package_folder, 'results', 'runs', 'Empirical', ...
        [char(datetime('now', 'Format', 'yyyyMMdd_HHmmss_SSS')) '_refit']);
    mkdir(results_folder);
    copyfile([mfilename('fullpath') '.m'], fullfile(results_folder, 'RUN_EMPIRICAL.m'));
    save(fullfile(results_folder, 'inputs.mat'), 'train_data', 'holdout_data', ...
        'full_data', 'scaling', 'training_rows', 'options');

    %% Fit the model
    % The training fit is used for holdout assessment.
    fprintf('Fitting the selected model on the training sample...\n');
    training_model = BOMR(train_data, options{:});
    training_fit = training_model.Fit.BOMR;
    save(fullfile(results_folder, 'training_fit.mat'), 'training_fit');

    % The full-sample fit supplies the final coefficient estimates.
    fprintf('Fitting the selected model on the complete sample...\n');
    full_model = BOMR(full_data, options{:});
    full_fit = full_model.Fit.BOMR;
    save(fullfile(results_folder, 'full_fit.mat'), 'full_fit');

    %% Save the results
    prediction = training_model.predict(holdout_data);
    scores = training_model.score(holdout_data);
    holdout_predictions = table(holdout_data.Y(:, 1), holdout_data.Y(:, 2), ...
        prediction.BOMR.Mu(:, 1), prediction.BOMR.Mu(:, 2), ...
        prediction.BOMR.JointZeroProbability, prediction.BOMR.JointPositiveProbability, ...
        'VariableNames', {'DoctorVisits', 'NonDoctorVisits', 'DoctorMean', ...
        'NonDoctorMean', 'BothZeroProbability', 'BothPositiveProbability'});

    workbook = fullfile(results_folder, 'Selected_model.xlsx');
    writetable(training_model.Fit.Comparison, workbook, 'Sheet', 'Training_fit');
    writetable(full_model.Fit.Comparison, workbook, 'Sheet', 'Full_fit');
    writetable(training_fit.Coefficients, workbook, 'Sheet', 'Training_coefficients');
    writetable(full_fit.Coefficients, workbook, 'Sheet', 'Full_coefficients');
    writetable(struct2table(training_fit.Diagnostics), workbook, 'Sheet', 'Training_diagnostics');
    writetable(struct2table(full_fit.Diagnostics), workbook, 'Sheet', 'Full_diagnostics');
    writetable(holdout_predictions, workbook, 'Sheet', 'Holdout_predictions');
    writetable(scaling, workbook, 'Sheet', 'Scaling');
    save(fullfile(results_folder, 'assessment.mat'), 'scores', 'prediction');
    disp(training_model.Fit.Comparison);
    disp(full_model.Fit.Comparison);
    fprintf('Holdout mean log score: %.6f\n', scores.BOMR.Mean);
    if ~training_fit.Diagnostics.InferenceReliable || ~full_fit.Diagnostics.InferenceReliable
        warning('BOMR:RefitInference', 'Inference is flagged; inspect the saved diagnostics.');
    end

catch exception
    path(previous_path);
    rethrow(exception);
end
path(previous_path);
fprintf('\nResults saved in: %s\n', results_folder);

function data = selected_design(observations)
    t = observations;
    predictors = [ones(height(t), 1), t.bmi, t.income, t.age, t.education, ...
        double(t.ethnicity == 2), double(t.ethnicity == 3), double(t.ethnicity == 4), ...
        double(t.region == 2), double(t.region == 3), double(t.region == 4), ...
        t.gender, t.hypertension, t.hyperlipidemia];
    data.Y = [observations.dvisit, observations.ndvisit];
    mean_columns = [1 2 4:14];             % Intercept and all predictors except income
    dispersion_columns = [1 3 4 5 12:14];  % Intercept, income, age, education, gender, health
    data.X = predictors(:, mean_columns);
    data.W = predictors(:, dispersion_columns);
    data.Z = ones(height(observations), 1);
end
