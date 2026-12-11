%% Simulate data, estimate BOMR and assess the fitted model
% See BOMR_GUIDE.md for the class interface and additional examples.
folder = fileparts(mfilename('fullpath'));
addpath(fullfile(folder, 'Functions'));
rng(123);

%% 1. Choose predictors and the true model parameters
n = 400;
x = randn(n, 1);

data = struct;
data.X = [ones(n, 1), x];  % Predictors for the two marginal means
data.W = ones(n, 1);       % Constant dispersion in each margin
data.Z = ones(n, 1);       % Constant association predictors

truth.Beta  = [log(2), log(3); 0.20, -0.15];
truth.Delta = log([0.7, 0.5]);
truth.Gamma = [0.3; -0.1; 0.1; 0.2];
truth.Tau   = 1;

%% 2. Simulate two count outcomes from BOMR-1
data.Y = BOMR.simulate(data, truth, 'K', 1, 'Tau', 1, 'Seed', 123);
% These simulated counts are the observations used in estimation below.

% To use your own data, replace the block above with:
% observations = readtable('my_counts.csv');
% n = height(observations);
% data = struct;
% data.Y = [observations.Count1, observations.Count2]; % Nonnegative integers
% data.X = [ones(n, 1), observations.Predictor];
% data.W = ones(n, 1);
% data.Z = ones(n, 1);

%% 3. Keep 25% of the observations aside for assessment
shuffled_rows = randperm(size(data.Y, 1));
n_train = floor(0.75 * numel(shuffled_rows));
train_rows = shuffled_rows(1:n_train);
test_rows  = shuffled_rows(n_train + 1:end);

train_data = struct;
test_data = struct;
for field = {'Y', 'X', 'W', 'Z'}
    values = data.(field{1});
    train_data.(field{1}) = values(train_rows, :);
    test_data.(field{1})  = values(test_rows, :);
end

%% 4. Fit BOMR-1 with NB2 margins and fixed tau = 1
model = BOMR(train_data, ...
    'K', 1, 'Tau', 1, 'NumStarts', 3, ...
    'ComputeInference', true, 'Seed', 123);
fit = model.Fit.BOMR;

disp(model.Fit.Comparison);  % Training log likelihood, AIC and BIC
disp(fit.Coefficients);
disp(fit.Diagnostics);

assert(fit.Converged, 'The fit did not converge. Inspect fit.Diagnostics.');
if ~fit.Diagnostics.InferenceReliable
    warning('BOMR:Inference', 'Standard errors and Wald inference are flagged.');
end

%% 5. Check how well the model predicts the held-out observations
scores = model.score(test_data);
fprintf('\nHoldout mean joint log score: %.4f\n', scores.BOMR.Mean);
% Higher scores are better when comparing models on the same test sample.

prediction = model.predict(test_data);
holdout = prediction.BOMR;

quantity = ["Mean Y1"; "Mean Y2"; "P(Y1 = 0)"; "P(Y2 = 0)"; "P(both > 0)"];
observed = [mean(test_data.Y, 1), ...
            mean(test_data.Y == 0, 1), ...
            mean(all(test_data.Y > 0, 2))]';
predicted = [mean(holdout.Mu, 1), ...
             mean(holdout.PZero, 1), ...
             mean(holdout.JointPositiveProbability)]';

assessment = table(quantity, observed, predicted, ...
    'VariableNames', {'Quantity', 'Observed', 'Predicted'});
disp(assessment);  % A descriptive check, not a formal goodness-of-fit test.

pearson_residuals = (test_data.Y - holdout.Mu) ./ sqrt(holdout.Variance);

%% 6. Predict for new observations
% Use the same predictor columns and transformations as in training.
x_new = (-2:2)';
n_new = numel(x_new);
new_data = struct;
new_data.X = [ones(n_new, 1), x_new];
new_data.W = ones(n_new, 1);
new_data.Z = ones(n_new, 1);

prediction = model.predict(new_data);
new_predictions = table(x_new, ...
    prediction.BOMR.Mu(:, 1), prediction.BOMR.Mu(:, 2), ...
    prediction.BOMR.JointPositiveProbability, ...
    'VariableNames', {'x', 'Mean1', 'Mean2', 'PBothPositive'});
disp(new_predictions);

% Joint-event probabilities: here, P(Y1 >= 2, Y2 >= 2).
p_both_at_least_two = BOMR.event(new_data, fit.Parameters, [2 2], [Inf Inf]);

%% 7. Save this example run
results_folder = fullfile(folder, 'results', 'runs', 'Example', ...
    char(datetime('now', 'Format', 'yyyyMMdd_HHmmss_SSS')));
mkdir(results_folder);
save(fullfile(results_folder, 'Example.mat'), 'data', 'truth', 'model', 'train_data', 'test_data', ...
    'assessment', 'scores', 'pearson_residuals', 'new_predictions', 'p_both_at_least_two');
simulated_counts = array2table(data.Y, 'VariableNames', {'Count1', 'Count2'});
writetable(simulated_counts, fullfile(results_folder, 'Simulated_counts.csv'));
writetable(fit.Coefficients, fullfile(results_folder, 'Coefficients.csv'));
writetable(assessment, fullfile(results_folder, 'Holdout_assessment.csv'));
writetable(new_predictions, fullfile(results_folder, 'Predictions.csv'));
fprintf('Example results saved in: %s\n', results_folder);
