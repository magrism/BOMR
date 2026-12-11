# BOMR class guide

`BOMR` fits a bivariate count regression that separates association in occurrence from association in positive-count magnitude. It preserves the specified marginal distributions and supplies joint and conditional probabilities.

**Estimation is by maximum likelihood.** Standard errors and confidence intervals are frequentist; this class does not produce posterior draws or Bayesian credible intervals.

## Start here

From the `Published` directory:

```matlab
addpath('Functions');
run('EXAMPLE_BOMR.m');
```

The example sets known parameters, simulates paired counts, fits the model on 75% of them, checks predictions on the remainder, and saves the results. For the paper's actual data, use `RUN_EMPIRICAL.m` instead.

For your own data, the basic fit is:

```matlab
data.Y = [count1, count2];             % n-by-2 observed counts
data.X = [ones(size(count1)), age];    % Mean predictors, including intercept
data.W = ones(size(count1));          % Constant dispersion
data.Z = ones(size(count1));          % Constant association predictors

model = BOMR(data, 'K', 1, 'Tau', 1, 'NumStarts', 3, 'Seed', 123);
fit = model.Fit.BOMR;
disp(fit.Coefficients);
disp(fit.Diagnostics);
```

Here `count1`, `count2` and `age` must be column vectors of equal length. Prepare categorical indicators and any scaling before fitting. The class neither adds an intercept to a supplied matrix nor automatically standardizes it.

## 1. Data and predictor matrices

Pass a scalar struct. All matrices must have the same number of rows, contain finite real numbers, and have no missing values.

| Field | Shape | Meaning |
|---|---|---|
| `Y` | n × 2 | Observed nonnegative integer counts; required for fitting and scoring. |
| `X` | n × p | Predictors for both marginal means. Coefficients differ between outcomes. |
| `W` | n × q | Predictors for both dispersion parameters. Coefficients differ between outcomes. |
| `Z` | n × d | Predictors for the association channels. |
| `LogOffset1`, `LogOffset2` | n × 1 each | Optional log offsets for the two marginal means; default zero. |
| `Cluster` | n labels | Optional cluster identifiers for sandwich covariance estimation. |

Omitting `X`, `W` or `Z` gives an intercept-only design for that component. Each supplied design must have full column rank when fitting, and there must be more observations than fitted parameters. A numeric n × 2 response matrix is also accepted as an intercept-only fitting input.

The mean and dispersion links are:

```text
log(mu1)  = X * Beta(:,1) + LogOffset1
log(mu2)  = X * Beta(:,2) + LogOffset2
log(phi1) = W * Delta(:,1)
log(phi2) = W * Delta(:,2)
```

For NB2, `Var(Yt) = mut + phit * mut^2`. NB1 uses power 1; NBP uses the fixed `VariancePower` supplied for that margin. Poisson has variance equal to its mean and no estimated dispersion coefficients.

For exposure offsets, use `data.LogOffset1 = log(exposure1)` with strictly positive exposure. Supply the corresponding offsets again for new observations; omitted offsets default to zero.

`Cluster` adjusts covariance estimation, not the fitted likelihood. It does not introduce random effects or model dependence between rows. Reliable clustered inference additionally requires enough clusters and adequate score rank.

## 2. Choose the model

### Order and thresholds

`K=1` is the default: one occurrence feature and one positive-magnitude feature per outcome, giving four association channels. Order K has `(K+1)^2` channels.

For K greater than one, provide exactly K−1 increasing integer thresholds, each at least 2:

```matlab
model = BOMR(data, 'K', 2, 'Thresholds', 2);
model = BOMR(data, 'K', 3, 'Thresholds', [2 4]);
```

One vector applies to both margins. A cell pair allows different thresholds:

```matlab
model = BOMR(data, 'K', 3, 'Thresholds', {[2 4], [3 6]});
```

### Fixed or estimated tau

`Tau` controls the magnitude features. It is positive and defaults to 1. It is fixed unless you request estimation:

```matlab
model = BOMR(data, 'K', 1, 'Tau', 1, 'EstimateTau', true);
```

With `EstimateTau=true`, `Tau` supplies the initial value, unless a supplied initial parameter struct has its own tau. Estimation uses `log_tau` internally; retrieve the positive estimate from `fit.Parameters.Tau`.

### Main fitting options

Options use name/value pairs; names are case-insensitive. Unknown or duplicate options produce an error.

| Option | Default | Purpose |
|---|---|---|
| `K` | `1` | Positive integer model order. |
| `Thresholds` | `[]` | K−1 thresholds per margin. |
| `MarginFamily` | `{'NB2','NB2'}` | `Poisson`, `NB1`, `NB2` or `NBP`; one value or one per margin. |
| `VariancePower` | `[2 2]` | Fixed powers for NBP; NB1, NB2 and Poisson override their own powers. |
| `Tau` | `1` | Fixed tau, or initial tau when estimating it. |
| `EstimateTau` | `false` | Estimate tau jointly with the other parameters. |
| `NumStarts` | `3` | Number of optimizer starts. Starts run sequentially. |
| `Seed` | `[]` | Optional integer seed for reproducible starts or simulation. |
| `ComputeInference` | `true` | Compute covariance and coefficient inference. |
| `InitialParameters` | `[]` | Compatible parameter struct for a warm start. |
| `Model` | `'BOMR'` | Full model, `'Occurrence'`, or `'Independent'`. |
| `FitRestrictions` | `false` | Fit independent, occurrence-only and full models. Requires `Model='BOMR'`. |
| `MaxIterations` | `500` | Optimizer iteration limit per start. |
| `MaxFunctionEvaluations` | `50000` | Function-evaluation limit per start. |
| `Display` | `'off'` | Optimizer output: `'off'`, `'iter'` or `'final'`. |

Advanced numerical options: `OptimalityTolerance=2e-6`, `StepTolerance=1e-8`, `FunctionTolerance=1e-9`, `ScoreTolerance=2e-4`, and `BasisTolerance=1e-11`. Simulation uses `MaxRejectionRounds=100000`. Conditional events use `EventLower` and `EventUpper`, both `[0 0]` by default.

## 3. Inspect the fit before interpreting it

```matlab
fit = model.Fit.BOMR;
assert(fit.Converged, 'Inspect optimizer diagnostics before using this fit.');
fit.Diagnostics.InferenceReliable
```

| Output | Contents |
|---|---|
| `model.Fit.Comparison` | Log likelihood, parameter count, AIC, BIC, convergence and inference status. |
| `fit.Parameters` | Structured `Beta`, `Delta`, `Gamma`, `Tau` and `Specification`. |
| `fit.Coefficients` | Estimates, standard errors, Z statistics, p-values and 95% Wald intervals. |
| `fit.Covariance` | Covariance used for inference; cluster-robust when cluster labels are supplied. |
| `fit.ModelBasedCovariance` | Model-based covariance, also retained with clustering. |
| `fit.ParameterVector` | Packed coefficients in the same order as the coefficient table and covariance. |
| `fit.Starts` | Results of the optimizer starts. |
| `fit.Diagnostics` | Score, curvature, conditioning, boundary and cluster checks. |

`Converged=true` does not alone establish reliable standard errors. Check `InferenceReliable`, `PositiveDefinite`, `CurvatureStable`, `ConditionNumber`, `ScaledMeanScoreInfinityNorm`, and `NearBoundary`. If inference is unreliable, Z statistics, p-values and confidence limits are withheld; some standard errors may still be present.

For a difficult fit, first check the data, design rank and scaling, then inspect the starts and consider more starts or higher optimization limits. Use fewer channels if the data cannot support the chosen order. Do not interpret an unsuccessful fit as a substantive finding.

This class provides distribution summaries and diagnostic ingredients, rather than a single omnibus goodness-of-fit test. `EXAMPLE_BOMR.m` shows holdout mean/zero-frequency comparisons and Pearson residuals.

## 4. Predict and assess held-out observations

New data must use the same predictor columns, category coding and scaling as training. Do not include `Y` when outcomes are unknown.

```matlab
new_data.X = [ones(3,1), [-1; 0; 1]];
new_data.W = ones(3,1);
new_data.Z = ones(3,1);
result = model.predict(new_data);
prediction = result.BOMR;
prediction.Mu
prediction.JointPositiveProbability
```

`model.predict()` uses the training data. With `FitRestrictions=true`, results also contain `Independent` and `Occurrence` fields.

| Prediction field | Shape / interpretation |
|---|---|
| `Mu`, `Variance`, `Dispersion` | n × 2 marginal quantities. |
| `PZero`, `PPositive` | n × 2 marginal occurrence probabilities. |
| `JointZeroProbability` | n × 1 probability of both counts being zero. |
| `JointPositiveProbability` | n × 1 probability of both counts being positive. |
| `CountCovariance`, `CountCorrelation` | n × 1 association of the original counts. |
| `Theta`, `Q` | `(K+1) × (K+1) × n` dependence coefficients and feature correlations. |
| `ThetaRows`, `QRows` | The same matrices flattened column by column into n rows. |
| `Divergence` | n × 1 departure from independence. |
| `DivergenceContributions`, `DivergenceShares` | Four groups in the order given by `ContributionOrder`: BB, BH, HB, HH. |
| `LogPMF`, `MeanLogScore` | Joint log probabilities and their mean when `Y` is supplied; otherwise NaN. |
| `MinCornerFactor`, `Admissible` | Pointwise checks of the joint-probability construction. |

For an untouched test sample containing observed responses:

```matlab
scores = model.score(test_data);
scores.BOMR.Mean
```

Scores include `PerObservation`, `Total`, `Mean` and `N`. Higher mean joint log scores are better when comparing models on the same observations. Training scores are not an out-of-sample assessment.

## 5. Joint and conditional probabilities

Retrieve a fitted parameter struct once:

```matlab
parameters = model.Fit.BOMR.Parameters;
```

### Joint events

Bounds are inclusive. Use a two-element row for a common event or n × 2 matrices for row-specific events. Only upper bounds may contain `Inf`.

```matlab
% P(Y1 >= 2 and Y2 >= 3)
p = BOMR.event(new_data, parameters, [2 3], [Inf Inf]);

% P(Y1 = 0 and Y2 = 0)
p00 = BOMR.event(new_data, parameters, [0 0], [0 0]);
```

The result has one probability per predictor row; average these if you want a covariate-standardized event probability.

### Conditional summaries

```matlab
conditional = BOMR.conditional(new_data, parameters, [2 3], ...
    'EventLower', [1 1], 'EventUpper', [Inf Inf]);
```

The two columns have different directions:

- Column 1 describes **Y1 given Y2 = 3**.
- Column 2 describes **Y2 given Y1 = 2**.

`Mean`, `PZero` and `EventProbability` are n × 2. Here `EventProbability` gives the conditional probability that the corresponding count is positive. `given` can also be n × 2 for row-specific conditioning values.

## 6. Simulate from known parameters

Simulation needs predictor rows and model parameters, but no observed `Y`:

```matlab
rng(123);
n = 400;
x = randn(n,1);
data = struct('X', [ones(n,1), x], 'W', ones(n,1), 'Z', ones(n,1));

truth.Beta = [log(2), log(3); 0.20, -0.15];
truth.Delta = log([0.7, 0.5]);
truth.Gamma = [0.3; -0.1; 0.1; 0.2];
truth.Tau = 1;

[data.Y, sampling] = BOMR.simulate(data, truth, 'K', 1, 'Seed', 123);
model = BOMR(data, 'K', 1, 'Tau', 1, 'Seed', 123);
```

The simulator uses conditional rejection sampling without truncating the count support. `sampling` reports proposals, rounds and acceptance fraction. A supplied seed makes the draws reproducible and the simulator restores the caller's random-number state afterward. It simulates independent rows, even if cluster labels are present.

| Parameter | Shape |
|---|---|
| `Beta` | p × 2, matching `X`. |
| `Delta` | q × 2, matching `W`; coefficients are on the log-dispersion scale. |
| `Gamma` | `(K+1)^2 × d`, matching `Z`. |
| `Tau` | Positive scalar. |
| `Specification` | Included automatically in fitted parameters; records order, thresholds and marginal families. |

`Gamma` represents association predictors, not correlations. For K=1, its rows are **BB, HB, BH, HH**: the first margin's feature varies fastest. This is also the order in `QRows`; it differs from the grouped `DivergenceContributions` order. Use `Q` or count/event summaries for interpretation rather than treating `Gamma` as a correlation matrix.

For higher-order simulation, supply `K` and matching `Thresholds`, or use a fitted parameter struct containing its `Specification`. Poisson columns of `Delta` must be zero. Restricted models require inactive `Gamma` coordinates to be exactly zero.

## 7. Model-order selection and restrictions

```matlab
selection = BOMR.selectK(data, [1 2 3], [2 4], ...
    'NumStarts', 3, 'Seed', 123);
disp(selection.Comparison);
selection.SelectedK
```

The threshold sequence has `max(orders)-1` entries; each order uses the corresponding prefix. `Models` contains the fitted objects, and the comparison records errors for unsuccessful candidates. `SelectedK` minimizes BIC among converged finite-BIC fits, not only those with reliable inference; check the selected fit's diagnostics separately. If none qualifies, it is NaN.

Orders generally have different, nonnested dependence links. `selectK` therefore does **not** supply an across-order likelihood-ratio test. Its BIC is conditional on the chosen thresholds; with clustered data it remains a working row-likelihood summary.

For restrictions within the same order and fixed tau:

```matlab
restricted = BOMR(data, 'K', 1, 'Tau', 1, 'FitRestrictions', true);
restricted.Fit.Comparison
restricted.Fit.IndependenceTest
restricted.Fit.PositiveFeatureTest
```

The fits are stored under `Independent`, `Occurrence` and `BOMR`. Occurrence-only retains the BB channel. Check each test's `Available`, `Method` and `Reason`. Ordinary restriction tests are withheld when tau is estimated because it is unidentified under the restricted model. With clusters, eligible tests use cluster-robust Wald inference.

## 8. Tau profiles and advanced evaluation

```matlab
profile = model.profileTau(logspace(log10(0.1), log10(3), 15));
disp(profile.Profile);
```

Every grid point refits the nuisance coefficients with tau fixed. At least three distinct positive values are required, and `ReferenceTau` (default 1) is included automatically. The output also records an attempted adaptive-tau fit.

The default profile is descriptive. `RegularReference=true` requests a conditional chi-square reference, subject to convergence, inference and support-enclosure checks. Read `RegularReferenceAvailable`, `SupportEnclosed` and `Note`. A finite grid is not an exact confidence interval, and weak-identification calibration is not implemented.

Two further static methods are available:

```matlab
prediction = BOMR.evaluate(new_data, parameters);
eta = BOMR.predictorFromTheta(new_data, parameters, prediction.ThetaRows);
```

`evaluate` returns the same distribution summaries without needing a model object. `predictorFromTheta` inverts the pointwise dependence link for a strictly admissible target theta: its output is n × `(K+1)^2` association predictors, **not** a fitted `Gamma` matrix or a regression across observations.

## 9. Save, reload and reproduce

```matlab
save('my_model.mat', 'model');
loaded = load('my_model.mat', 'model');
result = loaded.model.predict(new_data);
```

Keep `BOMR.m` on the MATLAB path when loading saved objects. For lighter storage, save `fit.Parameters` and use `BOMR.evaluate`; retain the original predictor coding and scaling too. A warm start uses `'InitialParameters', fit.Parameters` with a matching specification.

This release renames the former `BNBRK` class and full-model label to `BOMR`. Results now use `Fit.BOMR`, `prediction.BOMR` and `scores.BOMR`; the full-model option is `'Model','BOMR'`. Old serialized class objects are not automatically converted. Keep the older code to read those objects, or refit with the new scripts. When reusing an old plain parameter struct, change `Specification.Model` from `'BNBRK'` to `'BOMR'` for the full model; retain its numerical parameters and other specification fields.

## Requirements and help

- MATLAB; this package has been tested with R2026a.
- Optimization Toolbox for fitting (`fminunc`).
- Statistics and Machine Learning Toolbox for simulation (`poissrnd`).
- No R or parallel toolbox is needed by the class itself. The separate full empirical workflow uses R for copula benchmarks and can use parallel workers.

Use `help BOMR`, `help BOMR.simulate`, `help BOMR.conditional`, or the corresponding method name for concise help inside MATLAB.
