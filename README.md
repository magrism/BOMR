# BOMR: empirical analysis and toy example

Open either script in MATLAB and press Run:

- **RUN_EMPIRICAL.m**: use `mode = "refit"` to fit the selected 45-parameter BOMR-1 model on the training and full samples, or `mode = "search"` to repeat model selection, final inference and copula benchmarks. Refit starts from the bundled CSVs and uses three starting points by default.
- **EXAMPLE_BOMR.m**: set the true parameters, simulate count data, estimate the model from those counts, assess holdout predictions and predict joint events. Replace the data block to use your own data.

Only three support files are needed, all in `Functions/`:

- `BOMR.m`: the model class, including simulation, estimation and prediction.
- `empirical_search.m`: the complete empirical search, inference and benchmark workflow.
- `copula_benchmarks.R`: the competing copula models used by the full search.

The refit and toy example need only the model class. All search helpers are local to `empirical_search.m`; its opening section lists the analysis stages in order.

## Class documentation

Read [BOMR_GUIDE.md](BOMR_GUIDE.md) for a quick start, data and parameter shapes, all public methods, fitting options, diagnostics and prediction examples. MATLAB help is also available through `help BOMR` and, for example, `help BOMR.simulate`.

## Results

Each run creates a new folder under `results/runs/Empirical/` or `results/runs/Example/`.

Empirical refits save both fitted models and their covariance matrices, input/settings files, predictions, and `Selected_model.xlsx` with fit summaries, coefficients and diagnostics. Each fit is saved as soon as it finishes. Search runs save their intermediate fits and detailed tables under `intermediate/`. The toy example saves the simulated data and true parameters in `Example.mat`, plus `Simulated_counts.csv` and the estimation outputs.

The scripts recreate output folders when needed. Delete `results/runs/` to clear generated runs before sharing; it is already excluded from Git.

## Requirements

MATLAB with Optimization Toolbox and Statistics and Machine Learning Toolbox; tested with R2026a. Empirical refits run serially. The search uses Parallel Computing Toolbox where available and otherwise runs serially.

Only the full empirical search needs R with **GJRM**, **gamlss.dist** and **jsonlite** for the competing copula models. Reference versions: GJRM 0.2.6.8 and gamlss.dist 6.1.11. If automatic discovery fails, set `BNRN_SECTION6_RSCRIPT` to the Rscript executable and `BNRN_SECTION6_RLIB` to the package-library folder.

## Data note

The original CSVs are preserved unchanged. The analysis pools them and recreates the paper's stratified split, then scales continuous predictors using the training sample. The paper labels the data MEPS 2012, while the original research code labels them 2008; this discrepancy remains unresolved.
## License

The code and documentation are licensed under the [MIT License](LICENSE). Bundled data and third-party dependencies remain subject to their respective terms.
