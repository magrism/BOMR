function resultsFolder = empirical_search(prepareOnly)
    % Run model selection, final inference and the empirical copula benchmarks.
    if nargin < 1
        prepareOnly = false;
    end
    sourceFolder = fileparts(mfilename('fullpath'));
    packageFolder = fileparts(sourceFolder);
    runID = [char(datetime('now', 'Format', 'yyyyMMdd_HHmmss_SSS')) '_search'];
    resultsFolder = fullfile(packageFolder, 'results', 'runs', 'Empirical', runID);
    work = fullfile(resultsFolder, 'intermediate');
    classes = fullfile(work, 'Classes');
    screening = fullfile(work, 'Empirical');
    final = fullfile(screening, 'Tau');
    benchmarks = fullfile(screening, 'Benchmark_table');
    for folder = {classes, final, benchmarks}
        mkdir(folder{1});
    end
    copyfile(fullfile(sourceFolder, 'BOMR.m'), classes);
    copyfile(fullfile(sourceFolder, 'empirical_search.m'), classes);
    copyfile(fullfile(sourceFolder, 'copula_benchmarks.R'), benchmarks);
    copyfile(fullfile(packageFolder, 'data', 'raw'), fullfile(work, 'Data'));
    if prepareOnly
        return
    end

    previousPath = path;
    cleanup = onCleanup(@()path(previousPath));
    addpath(classes);
    sourceFile = fullfile(classes, 'empirical_search.m');
    configure_r(fullfile(benchmarks, 'copula_benchmarks.R'));
    % Ignore stale input/output overrides from earlier interactive sessions.
    names = {'BNRN_RUN_MODE', 'BNRN_TAU_SELECTION_MODE', 'BNRN_TAU_FINAL_MODE', 'BNRN_SECTION6_MODE', 'BNRN_QCI_MODE', ...
             'BNRN_SCREENING_FILE', 'BNRN_TAU_FINAL_INPUT', 'BNRN_SECTION6_INPUT_DIR', 'BNRN_SECTION6_OUTPUT_DIR', 'BNRN_CLASS_DIR', ...
             'BNRN_SECTION6_RUN_GJRM', 'BNRN_SECTION6_RENDER_FIGURES'};
    values = cellfun(@getenv, names, 'UniformOutput', false);
    environmentCleanup = onCleanup(@()restore_environment(names, values));
    for j = 1:numel(names)
        setenv(names{j}, '');
    end
    setenv('BNRN_SECTION6_RENDER_FIGURES', 'false');

    fprintf('Empirical search: %s\n', resultsFolder);
    run_screening(screening, sourceFile);
    run_selection(final, sourceFile);
    run_refinement(final, sourceFile);
    run_inference(final, sourceFile);
    run_correlations(final, sourceFile);
    run_benchmarks(benchmarks, sourceFile);
    fprintf('Search results saved in: %s\n', resultsFolder);
end

function restore_environment(names, values)
    for j = 1:numel(names)
        setenv(names{j}, values{j});
    end
end

%% Screening
function run_screening(stageDirectory, sourceFile)
    runMode = string(getenv('BNRN_RUN_MODE'));
    if strlength(runMode) == 0
        runMode = "full";
    end

    scriptPath = sourceFile;
    experimentDir = stageDirectory;
    projectRoot = fileparts(experimentDir);
    addpath(fullfile(projectRoot, 'Classes'));
    cfg = screening_configuration(experimentDir, projectRoot, runMode);
    assert(exist('BOMR', 'class') == 8, 'BOMR class was not found.');
    assert(exist('fminunc', 'file') == 2, 'Optimization Toolbox is required.');

    fprintf('BNRN model screening | mode: %s | Hessian: off\n', cfg.RunMode);
    raw = screening_load_meps_source(cfg);
    [trainTable, testTable, splitInfo] = screening_stratified_split(raw, cfg);
    [trainTable, testTable, scaling] = screening_standardize_continuous(trainTable, testTable, cfg.ContinuousNames);
    if cfg.RunMode == "smoke"
        trainTable = trainTable(1:min(cfg.SmokeTrainingRows, height(trainTable)), :);
        testTable = testTable(1:min(cfg.SmokeTestRows, height(testTable)), :);
    end
    D = screening_covariate_dictionary();
    assert(rank(empirical_predictors(trainTable)) == numel(D.ColumnNames), 'The screening design is rank deficient.');

    matFile = fullfile(experimentDir, cfg.MatFileName);
    xlsxFile = fullfile(experimentDir, cfg.ExcelFileName);
    started = datetime('now', 'TimeZone', 'local');
    parallelInfo = screening_ensure_parallel_pool(cfg);
    cfg.UseParallel = parallelInfo.Enabled;

    Results = struct;
    Results.Status = "Running";
    Results.Protocol = cfg;
    Results.Protocol.Started = started;
    Results.Protocol.ScriptPath = scriptPath;
    Results.Protocol.ScriptSHA256 = screening_sha256_file(scriptPath);
    Results.Protocol.BOMRImplementation = BOMR.Implementation;
    Results.Protocol.BOMRPaperSHA256 = BOMR.PaperSHA256;
    Results.Protocol.ParallelExecution = parallelInfo;
    Results.Data = struct('SourceSummary', screening_describe_source(raw), 'Split', splitInfo, ...
                          'Scaling', scaling, 'CovariateDictionary', D, ...
                          'TrainingSummary', screening_sample_summary(trainTable, "Training"), ...
                          'TestSummary', screening_sample_summary(testTable, "Test"), ...
                          'TrainingTable', trainTable, 'TestTable', testTable);
    save(matFile, 'Results', '-v7.3');

    nextId = 1;
    fprintf('\nStage 1: four marginal-family specifications\n');
    [marginSpecs, nextId] = screening_margin_family_specs(D, cfg, nextId);
    marginRecords = screening_fit_batch(marginSpecs, trainTable, D, cfg);
    eligible = [marginRecords.Converged] & isfinite([marginRecords.BIC]);
    assert(any(eligible), 'No marginal-family specification passed the optimizer/score audit.');
    criterion = [marginRecords.BIC];
    criterion(~eligible) = Inf;
    [~, selectedMarginIndex] = min(criterion);
    selectedMargins = marginRecords(selectedMarginIndex).Families;
    fprintf('Selected margins by BIC: %s / %s\n', selectedMargins(1), selectedMargins(2));
    Results.MarginFamilyRecords = marginRecords;
    Results.SelectedMargins = selectedMargins;
    Results.Records = marginRecords;
    Results.Status = "Margin families complete";
    save(matFile, 'Results', '-v7.3');

    fprintf('\nStage 2: marginal beam search (budget %d candidate records)\n', cfg.MarginalBudget);
    [marginalRecords, nextId] = screening_marginal_beam_search(marginRecords(selectedMarginIndex), ...
                                                               selectedMargins, trainTable, D, cfg, nextId);
    Results.MarginalSearchRecords = marginalRecords;
    Results.Records = [marginRecords, marginalRecords];
    Results.Status = "Marginal search complete";
    save(matFile, 'Results', '-v7.3');

    fprintf('\nStage 3: joint association and K search\n');
    jointCap = cfg.TotalCandidateCap - numel(marginRecords) - numel(marginalRecords);
    jointSpecs = screening_joint_candidate_specs(marginalRecords, selectedMargins, D, cfg, nextId, jointCap);
    fprintf('Joint candidates: %d\n', numel(jointSpecs));
    jointRecords = screening_fit_in_chunks(jointSpecs, trainTable, D, cfg, ...
                                           @(partial)screening_checkpoint_joint(partial, Results, marginRecords, marginalRecords, matFile));
    Results.JointSearchRecords = jointRecords;
    Results.Records = [marginRecords, marginalRecords, jointRecords];
    Results.Ranking = screening_records_table(Results.Records, D);
    Results.StateAudit = screening_states_table(Results.Records, D);
    Results.Status = "Complete";
    Results.Protocol.Completed = datetime('now', 'TimeZone', 'local');
    Results.Protocol.ElapsedSeconds = seconds(Results.Protocol.Completed - started);
    Results.Protocol.RecordedCandidates = numel(Results.Records);
    Results.Protocol.ActualEstimations = sum(~[Results.Records.ReusedFit]);
    Results.Protocol.HessianEvaluations = 0;
    assert(Results.Protocol.RecordedCandidates <= cfg.TotalCandidateCap, ...
           'The candidate cap was exceeded.');
    assert(all([Results.Records.NoHessianVerified] | ~[Results.Records.FitAttempted]), ...
           'At least one screening fit appears to have computed a Hessian.');
    save(matFile, 'Results', '-v7.3');
    screening_export_screening_workbook(Results, xlsxFile);

    jointOK = Results.Ranking.Stage == "Joint" & Results.Ranking.Converged;
    if any(jointOK)
        q = Results.Ranking(jointOK, :);
        [~, ib] = min(q.BIC);
        [~, ia] = min(q.AIC);
        fprintf('\nBIC leader: %s (BIC %.3f)\n', q.CandidateID(ib), q.BIC(ib));
        fprintf('AIC leader: %s (AIC %.3f)\n', q.CandidateID(ia), q.AIC(ia));
    end
    fprintf('Completed %d recorded candidates (%d actual fits).\nMAT: %s\nExcel: %s\n', ...
            Results.Protocol.RecordedCandidates, Results.Protocol.ActualEstimations, matFile, xlsxFile);

    %% LOCAL FUNCTIONS

end

function cfg = screening_configuration(experimentDir, projectRoot, runMode)
    cfg = struct;
    cfg.ProtocolVersion = "BNRN-screen-v1";
    cfg.RunMode = lower(string(runMode));
    assert(ismember(cfg.RunMode, ["smoke", "full"]), 'BNRN_RUN_MODE must be smoke or full.');
    cfg.ExperimentDirectory = experimentDir;
    cfg.ProjectRoot = projectRoot;
    cfg.SourceTrainFile = fullfile(projectRoot, 'Data', 'train.csv');
    cfg.SourceTestFile = fullfile(projectRoot, 'Data', 'test.csv');
    cfg.SourceDescription = '2008 MEPS data distributed with GJRM; frozen local CSV source.';
    cfg.Seed = 20260926;
    cfg.TrainingFraction = .70;
    cfg.ContinuousNames = {'bmi', 'income', 'age', 'education'};
    cfg.ResponseNames = {'dvisit', 'ndvisit'};
    cfg.CandidateMargins = ["Poisson", "Poisson"; "Poisson", "NB2"; "NB2", "Poisson"; "NB2", "NB2"];
    cfg.KCandidates = [1 2 3];
    cfg.ThresholdSequence = [2 4];
    cfg.Tau = 1;
    cfg.TotalCandidateCap = 500;
    cfg.MarginalBudget = 150;
    cfg.MarginalBeamWidth = 5;
    cfg.MarginalLeaders = 5;
    cfg.AssociationLibrarySize = 23;
    cfg.NumStarts = 1;
    cfg.MaxIterations = 600;
    cfg.MaxFunctionEvaluations = 60000;
    cfg.UseParallel = true;
    cfg.NumWorkers = 3;
    cfg.ChunkSize = 12;
    cfg.SmokeTrainingRows = 500;
    cfg.SmokeTestRows = 200;
    if cfg.RunMode == "smoke"
        cfg.KCandidates = 1;
        cfg.MarginalBudget = 5;
        cfg.MarginalBeamWidth = 2;
        cfg.MarginalLeaders = 2;
        cfg.AssociationLibrarySize = 2;
        cfg.MaxIterations = 180;
        cfg.MaxFunctionEvaluations = 12000;
        cfg.UseParallel = false;
        cfg.ChunkSize = 4;
        cfg.MatFileName = 'BNRN_ModelScreening_SMOKE.mat';
        cfg.ExcelFileName = 'BNRN_ModelScreening_SMOKE.xlsx';
    else
        cfg.MatFileName = 'BNRN_ModelScreening_Results.mat';
        cfg.ExcelFileName = 'BNRN_ModelScreening_Tables.xlsx';
    end
    cfg.SelectionRule = ['Training-sample likelihood only; marginal families selected by BIC; ' ...
                         'deterministic beam search over complete covariate blocks in the mean and dispersion predictors; ' ...
                         'five leading marginal specifications crossed with 23 association structures and K=1,2,3; ' ...
                         'protected Marra-covariate BNRN candidates at every K use all mean blocks, the union of the paper dispersion blocks, and income plus region in association; ' ...
                         'strong hierarchy forces every association covariate into the mean predictor; ' ...
                         'failed optimizer/score audits are recorded but excluded from ranking; test data are unused for selection.'];
end

function t = screening_load_meps_source(cfg)
    assert(isfile(cfg.SourceTrainFile) && isfile(cfg.SourceTestFile), 'Frozen MEPS source files are missing.');
    a = readtable(cfg.SourceTrainFile, 'VariableNamingRule', 'preserve');
    b = readtable(cfg.SourceTestFile, 'VariableNamingRule', 'preserve');
    t = [a; b];
    required = [string(cfg.ResponseNames), "bmi", "income", "age", "education", "ethnicity", ...
                "region", "gender", "hypertension", "hyperlipidemia"];
    assert(all(ismember(required, string(t.Properties.VariableNames))), 'Required variables are missing.');
    t = t(:, cellstr(required));
    assert(~any(ismissing(t), 'all'), 'Missing values are not allowed.');
    assert(all(t.dvisit >= 0 & fix(t.dvisit) == t.dvisit) && all(t.ndvisit >= 0 & fix(t.ndvisit) == t.ndvisit), ...
           'Responses must be nonnegative integer counts.');
end

function [tr, te, info] = screening_stratified_split(t, cfg)
    y1 = t.dvisit;
    y2 = t.ndvisit;
    stratum = double(y1 > 0) + 2 * double(y2 > 0) + 4 * double(y1 >= 3) + 8 * double(y2 >= 3);
    rs = RandStream('mt19937ar', 'Seed', cfg.Seed);
    isTrain = false(height(t), 1);
    for s = unique(stratum)'
        ix = find(stratum == s);
        ix = ix(randperm(rs, numel(ix)));
        isTrain(ix(1:floor(cfg.TrainingFraction * numel(ix)))) = true;
    end
    tr = t(isTrain, :);
    te = t(~isTrain, :);
    info = struct('Seed', cfg.Seed, 'TrainingFraction', cfg.TrainingFraction, ...
                  'TrainingRows', height(tr), 'TestRows', height(te), 'TrainingIndices', find(isTrain), ...
                  'TestIndices', find(~isTrain), 'StratumDefinition', ...
                  'I(Y1>0)+2I(Y2>0)+4I(Y1>=3)+8I(Y2>=3)', ...
                  'StratumCounts', groupsummary(table(stratum, isTrain), {'stratum', 'isTrain'}));
end

function [tr, te, S] = screening_standardize_continuous(tr, te, names)
    Variable = string(names(:));
    Center = zeros(numel(names), 1);
    Scale = Center;
    for j = 1:numel(names)
        nm = names{j};
        Center(j) = mean(tr.(nm));
        Scale(j) = std(tr.(nm));
        assert(isfinite(Scale(j)) && Scale(j) > 0, 'Cannot standardize %s.', nm);
        tr.(nm) = (tr.(nm) - Center(j)) / Scale(j);
        te.(nm) = (te.(nm) - Center(j)) / Scale(j);
    end
    S = table(Variable, Center, Scale);
end

function D = screening_covariate_dictionary()
    D = struct;
    D.ColumnNames = ["Intercept", "BMI", "Income", "Age", "Education", ...
                     "Ethnicity_Black", "Ethnicity_NativeAmerican", "Ethnicity_Other", ...
                     "Region_Midwest", "Region_South", "Region_West", "Gender_Male", "Hypertension", "Hyperlipidemia"];
    D.GroupNames = ["BMI", "Income", "Age", "Education", "Ethnicity", "Region", "Gender", "Hypertension", "Hyperlipidemia"];
    D.GroupColumns = {2, 3, 4, 5, 6:8, 9:11, 12, 13, 14};
    D.ReferenceCategories = table(["Ethnicity"; "Region"; "Gender"; "Hypertension"; "Hyperlipidemia"], ...
                                  ["White"; "Northeast"; "Female"; "No"; "No"], 'VariableNames', {'Variable', 'ReferenceCategory'});
end

function d = screening_make_design(t, state, D)
    base = empirical_predictors(t);
    d = struct('Y', [t.dvisit, t.ndvisit], ...
               'X', base(:, shared_selected_columns(state.Mean, D)), ...
               'W', base(:, shared_selected_columns(state.Dispersion, D)), ...
               'Z', base(:, shared_selected_columns(state.Association, D)));
end

function s = screening_state_value(D, meanMask, dispersionMask, associationMask)
    g = numel(D.GroupNames);
    if nargin < 2
        meanMask = true(1, g);
    end
    if nargin < 3
        dispersionMask = true(1, g);
    end
    if nargin < 4
        associationMask = false(1, g);
    end
    s = struct('Mean', logical(meanMask), 'Dispersion', logical(dispersionMask), 'Association', logical(associationMask));
end

function [specs, nextId] = screening_margin_family_specs(D, cfg, nextId)
    s = screening_state_value(D, true(1, numel(D.GroupNames)), true(1, numel(D.GroupNames)), false(1, numel(D.GroupNames)));
    specs = repmat(screening_blank_spec(), size(cfg.CandidateMargins, 1), 1);
    for j = 1:numel(specs)
        specs(j) = screening_make_spec(nextId, "Margin family", "", cfg.CandidateMargins(j, :), "Independent", 1, s, "Full margins");
        nextId = nextId + 1;
    end
end

function [records, nextId] = screening_marginal_beam_search(seedRecord, families, tr, D, cfg, nextId)
    g = numel(D.GroupNames);
    s = screening_state_value(D, true(1, g), true(1, g), false(1, g));
    if all(families == "Poisson")
        s.Dispersion(:) = false;
    end
    seed = seedRecord;
    seed.CandidateID = screening_candidate_id(nextId);
    nextId = nextId + 1;
    seed.Stage = "Marginal";
    seed.ParentID = seedRecord.CandidateID;
    seed.State = s;
    seed.MeanSignature = screening_mask_string(s.Mean);
    seed.DispersionSignature = screening_mask_string(s.Dispersion);
    seed.AssociationSignature = screening_mask_string(s.Association);
    seed.AssociationLabel = "Intercept only";
    seed.ReusedFit = true;
    records = seed;
    seen = containers.Map(char(screening_state_signature(s)), true);
    frontier = 1;
    while numel(records) < cfg.MarginalBudget
        childSpecs = repmat(screening_blank_spec(), 0, 1);
        childKeys = strings(0, 1);
        for rr = frontier
            parent = records(rr);
            components = "Mean";
            if any(families ~= "Poisson")
                components = [components, "Dispersion"];
            end
            for component = components
                active = find(parent.State.(component));
                for gg = active
                    child = parent.State;
                    child.(component)(gg) = false;
                    key = screening_state_signature(child);
                    if ~isKey(seen, char(key))
                        seen(char(key)) = true;
                        sp = screening_make_spec(nextId, "Marginal", parent.CandidateID, families, "Independent", 1, child, ...
                                                 component + " drop " + D.GroupNames(gg));
                        nextId = nextId + 1;
                        childSpecs(end + 1, 1) = sp;
                        childKeys(end + 1, 1) = key; %#ok<AGROW>
                    end
                end
            end
        end
        if isempty(childSpecs)
            break
        end
        [~, ord] = sort(childKeys);
        childSpecs = childSpecs(ord);
        remain = cfg.MarginalBudget - numel(records);
        childSpecs = childSpecs(1:min(remain, numel(childSpecs)));
        layer = screening_fit_batch(childSpecs, tr, D, cfg);
        startIx = numel(records) + 1;
        records = [records, layer]; %#ok<AGROW>
        layerIx = startIx:numel(records);
        good = [records(layerIx).Converged] & isfinite([records(layerIx).BIC]);
        layerIx = layerIx(good);
        if isempty(layerIx)
            break
        end
        [~, ord] = sort([records(layerIx).BIC]);
        frontier = layerIx(ord(1:min(cfg.MarginalBeamWidth, numel(ord))));
        fprintf('  marginal candidates completed: %d/%d\n', numel(records), cfg.MarginalBudget);
    end
end

function specs = screening_joint_candidate_specs(marginalRecords, families, D, cfg, nextId, jointCap)
    good = [marginalRecords.Converged] & isfinite([marginalRecords.BIC]);
    pool = find(good);
    [~, ord] = sort([marginalRecords(pool).BIC]);
    pool = pool(ord(1:min(cfg.MarginalLeaders, numel(ord))));
    [assocMasks, assocLabels] = screening_association_library(D);
    assocMasks = assocMasks(1:min(cfg.AssociationLibrarySize, size(assocMasks, 1)), :);
    assocLabels = assocLabels(1:size(assocMasks, 1));
    specs = repmat(screening_blank_spec(), 0, 1);
    seen = containers.Map('KeyType', 'char', 'ValueType', 'logical');

    % Protected paper-covariate analogue. BOMR uses one shared W design, so W
    % contains the union of the two paper dispersion equations. The BNRN model
    % remains linear and uses the margins selected above; no spline is introduced.
    marra = screening_marra_covariate_state(D);
    for K = cfg.KCandidates
        sp = screening_make_spec(nextId, "Joint", "Marra paper covariates", families, "BOMR", K, marra, ...
                                 "Marra: income and region");
        sp.NamedSpecification = "Marra covariates";
        specs(end + 1, 1) = sp; %#ok<AGROW>
        seen(char(string(K) + "|" + screening_state_signature(marra))) = true;
        nextId = nextId + 1;
    end
    for p = pool
        for a = 1:size(assocMasks, 1)
            for K = cfg.KCandidates
                s = marginalRecords(p).State;
                s.Association = assocMasks(a, :);
                s.Mean = s.Mean | s.Association; % strong hierarchy
                key = char(string(K) + "|" + screening_state_signature(s));
                if isKey(seen, key)
                    continue
                end
                seen(key) = true;
                specs(end + 1, 1) = screening_make_spec(nextId, "Joint", marginalRecords(p).CandidateID, ...
                                                        families, "BOMR", K, s, assocLabels(a)); %#ok<AGROW>
                nextId = nextId + 1;
            end
        end
    end
    if numel(specs) > jointCap
        specs = specs(1:jointCap);
    end
end

function s = screening_marra_covariate_state(D)
    g = numel(D.GroupNames);
    meanMask = true(1, g);
    dispersionMask = false(1, g);
    associationMask = false(1, g);
    % BMI, income, age, ethnicity, region, gender: union of the two published
    % dispersion equations. Income and region enter the dependence equation.
    dispersionMask([1 2 3 5 6 7]) = true;
    associationMask([2 6]) = true;
    s = screening_state_value(D, meanMask, dispersionMask, associationMask);
end

function [M, L] = screening_association_library(D)
    g = numel(D.GroupNames);
    M = false(23, g);
    L = strings(23, 1);
    row = 1;
    L(row) = "Intercept only";
    row = row + 1;
    for j = 1:g
        M(row, j) = true;
        L(row) = "Only " + D.GroupNames(j);
        row = row + 1;
    end
    for j = 1:g
        M(row, :) = true;
        M(row, j) = false;
        L(row) = "All except " + D.GroupNames(j);
        row = row + 1;
    end
    M(row, [3 5 7]) = true;
    L(row) = "Demographic: age, ethnicity, gender";
    row = row + 1;
    M(row, [2 4 6]) = true;
    L(row) = "Socioeconomic/geographic: income, education, region";
    row = row + 1;
    M(row, [1 8 9]) = true;
    L(row) = "Health: BMI, hypertension, hyperlipidemia";
    row = row + 1;
    M(row, :) = true;
    L(row) = "All covariates";
end

function s = screening_blank_spec()
    s = struct('CandidateID', "", 'Stage', "", 'ParentID', "", 'Families', strings(1, 2), ...
               'Model', "", 'K', NaN, 'State', struct('Mean', [], 'Dispersion', [], 'Association', []), ...
               'AssociationLabel', "", 'NamedSpecification', "");
end

function s = screening_make_spec(id, stage, parent, families, model, K, state, label)
    s = screening_blank_spec();
    s.CandidateID = screening_candidate_id(id);
    s.Stage = stage;
    s.ParentID = string(parent);
    s.Families = string(families);
    s.Model = string(model);
    s.K = K;
    s.State = state;
    s.AssociationLabel = string(label);
end

function id = screening_candidate_id(n)
    id = string(sprintf('C%04d', n));
end

function records = screening_fit_batch(specs, tr, D, cfg)
    n = numel(specs);
    out = cell(n, 1);
    if cfg.UseParallel && n > 1
        parfor j = 1:n
            out{j} = screening_fit_one(specs(j), tr, D, cfg);
        end
    else
        for j = 1:n
            out{j} = screening_fit_one(specs(j), tr, D, cfg);
        end
    end
    records = [out{:}];
end

function records = screening_fit_in_chunks(specs, tr, D, cfg, checkpoint)
    records = repmat(screening_blank_record(screening_blank_spec()), 1, 0);
    n = numel(specs);
    for first = 1:cfg.ChunkSize:n
        last = min(n, first + cfg.ChunkSize - 1);
        batch = screening_fit_batch(specs(first:last), tr, D, cfg);
        records = [records, batch]; %#ok<AGROW>
        checkpoint(records);
        fprintf('  joint candidates completed: %d/%d\n', numel(records), n);
    end
end

function screening_checkpoint_joint(partial, base, marginRecords, marginalRecords, file)
    R = base;
    R.Status = "Joint search running";
    R.MarginFamilyRecords = marginRecords;
    R.MarginalSearchRecords = marginalRecords;
    R.JointSearchRecords = partial;
    R.Records = [marginRecords, marginalRecords, partial];
    Results = R;
    save(file, 'Results', '-v7.3');
end

function r = screening_fit_one(spec, tr, D, cfg)
    r = screening_blank_record(spec);
    r.FitAttempted = true;
    r.NoHessianVerified = true;
    timer = tic;
    try
        data = screening_make_design(tr, spec.State, D);
        thresholds = cfg.ThresholdSequence(1:max(0, spec.K - 1));
        model = BOMR(data, 'K', spec.K, 'Thresholds', thresholds, ...
                      'MarginFamily', cellstr(spec.Families), 'Tau', cfg.Tau, 'EstimateTau', false, ...
                      'Model', char(spec.Model), 'NumStarts', cfg.NumStarts, 'ComputeInference', false, ...
                      'MaxIterations', cfg.MaxIterations, 'MaxFunctionEvaluations', cfg.MaxFunctionEvaluations, ...
                      'Seed', cfg.Seed + str2double(extractAfter(spec.CandidateID, 1)), 'Display', 'off');
        f = model.Fit.(char(spec.Model));
        r.Parameters = f.Parameters;
        r.NumParameters = f.NumParameters;
        r.LogLikelihood = f.LogLikelihood;
        r.AIC = f.AIC;
        r.BIC = f.BIC;
        r.Converged = f.Converged;
        r.ExitFlag = f.ExitFlag;
        r.MeanScoreInfinityNorm = f.Diagnostics.MeanScoreInfinityNorm;
        r.ScaledMeanScoreInfinityNorm = f.Diagnostics.ScaledMeanScoreInfinityNorm;
        r.MinCornerFactor = f.Diagnostics.MinCornerFactor;
        r.NearBoundary = f.Diagnostics.NearBoundary;
        r.OptimizationIterations = screening_nested_number(f.Optimizer, 'iterations');
        r.FunctionEvaluations = screening_nested_number(f.Optimizer, 'funcCount');
        r.ElapsedSeconds = f.Seconds;
        r.NoHessianVerified = all(isnan(f.ObservedInformation), 'all') && all(isnan(f.Covariance), 'all');
    catch ex
        r.ErrorIdentifier = string(ex.identifier);
        r.ErrorMessage = string(ex.message);
        r.ElapsedSeconds = toc(timer);
    end
end

function r = screening_blank_record(spec)
    r = struct('CandidateID', spec.CandidateID, 'Stage', spec.Stage, 'ParentID', spec.ParentID, ...
               'Families', spec.Families, 'Model', spec.Model, 'K', spec.K, 'State', spec.State, ...
               'MeanSignature', screening_mask_string(spec.State.Mean), 'DispersionSignature', screening_mask_string(spec.State.Dispersion), ...
               'AssociationSignature', screening_mask_string(spec.State.Association), 'AssociationLabel', spec.AssociationLabel, ...
               'NamedSpecification', spec.NamedSpecification, ...
               'FitAttempted', false, 'ReusedFit', false, 'Parameters', [], ...
               'NumParameters', NaN, 'LogLikelihood', NaN, 'AIC', NaN, 'BIC', NaN, 'Converged', false, ...
               'ExitFlag', NaN, 'MeanScoreInfinityNorm', NaN, 'ScaledMeanScoreInfinityNorm', NaN, ...
               'MinCornerFactor', NaN, 'NearBoundary', false, 'OptimizationIterations', NaN, ...
               'FunctionEvaluations', NaN, 'ElapsedSeconds', NaN, 'NoHessianVerified', false, ...
               'ErrorIdentifier', "", 'ErrorMessage', "");
end

function x = screening_nested_number(s, name)
    x = NaN;
    if isstruct(s) && isfield(s, name) && isnumeric(s.(name)) && isscalar(s.(name))
        x = s.(name);
    end
end

function z = screening_mask_string(mask)
    if isempty(mask)
        z = "";
    else
        z = string(char('0' + logical(mask)));
    end
end

function z = screening_state_signature(s)
    z = "M" + screening_mask_string(s.Mean) + "_D" + screening_mask_string(s.Dispersion) + "_A" + screening_mask_string(s.Association);
end

function T = screening_records_table(R, D)
    n = numel(R);
    CandidateID = strings(n, 1);
    Stage = CandidateID;
    ParentID = CandidateID;
    Model = CandidateID;
    Margin1 = CandidateID;
    Margin2 = CandidateID;
    AssociationStructure = CandidateID;
    NamedSpecification = CandidateID;
    K = nan(n, 1);
    MeanBlocks = CandidateID;
    DispersionBlocks = CandidateID;
    AssociationBlocks = CandidateID;
    NumParameters = K;
    LogLikelihood = K;
    AIC = K;
    BIC = K;
    Converged = false(n, 1);
    ExitFlag = K;
    ScaledScore = K;
    MinCornerFactor = K;
    NearBoundary = Converged;
    Iterations = K;
    FunctionEvaluations = K;
    ElapsedSeconds = K;
    NoHessianVerified = Converged;
    ReusedFit = Converged;
    ErrorIdentifier = CandidateID;
    ErrorMessage = CandidateID;
    for j = 1:n
        r = R(j);
        CandidateID(j) = r.CandidateID;
        Stage(j) = r.Stage;
        ParentID(j) = r.ParentID;
        Model(j) = r.Model;
        Margin1(j) = r.Families(1);
        Margin2(j) = r.Families(2);
        K(j) = r.K;
        MeanBlocks(j) = screening_block_text(r.State.Mean, D);
        DispersionBlocks(j) = screening_block_text(r.State.Dispersion, D);
        AssociationBlocks(j) = screening_block_text(r.State.Association, D);
        AssociationStructure(j) = r.AssociationLabel;
        NamedSpecification(j) = r.NamedSpecification;
        NumParameters(j) = r.NumParameters;
        LogLikelihood(j) = r.LogLikelihood;
        AIC(j) = r.AIC;
        BIC(j) = r.BIC;
        Converged(j) = r.Converged;
        ExitFlag(j) = r.ExitFlag;
        ScaledScore(j) = r.ScaledMeanScoreInfinityNorm;
        MinCornerFactor(j) = r.MinCornerFactor;
        NearBoundary(j) = r.NearBoundary;
        Iterations(j) = r.OptimizationIterations;
        FunctionEvaluations(j) = r.FunctionEvaluations;
        ElapsedSeconds(j) = r.ElapsedSeconds;
        NoHessianVerified(j) = r.NoHessianVerified;
        ReusedFit(j) = r.ReusedFit;
        ErrorIdentifier(j) = r.ErrorIdentifier;
        ErrorMessage(j) = r.ErrorMessage;
    end
    T = table(CandidateID, Stage, ParentID, Model, Margin1, Margin2, K, MeanBlocks, DispersionBlocks, ...
              AssociationBlocks, AssociationStructure, NamedSpecification, NumParameters, LogLikelihood, AIC, BIC, Converged, ...
              ExitFlag, ScaledScore, MinCornerFactor, NearBoundary, Iterations, FunctionEvaluations, ...
              ElapsedSeconds, NoHessianVerified, ReusedFit, ErrorIdentifier, ErrorMessage);
    T.AICRank = nan(n, 1);
    T.BICRank = nan(n, 1);
    T.DeltaAIC = nan(n, 1);
    T.DeltaBIC = nan(n, 1);
    ok = T.Converged & isfinite(T.AIC) & isfinite(T.BIC);
    ix = find(ok);
    if ~isempty(ix)
        [~, o] = sort(T.AIC(ix));
        T.AICRank(ix(o)) = (1:numel(ix))';
        T.DeltaAIC(ix) = T.AIC(ix) - min(T.AIC(ix));
        [~, o] = sort(T.BIC(ix));
        T.BICRank(ix(o)) = (1:numel(ix))';
        T.DeltaBIC(ix) = T.BIC(ix) - min(T.BIC(ix));
    end
end

function z = screening_block_text(mask, D)
    if isempty(mask) || ~any(mask)
        z = "Intercept only";
    else
        z = strjoin(D.GroupNames(mask), ", ");
    end
end

function T = screening_states_table(R, D)
    n = numel(R) * 3 * numel(D.GroupNames);
    CandidateID = strings(n, 1);
    Component = CandidateID;
    Covariate = CandidateID;
    Included = false(n, 1);
    row = 0;
    for j = 1:numel(R)
        for component = ["Mean", "Dispersion", "Association"]
            for g = 1:numel(D.GroupNames)
                row = row + 1;
                CandidateID(row) = R(j).CandidateID;
                Component(row) = component;
                Covariate(row) = D.GroupNames(g);
                Included(row) = R(j).State.(component)(g);
            end
        end
    end
    T = table(CandidateID, Component, Covariate, Included);
end

function screening_export_screening_workbook(R, file)
    if isfile(file)
        delete(file);
    end
    T = R.Ranking;
    joint = T.Stage == "Joint" & T.Converged;
    writetable(T, file, 'Sheet', 'All_Candidates');
    writetable(sortrows(T(joint, :), "BIC"), file, 'Sheet', 'BIC_Ranking');
    writetable(sortrows(T(joint, :), "AIC"), file, 'Sheet', 'AIC_Ranking');
    writetable(T(T.Stage == "Margin family", :), file, 'Sheet', 'Margin_Families');
    writetable(T(T.Stage == "Marginal", :), file, 'Sheet', 'Marginal_Search');
    writetable(T(T.Stage == "Joint", :), file, 'Sheet', 'Joint_Search');
    writetable(T(strlength(T.NamedSpecification) > 0, :), file, 'Sheet', 'Marra_Covariates');
    writetable(R.StateAudit, file, 'Sheet', 'Candidate_States');
    writetable(T(~T.Converged, :), file, 'Sheet', 'Failed_Fits');
    writetable([R.Data.TrainingSummary; R.Data.TestSummary], file, 'Sheet', 'Sample');
    writetable(R.Data.Scaling, file, 'Sheet', 'Scaling');
    writetable(R.Data.CovariateDictionary.ReferenceCategories, file, 'Sheet', 'References');
    writetable(screening_protocol_table(R), file, 'Sheet', 'Protocol');
end

function T = screening_protocol_table(R)
    Key = ["Protocol version"; "Run mode"; "Selection rule"; "Candidate cap"; "Recorded candidates"; ...
           "Actual estimations"; "Hessian evaluations"; "Training rows"; "Test rows"; "Started"; "Completed"; "Elapsed seconds"; "Script SHA256"];
    Value = [string(R.Protocol.ProtocolVersion); string(R.Protocol.RunMode); string(R.Protocol.SelectionRule); ...
             string(R.Protocol.TotalCandidateCap); string(R.Protocol.RecordedCandidates); string(R.Protocol.ActualEstimations); ...
             string(R.Protocol.HessianEvaluations); string(height(R.Data.TrainingTable)); string(height(R.Data.TestTable)); ...
             string(R.Protocol.Started); string(R.Protocol.Completed); string(R.Protocol.ElapsedSeconds); string(R.Protocol.ScriptSHA256)];
    T = table(Key, Value);
end

function info = screening_ensure_parallel_pool(cfg)
    info = struct('Requested', cfg.UseParallel, 'RequestedWorkers', cfg.NumWorkers, ...
                  'Enabled', false, 'Workers', 0, 'ClusterProfile', "");
    if ~cfg.UseParallel || ~license('test', 'Distrib_Computing_Toolbox')
        return
    end
    try
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool('local', cfg.NumWorkers);
        end
        addAttachedFiles(pool, {which('BOMR'), which('empirical_search')});
        info.Enabled = true;
        info.Workers = pool.NumWorkers;
        info.ClusterProfile = string(pool.Cluster.Profile);
    catch err
        warning('BOMR:SerialFallback', 'Parallel setup failed; using serial execution: %s', err.message);
    end
end

function T = screening_sample_summary(t, label)
    Sample = string(label);
    N = height(t);
    DoctorMean = mean(t.dvisit);
    DoctorVariance = var(t.dvisit);
    DoctorZero = mean(t.dvisit == 0);
    NonDoctorMean = mean(t.ndvisit);
    NonDoctorVariance = var(t.ndvisit);
    NonDoctorZero = mean(t.ndvisit == 0);
    BothZero = mean(t.dvisit == 0 & t.ndvisit == 0);
    BothPositive = mean(t.dvisit > 0 & t.ndvisit > 0);
    T = table(Sample, N, DoctorMean, DoctorVariance, DoctorZero, NonDoctorMean, NonDoctorVariance, NonDoctorZero, BothZero, BothPositive);
end

function S = screening_describe_source(t)
    S = struct('Rows', height(t), 'Columns', width(t), 'VariableNames', {t.Properties.VariableNames}, ...
               'DoctorMinimum', min(t.dvisit), 'DoctorMaximum', max(t.dvisit), ...
               'NonDoctorMinimum', min(t.ndvisit), 'NonDoctorMaximum', max(t.ndvisit));
end

function h = screening_sha256_file(path)
    fid = fopen(path, 'rb');
    assert(fid >= 0, 'Cannot open script for hashing.');
    guard = onCleanup(@()fclose(fid));
    bytes = fread(fid, Inf, '*uint8');
    md = java.security.MessageDigest.getInstance('SHA-256');
    md.update(bytes);
    h = upper(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2)', 1, []));
end

%% Selection
function run_selection(stageDirectory, sourceFile)

    scriptFile = sourceFile;
    assert(isfile(scriptFile), 'Cannot resolve this script''s full path.');
    scriptDirectory = stageDirectory;
    cfg = selection_configuration(scriptDirectory);

    fprintf('BNRN estimated-tau model selection | mode: %s\n', cfg.Mode);
    fprintf('Screening input: %s\n', cfg.ScreeningFile);
    addpath(cfg.ClassesDirectory);

    loaded = load(cfg.ScreeningFile, 'Results');
    assert(isfield(loaded, 'Results'), 'The screening MAT file must contain Results.');
    screening = loaded.Results;
    selection_validate_screening(screening, cfg);
    cfg.ThresholdSequence = screening.Protocol.ThresholdSequence;

    dictionary = screening.Data.CovariateDictionary;
    trainingTable = screening.Data.TrainingTable;
    testTable = screening.Data.TestTable;
    if cfg.Mode == "smoke"
        trainingTable = selection_sample_table(trainingTable, cfg.SmokeTrainingRows, cfg.Seed);
        testTable = selection_sample_table(testTable, cfg.SmokeTestRows, cfg.Seed + 1);
    end

    [candidateRecords, candidateAudit] = selection_select_candidates(screening.Records, cfg);
    fprintf('Selected %d candidates: %d per K.\n', numel(candidateRecords), cfg.LeadersPerK);

    [useParallel, pool, parallelNote] = selection_prepare_parallel_pool(cfg);
    candidateResults = cell(numel(candidateRecords), 1);
    if useParallel
        fprintf('Estimating candidates across %d process workers.\n', pool.NumWorkers);
        parfor j = 1:numel(candidateRecords)
            candidateResults{j} = selection_fit_candidate(candidateRecords(j), trainingTable, testTable, ...
                                                          dictionary, cfg);
        end
    else
        fprintf('Estimating candidates serially: %s\n', parallelNote);
        for j = 1:numel(candidateRecords)
            candidateResults{j} = selection_fit_candidate(candidateRecords(j), trainingTable, testTable, ...
                                                          dictionary, cfg);
        end
    end

    comparison = selection_candidate_comparison(candidateResults, candidateAudit, cfg);
    eligible = comparison.Converged & isfinite(comparison.BIC);
    if cfg.Mode == "full"
        for k = cfg.KCandidates
            assert(any(eligible & comparison.K == k), 'No estimated-tau candidate converged for K=%d.', k);
        end
        assert(any(eligible), 'No estimated-tau candidate converged.');
    elseif ~any(eligible)
        warning('BNRN:SmokeConvergence', 'No smoke candidate passed the score audit; selecting the best finite fit for workflow validation only.');
        eligible = isfinite(comparison.BIC);
    end
    criterion = comparison.BIC;
    criterion(~eligible) = Inf;
    [~, selectedIndex] = min(criterion);
    comparison.Selected = false(height(comparison), 1);
    comparison.Selected(selectedIndex) = true;
    selectedRecord = candidateRecords(selectedIndex);
    selectedScreen = candidateResults{selectedIndex};
    fprintf('Selected %s (K=%d) by training-sample BIC.\n', ...
            selectedRecord.CandidateID, selectedRecord.K);

    partial = selection_assemble_partial(cfg, screening, candidateRecords, candidateAudit, ...
                                         candidateResults, comparison, selectedIndex, parallelNote, useParallel, pool, ...
                                         trainingTable, testTable, scriptFile);
    TauSelectionResults = partial;
    save(cfg.OutputMat, 'TauSelectionResults', '-v7.3');

    fprintf('Running full inference for the selected training-sample model.\n');
    [selectedTraining, trainingAttempts] = selection_fit_with_inference(selectedRecord, ...
                                                                        trainingTable, testTable, dictionary, selectedScreen.BestFit.Parameters, cfg, "training");

    fprintf('Refitting the frozen selected specification to the complete sample.\n');
    fullTable = [trainingTable; testTable];
    [selectedFullSample, fullAttempts] = selection_fit_with_inference(selectedRecord, ...
                                                                      fullTable, table(), dictionary, selectedTraining.Fit.Parameters, cfg, "full sample");

    summary = selection_summary_table(comparison, selectedIndex, selectedTraining, selectedFullSample, ...
                                      height(trainingTable), height(testTable), height(fullTable));
    finalCoefficients = selection_coefficient_table(selectedFullSample.Fit.Coefficients);
    trainingDiagnostics = selection_diagnostics_table(selectedTraining.Fit, trainingAttempts, "Training");
    fullDiagnostics = selection_diagnostics_table(selectedFullSample.Fit, fullAttempts, "Full sample");
    finalState = selection_state_table(selectedRecord.State, dictionary);
    attemptsTable = selection_attempts_table(candidateResults);
    protocolTable = selection_protocol_table(cfg, screening, parallelNote, useParallel, pool, ...
                                             height(trainingTable), height(testTable));
    covarianceTable = selection_covariance_table(selectedFullSample.Fit);

    TauSelectionResults = partial;
    TauSelectionResults.Status = selection_status_from_fits(selectedTraining.Fit, selectedFullSample.Fit);
    TauSelectionResults.Completed = datetime('now', 'TimeZone', 'local');
    TauSelectionResults.SelectedCandidateID = selectedRecord.CandidateID;
    TauSelectionResults.SelectedIndex = selectedIndex;
    TauSelectionResults.SelectedRecord = selectedRecord;
    TauSelectionResults.SelectedTraining = selectedTraining;
    TauSelectionResults.SelectedTrainingAttempts = trainingAttempts;
    TauSelectionResults.SelectedFullSample = selectedFullSample;
    TauSelectionResults.SelectedFullSampleAttempts = fullAttempts;
    TauSelectionResults.Data.FullTable = fullTable;
    TauSelectionResults.Tables = struct('Summary', summary, 'CandidateComparison', comparison, ...
                                        'CandidateSelectionAudit', candidateAudit, 'CandidateAttempts', attemptsTable, ...
                                        'FinalCoefficients', finalCoefficients, 'FinalState', finalState, ...
                                        'TrainingDiagnostics', trainingDiagnostics, 'FullDiagnostics', fullDiagnostics, ...
                                        'FullCovariance', covarianceTable, 'Protocol', protocolTable);

    save(cfg.OutputMat, 'TauSelectionResults', '-v7.3');
    selection_write_workbook(cfg.OutputExcel, TauSelectionResults.Tables);
    selection_validate_outputs(cfg);

    fprintf('\nCompleted estimated-tau selection.\n');
    fprintf('  Selected: %s | K=%d\n', selectedRecord.CandidateID, selectedRecord.K);
    fprintf('  Training tau: %.6f | BIC: %.3f | holdout mean log score: %.6f\n', ...
            selectedTraining.Fit.Parameters.Tau, selectedTraining.Fit.BIC, ...
            selectedTraining.HoldoutMeanLogScore);
    fprintf('  Full-sample tau: %.6f | inference reliable: %d\n', ...
            selectedFullSample.Fit.Parameters.Tau, selectedFullSample.Fit.Diagnostics.InferenceReliable);
    fprintf('  MAT: %s\n', cfg.OutputMat);
    fprintf('  Excel: %s\n', cfg.OutputExcel);

    %% Local functions
end

function cfg = selection_configuration(scriptDirectory)
    mode = lower(strtrim(string(getenv('BNRN_TAU_SELECTION_MODE'))));
    if strlength(mode) == 0
        mode = "full";
    end
    assert(any(mode == ["full", "smoke"]), 'BNRN_TAU_SELECTION_MODE must be full or smoke.');

    projectRoot = fileparts(fileparts(scriptDirectory));
    classesDirectory = fullfile(projectRoot, 'Classes');
    assert(isfile(fullfile(classesDirectory, 'BOMR.m')), 'Missing BOMR class directory: %s', classesDirectory);

    inputOverride = strtrim(string(getenv('BNRN_SCREENING_FILE')));
    if strlength(inputOverride) > 0
        screeningFile = char(inputOverride);
    else
        candidates = {fullfile(fileparts(scriptDirectory), 'BNRN_ModelScreening_Results.mat'), ...
                      fullfile(scriptDirectory, 'BNRN_ModelScreening_Results.mat')};
        screeningFile = '';
        for j = 1:numel(candidates)
            if isfile(candidates{j})
                screeningFile = candidates{j};
                break
            end
        end
    end
    assert(~isempty(screeningFile) && isfile(screeningFile), ...
           'Cannot locate BNRN_ModelScreening_Results.mat. Set BNRN_SCREENING_FILE.');

    parallelText = lower(strtrim(string(getenv('BNRN_TAU_SELECTION_PARALLEL'))));
    if strlength(parallelText) == 0
        useParallel = true;
    else
        assert(any(parallelText == ["true", "false", "1", "0"]), ...
               'BNRN_TAU_SELECTION_PARALLEL must be true or false.');
        useParallel = any(parallelText == ["true", "1"]);
    end
    workersText = strtrim(string(getenv('BNRN_TAU_SELECTION_WORKERS')));
    if strlength(workersText) == 0
        numWorkers = 3;
    else
        numWorkers = str2double(workersText);
        assert(isfinite(numWorkers) && numWorkers >= 1 && fix(numWorkers) == numWorkers, ...
               'BNRN_TAU_SELECTION_WORKERS must be a positive integer.');
    end

    cfg = struct;
    cfg.Started = datetime('now', 'TimeZone', 'local');
    cfg.Mode = mode;
    cfg.ScreeningFile = screeningFile;
    cfg.ClassesDirectory = classesDirectory;
    cfg.OutputDirectory = scriptDirectory;
    cfg.KCandidates = [1 2 3];
    cfg.LeadersPerK = 3;
    cfg.InitialTauValues = [.2 1];
    cfg.SelectionCriterion = "BIC";
    cfg.UseParallel = useParallel;
    cfg.NumWorkers = numWorkers;
    cfg.NumStarts = 1;
    cfg.RescueNumStarts = 3;
    cfg.MaxIterations = 1000;
    cfg.MaxFunctionEvaluations = 100000;
    cfg.Seed = 20261011;
    cfg.SmokeTrainingRows = 600;
    cfg.SmokeTestRows = 250;
    suffix = '';
    if mode == "smoke"
        cfg.LeadersPerK = 1;
        cfg.InitialTauValues = .2;
        cfg.NumStarts = 1;
        cfg.RescueNumStarts = 1;
        cfg.MaxIterations = 350;
        cfg.MaxFunctionEvaluations = 35000;
        suffix = '_SMOKE';
    end
    cfg.OutputMat = fullfile(scriptDirectory, ['BNRN_TauSelection_AllResults' suffix '.mat']);
    cfg.OutputExcel = fullfile(scriptDirectory, ['BNRN_TauSelection_Tables' suffix '.xlsx']);
end

function selection_validate_screening(R, cfg)
    assert(isstruct(R) && isfield(R, 'Status') && R.Status == "Complete", ...
           'The screening results are not complete.');
    assert(isfield(R, 'Records') && isfield(R, 'Data') && isfield(R, 'Protocol'), ...
           'The screening result lacks records, data, or protocol.');
    assert(all(ismember(cfg.KCandidates, R.Protocol.KCandidates)), ...
           'The screening results do not contain every requested K.');
    assert(R.Protocol.Tau == 1, 'Expected the original screening models to use tau=1.');
    assert(isfield(R.Data, 'TrainingTable') && isfield(R.Data, 'TestTable') && ...
           isfield(R.Data, 'CovariateDictionary'), 'Incomplete saved data protocol.');
    assert(height(R.Data.TrainingTable) > 0 && height(R.Data.TestTable) > 0, ...
           'Training or test data are empty.');
end

function T = selection_sample_table(T, n, seed)
    if height(T) <= n
        return
    end
    previous = rng;
    guard = onCleanup(@()rng(previous));
    rng(seed, 'twister');
    idx = sort(randperm(height(T), n));
    T = T(idx, :);
end

function [selected, audit] = selection_select_candidates(records, cfg)
    stage = string({records.Stage});
    model = string({records.Model});
    converged = [records.Converged];
    bic = [records.BIC];
    selectedIndices = [];
    withinRank = [];
    for k = cfg.KCandidates
        ix = find(stage == "Joint" & model == "BOMR" & converged & isfinite(bic) & [records.K] == k);
        assert(numel(ix) >= cfg.LeadersPerK, 'Fewer than %d eligible candidates for K=%d.', cfg.LeadersPerK, k);
        [~, order] = sort(bic(ix), 'ascend');
        chosen = ix(order(1:cfg.LeadersPerK));
        selectedIndices = [selectedIndices, chosen]; %#ok<AGROW>
        withinRank = [withinRank, 1:cfg.LeadersPerK]; %#ok<AGROW>
    end
    selected = records(selectedIndices);
    CandidateID = string({selected.CandidateID})';
    K = [selected.K]';
    WithinKFixedTauBICRank = withinRank';
    FixedTauAIC = [selected.AIC]';
    FixedTauBIC = [selected.BIC]';
    FixedTauParameters = [selected.NumParameters]';
    MeanSignature = string({selected.MeanSignature})';
    DispersionSignature = string({selected.DispersionSignature})';
    AssociationSignature = string({selected.AssociationSignature})';
    audit = table(CandidateID, K, WithinKFixedTauBICRank, FixedTauParameters, ...
                  FixedTauAIC, FixedTauBIC, MeanSignature, DispersionSignature, AssociationSignature);
end

function out = selection_fit_candidate(record, trainingTable, testTable, D, cfg)
    trainData = shared_make_design(trainingTable, record.State, D);
    testData = shared_make_design(testTable, record.State, D);
    attempts = cell(numel(cfg.InitialTauValues), 1);
    for a = 1:numel(cfg.InitialTauValues)
        startTau = cfg.InitialTauValues(a);
        initial = record.Parameters;
        warm = struct('Fit', [], 'Seconds', 0, 'ErrorIdentifier', "", 'ErrorMessage', "");
        if abs(startTau - record.Parameters.Tau) > eps(max(1, record.Parameters.Tau)) * 8
            warm = selection_fixed_tau_warm_start(record, trainData, initial, startTau, cfg);
            if ~isempty(warm.Fit) && isfinite(warm.Fit.LogLikelihood)
                initial = warm.Fit.Parameters;
            end
        end
        attempts{a} = selection_fit_attempt(record, trainData, testData, initial, ...
                                            startTau, false, cfg.NumStarts, cfg);
        attempts{a}.WarmStartFit = warm.Fit;
        attempts{a}.WarmStartSeconds = warm.Seconds;
        attempts{a}.WarmStartErrorIdentifier = warm.ErrorIdentifier;
        attempts{a}.WarmStartErrorMessage = warm.ErrorMessage;
    end
    best = selection_choose_attempt(attempts, false);
    out = struct('CandidateID', record.CandidateID, 'K', record.K, 'Record', record, ...
                 'Attempts', {attempts}, 'BestAttemptIndex', best, ...
                 'BestFit', attempts{best}.Fit, 'HoldoutLogPMF', attempts{best}.HoldoutLogPMF, ...
                 'HoldoutMeanLogScore', attempts{best}.HoldoutMeanLogScore, ...
                 'ErrorMessage', attempts{best}.ErrorMessage);
end

function warm = selection_fixed_tau_warm_start(record, trainData, initial, startTau, cfg)
    warm = struct('Fit', [], 'Seconds', NaN, 'ErrorIdentifier', "", 'ErrorMessage', "");
    timer = tic;
    try
        initial.Tau = startTau;
        model = BOMR(trainData, 'K', record.K, 'Thresholds', selection_thresholds_for(record.K, cfg), ...
                      'MarginFamily', record.Families, 'VariancePower', shared_variance_power(record), ...
                      'Tau', startTau, 'EstimateTau', false, 'Model', 'BOMR', ...
                      'FitRestrictions', false, 'ComputeInference', false, ...
                      'InitialParameters', initial, 'NumStarts', 1, ...
                      'MaxIterations', cfg.MaxIterations, 'MaxFunctionEvaluations', cfg.MaxFunctionEvaluations, ...
                      'Display', 'off');
        warm.Fit = model.Fit.BOMR;
    catch ex
        warm.ErrorIdentifier = string(ex.identifier);
        warm.ErrorMessage = string(ex.message);
    end
    warm.Seconds = toc(timer);
end

function attempt = selection_fit_attempt(record, trainData, testData, initial, startTau, computeInference, numStarts, cfg)
    attempt = struct('StartTau', startTau, 'Fit', [], 'HoldoutLogPMF', [], ...
                     'HoldoutMeanLogScore', NaN, 'Seconds', NaN, 'ErrorIdentifier', "", 'ErrorMessage', "", ...
                     'WarmStartFit', [], 'WarmStartSeconds', 0, 'WarmStartErrorIdentifier', "", ...
                     'WarmStartErrorMessage', "");
    timer = tic;
    try
        initial.Tau = startTau;
        thresholds = selection_thresholds_for(record.K, cfg);
        variancePower = shared_variance_power(record);
        model = BOMR(trainData, 'K', record.K, 'Thresholds', thresholds, ...
                      'MarginFamily', record.Families, 'VariancePower', variancePower, ...
                      'Tau', startTau, 'EstimateTau', true, 'Model', 'BOMR', ...
                      'FitRestrictions', false, 'ComputeInference', computeInference, ...
                      'InitialParameters', initial, 'NumStarts', numStarts, ...
                      'MaxIterations', cfg.MaxIterations, 'MaxFunctionEvaluations', cfg.MaxFunctionEvaluations, ...
                      'Display', 'off');
        attempt.Fit = model.Fit.BOMR;
        if ~isempty(testData)
            prediction = model.predict(testData).BOMR;
            attempt.HoldoutLogPMF = prediction.LogPMF;
            attempt.HoldoutMeanLogScore = mean(prediction.LogPMF);
        end
    catch ex
        attempt.ErrorIdentifier = string(ex.identifier);
        attempt.ErrorMessage = string(ex.message);
    end
    attempt.Seconds = toc(timer);
end

function ix = selection_choose_attempt(attempts, requireInference)
    n = numel(attempts);
    score = -inf(n, 3);
    for j = 1:n
        if isempty(attempts{j}.Fit)
            continue
        end
        f = attempts{j}.Fit;
        reliable = false;
        if isfield(f, 'Diagnostics') && isfield(f.Diagnostics, 'InferenceReliable')
            reliable = f.Diagnostics.InferenceReliable;
        end
        score(j, :) = [requireInference && reliable, f.Converged, f.LogLikelihood];
    end
    if requireInference && ~any(score(:, 1) > 0)
        score(:, 1) = 0;
    end
    [~, order] = sortrows(score, [-1 -2 -3]);
    ix = order(1);
    assert(~isempty(attempts{ix}.Fit), 'Every fit attempt failed.');
end

function T = selection_candidate_comparison(results, audit, cfg)
    n = numel(results);
    EstimatedTau = nan(n, 1);
    EstimatedParameters = EstimatedTau;
    LogLikelihood = EstimatedTau;
    AIC = EstimatedTau;
    BIC = EstimatedTau;
    HoldoutMeanLogScore = EstimatedTau;
    Converged = false(n, 1);
    ScaledScore = EstimatedTau;
    MinCornerFactor = EstimatedTau;
    TotalSeconds = EstimatedTau;
    StartsTried = EstimatedTau;
    BestStartTau = EstimatedTau;
    ErrorMessage = strings(n, 1);
    for j = 1:n
        r = results{j};
        f = r.BestFit;
        StartsTried(j) = numel(r.Attempts);
        TotalSeconds(j) = sum(cellfun(@(x)x.Seconds + x.WarmStartSeconds, r.Attempts));
        BestStartTau(j) = r.Attempts{r.BestAttemptIndex}.StartTau;
        ErrorMessage(j) = r.ErrorMessage;
        if isempty(f)
            continue
        end
        EstimatedTau(j) = f.Parameters.Tau;
        EstimatedParameters(j) = f.NumParameters;
        LogLikelihood(j) = f.LogLikelihood;
        AIC(j) = f.AIC;
        BIC(j) = f.BIC;
        HoldoutMeanLogScore(j) = r.HoldoutMeanLogScore;
        Converged(j) = f.Converged;
        ScaledScore(j) = f.Diagnostics.ScaledMeanScoreInfinityNorm;
        MinCornerFactor(j) = f.Diagnostics.MinCornerFactor;
    end
    T = [audit, table(EstimatedTau, EstimatedParameters, LogLikelihood, AIC, BIC, ...
                      HoldoutMeanLogScore, Converged, ScaledScore, MinCornerFactor, TotalSeconds, ...
                      StartsTried, BestStartTau, ErrorMessage)];
    T.AICChangeFromFixed = T.AIC - T.FixedTauAIC;
    T.BICChangeFromFixed = T.BIC - T.FixedTauBIC;
    if cfg.Mode == "smoke"
        % The fixed-tau values came from the original full training sample, so
        % they are not comparable with information criteria from smoke subsets.
        T.AICChangeFromFixed(:) = NaN;
        T.BICChangeFromFixed(:) = NaN;
    end
    T.DeltaAIC = nan(n, 1);
    T.DeltaBIC = nan(n, 1);
    ok = T.Converged & isfinite(T.AIC) & isfinite(T.BIC);
    T.DeltaAIC(ok) = T.AIC(ok) - min(T.AIC(ok));
    T.DeltaBIC(ok) = T.BIC(ok) - min(T.BIC(ok));
end

function [out, attempts] = selection_fit_with_inference(record, trainingTable, testTable, D, initial, cfg, label)
    trainData = shared_make_design(trainingTable, record.State, D);
    if isempty(testTable)
        testData = [];
    else
        testData = shared_make_design(testTable, record.State, D);
    end
    first = selection_fit_attempt(record, trainData, testData, initial, initial.Tau, true, 1, cfg);
    attempts = {first};
    if isempty(first.Fit) || ~first.Fit.Diagnostics.InferenceReliable
        fprintf('%s inference audit failed; starting rescue fit.\n', label);
        rescueInitial = initial;
        if ~isempty(first.Fit)
            rescueInitial = first.Fit.Parameters;
        end
        rescue = selection_fit_attempt(record, trainData, testData, rescueInitial, rescueInitial.Tau, ...
                                       true, cfg.RescueNumStarts, cfg);
        attempts{end + 1} = rescue;
    end
    best = selection_choose_attempt(attempts, true);
    winner = attempts{best};
    out = struct('Label', label, 'Fit', winner.Fit, ...
                 'HoldoutLogPMF', winner.HoldoutLogPMF, ...
                 'HoldoutMeanLogScore', winner.HoldoutMeanLogScore, ...
                 'BestAttemptIndex', best, 'ErrorMessage', winner.ErrorMessage);
end

function r = selection_thresholds_for(K, cfg)
    r = selection_cfg_threshold_sequence(cfg);
    r = r(1:max(0, K - 1));
end

function r = selection_cfg_threshold_sequence(cfg)
    % The screened empirical protocol used thresholds 2 and 4.
    r = [2 4];
    if isfield(cfg, 'ThresholdSequence')
        r = cfg.ThresholdSequence;
    end
end

function partial = selection_assemble_partial(cfg, screening, records, audit, results, comparison, ...
                                              selectedIndex, parallelNote, useParallel, pool, trainingTable, testTable, scriptFile)
    partial = struct;
    partial.Status = "ScreeningComplete";
    partial.Started = cfg.Started;
    partial.Protocol = struct('ProtocolVersion', "BNRN-estimated-tau-selection-v1", ...
                              'Mode', cfg.Mode, 'SelectionCriterion', cfg.SelectionCriterion, ...
                              'SelectionSample', "Training sample only", 'HoldoutUsedForSelection', false, ...
                              'KCandidates', cfg.KCandidates, 'LeadersPerK', cfg.LeadersPerK, ...
                              'InitialTauValues', cfg.InitialTauValues, 'EstimateTau', true, ...
                              'ScreeningComputeInference', false, 'SelectedComputeInference', true, ...
                              'ParallelRequested', cfg.UseParallel, 'ParallelUsed', useParallel, ...
                              'Workers', shared_worker_count(pool, useParallel), 'ParallelNote', parallelNote, ...
                              'ScriptFile', scriptFile, 'ScreeningFile', cfg.ScreeningFile, ...
                              'BOMRImplementation', BOMR.Implementation, 'BOMRPaperSHA256', BOMR.PaperSHA256);
    partial.OriginalScreeningProtocol = screening.Protocol;
    partial.CandidateRecords = records;
    partial.CandidateSelectionAudit = audit;
    partial.CandidateResults = results;
    partial.CandidateComparison = comparison;
    partial.ProvisionalSelectedIndex = selectedIndex;
    partial.Data = struct('SourceSummary', screening.Data.SourceSummary, ...
                          'Split', screening.Data.Split, 'Scaling', screening.Data.Scaling, ...
                          'CovariateDictionary', screening.Data.CovariateDictionary, ...
                          'TrainingTable', trainingTable, 'TestTable', testTable);
end

function T = selection_summary_table(C, ix, train, full, nTrain, nTest, nFull)
    metric = ["Selected candidate"; "Dependence order K"; "Training observations"; ...
              "Holdout observations"; "Full-sample observations"; "Training parameters"; ...
              "Training tau estimate"; "Training log likelihood"; "Training AIC"; ...
              "Training BIC"; "Holdout mean log score"; "Training inference reliable"; ...
              "Full-sample parameters"; "Full-sample tau estimate"; ...
              "Full-sample log likelihood"; "Full-sample AIC"; "Full-sample BIC"; ...
              "Full-sample inference reliable"; "Selection rule"];
    value = [C.CandidateID(ix); string(C.K(ix)); string(nTrain); string(nTest); string(nFull); ...
             string(train.Fit.NumParameters); string(train.Fit.Parameters.Tau); ...
             string(train.Fit.LogLikelihood); string(train.Fit.AIC); string(train.Fit.BIC); ...
             string(train.HoldoutMeanLogScore); string(train.Fit.Diagnostics.InferenceReliable); ...
             string(full.Fit.NumParameters); string(full.Fit.Parameters.Tau); ...
             string(full.Fit.LogLikelihood); string(full.Fit.AIC); string(full.Fit.BIC); ...
             string(full.Fit.Diagnostics.InferenceReliable); ...
             "Lowest training-sample BIC; holdout used only for evaluation"];
    T = table(metric, value, 'VariableNames', {'Metric', 'Value'});
end

function T = selection_coefficient_table(T)
    component = strings(height(T), 1);
    component(startsWith(T.Parameter, "beta")) = "Mean";
    component(startsWith(T.Parameter, "delta")) = "Dispersion";
    component(startsWith(T.Parameter, "gamma")) = "Association";
    component(T.Parameter == "log_tau") = "Tau";
    T = addvars(T, component, 'Before', 1, 'NewVariableNames', 'Component');
end

function T = selection_diagnostics_table(fit, attempts, sample)
    d = fit.Diagnostics;
    names = string(fieldnames(d));
    values = strings(numel(names), 1);
    for j = 1:numel(names)
        v = d.(names(j));
        if isscalar(v)
            values(j) = string(v);
        else
            values(j) = string(mat2str(v));
        end
    end
    T = table(repmat(string(sample), numel(names), 1), names, values, ...
              'VariableNames', {'Sample', 'Diagnostic', 'Value'});
    extra = table(repmat(string(sample), 3, 1), ...
                  ["Fit attempts"; "Estimated tau"; "Log likelihood"], ...
                  [string(numel(attempts)); string(fit.Parameters.Tau); string(fit.LogLikelihood)], ...
                  'VariableNames', {'Sample', 'Diagnostic', 'Value'});
    T = [extra; T];
end

function T = selection_state_table(state, D)
    component = repelem(["Mean"; "Dispersion"; "Association"], numel(D.GroupNames));
    covariate = repmat(string(D.GroupNames(:)), 3, 1);
    included = [logical(state.Mean(:)); logical(state.Dispersion(:)); logical(state.Association(:))];
    T = table(component, covariate, included, 'VariableNames', {'Component', 'CovariateBlock', 'Included'});
end

function T = selection_attempts_table(results)
    CandidateID = strings(0, 1);
    K = zeros(0, 1);
    Attempt = zeros(0, 1);
    StartTau = zeros(0, 1);
    WarmStartConverged = false(0, 1);
    WarmStartSeconds = zeros(0, 1);
    EstimatedTau = zeros(0, 1);
    LogLikelihood = zeros(0, 1);
    AIC = zeros(0, 1);
    BIC = zeros(0, 1);
    HoldoutMeanLogScore = zeros(0, 1);
    Converged = false(0, 1);
    Seconds = zeros(0, 1);
    ErrorIdentifier = strings(0, 1);
    ErrorMessage = strings(0, 1);
    for j = 1:numel(results)
        r = results{j};
        for a = 1:numel(r.Attempts)
            x = r.Attempts{a};
            f = x.Fit;
            CandidateID(end + 1, 1) = r.CandidateID;
            K(end + 1, 1) = r.K;
            Attempt(end + 1, 1) = a; %#ok<AGROW>
            StartTau(end + 1, 1) = x.StartTau;
            HoldoutMeanLogScore(end + 1, 1) = x.HoldoutMeanLogScore; %#ok<AGROW>
            WarmStartConverged(end + 1, 1) = ~isempty(x.WarmStartFit) && x.WarmStartFit.Converged; %#ok<AGROW>
            WarmStartSeconds(end + 1, 1) = x.WarmStartSeconds; %#ok<AGROW>
            Seconds(end + 1, 1) = x.Seconds + x.WarmStartSeconds;
            ErrorIdentifier(end + 1, 1) = x.ErrorIdentifier; %#ok<AGROW>
            ErrorMessage(end + 1, 1) = x.ErrorMessage; %#ok<AGROW>
            if isempty(f)
                EstimatedTau(end + 1, 1) = NaN;
                LogLikelihood(end + 1, 1) = NaN;
                AIC(end + 1, 1) = NaN;
                BIC(end + 1, 1) = NaN;
                Converged(end + 1, 1) = false; %#ok<AGROW>
            else
                EstimatedTau(end + 1, 1) = f.Parameters.Tau;
                LogLikelihood(end + 1, 1) = f.LogLikelihood; %#ok<AGROW>
                AIC(end + 1, 1) = f.AIC;
                BIC(end + 1, 1) = f.BIC;
                Converged(end + 1, 1) = f.Converged; %#ok<AGROW>
            end
        end
    end
    T = table(CandidateID, K, Attempt, StartTau, WarmStartConverged, WarmStartSeconds, ...
              EstimatedTau, LogLikelihood, AIC, BIC, ...
              HoldoutMeanLogScore, Converged, Seconds, ErrorIdentifier, ErrorMessage);
end

function T = selection_protocol_table(cfg, screening, parallelNote, useParallel, pool, nTrain, nTest)
    item = ["Protocol version"; "Run mode"; "Selection sample"; "Holdout used for selection"; ...
            "Training observations"; "Holdout observations"; "Candidate K values"; ...
            "Candidates retained per K"; "Candidate selection rule"; "Tau treatment"; ...
            "Tau starting values"; "Candidate Hessians"; "Selected-model Hessian"; ...
            "Parallel requested"; "Parallel used"; "Workers"; "Parallel note"; ...
            "Original screening tau"; "Original screening file"];
    value = ["BNRN-estimated-tau-selection-v1"; cfg.Mode; "Training sample only"; "false"; ...
             string(nTrain); string(nTest); string(mat2str(cfg.KCandidates)); string(cfg.LeadersPerK); ...
             "Three lowest-BIC converged candidates within each K"; "Estimated"; ...
             string(mat2str(cfg.InitialTauValues)); "Not computed"; "Observed information computed"; ...
             string(cfg.UseParallel); string(useParallel); string(shared_worker_count(pool, useParallel)); ...
             string(parallelNote); string(screening.Protocol.Tau); string(cfg.ScreeningFile)];
    T = table(item, value, 'VariableNames', {'Item', 'Value'});
end

function T = selection_covariance_table(fit)
    names = cellstr(fit.Coefficients.Parameter);
    T = array2table(fit.Covariance, 'VariableNames', matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(names)));
    T = addvars(T, string(names(:)), 'Before', 1, 'NewVariableNames', 'Parameter');
end

function selection_write_workbook(path, tables)
    if isfile(path)
        delete(path);
    end
    writetable(tables.Summary, path, 'Sheet', 'Summary');
    writetable(tables.CandidateComparison, path, 'Sheet', 'Candidates');
    writetable(tables.CandidateSelectionAudit, path, 'Sheet', 'Candidate_Audit');
    writetable(tables.CandidateAttempts, path, 'Sheet', 'Candidate_Attempts');
    writetable(tables.FinalCoefficients, path, 'Sheet', 'Final_Coefficients');
    writetable(tables.FinalState, path, 'Sheet', 'Final_State');
    writetable(tables.TrainingDiagnostics, path, 'Sheet', 'Train_Diagnostics');
    writetable(tables.FullDiagnostics, path, 'Sheet', 'Full_Diagnostics');
    writetable(tables.FullCovariance, path, 'Sheet', 'Full_Covariance');
    writetable(tables.Protocol, path, 'Sheet', 'Protocol');
end

function status = selection_status_from_fits(training, full)
    if training.Diagnostics.InferenceReliable && full.Diagnostics.InferenceReliable
        status = "Complete";
    else
        status = "CompleteWithInferenceWarning";
    end
end

function [useParallel, pool, note] = selection_prepare_parallel_pool(cfg)
    useParallel = false;
    pool = [];
    note = "Parallel execution not requested.";
    if ~cfg.UseParallel
        return
    end
    if license('test', 'Distrib_Computing_Toolbox') ~= 1
        note = "Parallel Computing Toolbox unavailable; serial fallback used.";
        return
    end
    try
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool('Processes', cfg.NumWorkers);
            note = "Started a process-based pool.";
        else
            note = "Reused the existing parallel pool.";
        end
        addAttachedFiles(pool, {fullfile(cfg.ClassesDirectory, 'BOMR.m'), which('empirical_search')});
        useParallel = true;
    catch ex
        pool = [];
        note = "Parallel initialization failed; serial fallback used: " + string(ex.message);
        warning('BNRN:TauSelectionParallelFallback', '%s', note);
    end
end

function selection_validate_outputs(cfg)
    assert(isfile(cfg.OutputMat) && dir(cfg.OutputMat).bytes > 0, 'MAT output was not created.');
    assert(isfile(cfg.OutputExcel) && dir(cfg.OutputExcel).bytes > 0, 'Excel output was not created.');
    s = load(cfg.OutputMat, 'TauSelectionResults');
    assert(isfield(s, 'TauSelectionResults') && startsWith(s.TauSelectionResults.Status, "Complete"), ...
           'Saved MAT file did not pass completion validation.');
    expected = ["Summary", "Candidates", "Candidate_Audit", "Candidate_Attempts", ...
                "Final_Coefficients", "Final_State", "Train_Diagnostics", "Full_Diagnostics", ...
                "Full_Covariance", "Protocol"];
    actual = sheetnames(cfg.OutputExcel);
    assert(all(ismember(expected, actual)), 'Excel workbook is missing required sheets.');
end

%% Refinement
function run_refinement(stageDirectory, sourceFile)

    scriptFile = sourceFile;
    assert(isfile(scriptFile), 'Cannot resolve this script''s full path.');
    scriptDirectory = stageDirectory;
    cfg = refinement_configuration(scriptDirectory);
    addpath(cfg.ClassesDirectory);

    fprintf('BNRN final estimated-tau analysis | mode: %s\n', cfg.Mode);
    fprintf('Input: %s\n', cfg.InputFile);

    source = load(cfg.InputFile, 'TauSelectionResults');
    assert(isfield(source, 'TauSelectionResults'), ...
           'The input MAT file must contain TauSelectionResults.');
    selection = source.TauSelectionResults;
    refinement_validate_input(selection);

    D = selection.Data.CovariateDictionary;
    trainingTable = selection.Data.TrainingTable;
    testTable = selection.Data.TestTable;
    baseRecord = selection.SelectedRecord;
    assert(baseRecord.K == 1, 'Expected the estimated-tau BIC winner to have K=1.');
    bmi = find(string(D.GroupNames) == "BMI", 1);
    assert(~isempty(bmi) && baseRecord.State.Dispersion(bmi), ...
           'The selected model does not contain the dispersion BMI block.');

    if cfg.Mode == "smoke"
        trainingTable = refinement_sample_table(trainingTable, cfg.SmokeTrainingRows, cfg.Seed);
        testTable = refinement_sample_table(testTable, cfg.SmokeTestRows, cfg.Seed + 1);
    end
    fullTable = [trainingTable; testTable];

    baseTrainData = shared_make_design(trainingTable, baseRecord.State, D);
    baseTestData = shared_make_design(testTable, baseRecord.State, D);
    if cfg.Mode == "full"
        baseTraining = selection.SelectedTraining;
        assert(baseTraining.Fit.Diagnostics.InferenceReliable, ...
               'The saved unrestricted training fit has unreliable inference.');
        baseAttempts = {refinement_attempt_from_saved_fit(baseTraining.Fit, "Saved tau-selection fit")};
    else
        fprintf('Smoke mode: refitting the unrestricted model on the smoke sample.\n');
        [baseTraining, baseAttempts] = refinement_fit_with_inference(baseRecord, baseTrainData, ...
                                                                     baseTestData, selection.SelectedTraining.Fit.Parameters, cfg, "unrestricted training");
    end
    baseFit = baseTraining.Fit;

    reducedRecord = baseRecord;
    reducedRecord.CandidateID = "TAU_FINAL_DROP_DISP_BMI";
    reducedRecord.NamedSpecification = "Estimated-tau final refinement";
    reducedRecord.State.Dispersion(bmi) = false;
    reducedTrainData = shared_make_design(trainingTable, reducedRecord.State, D);
    reducedTestData = shared_make_design(testTable, reducedRecord.State, D);
    reducedInitial = refinement_project_parameters(baseFit.Parameters, baseRecord.State, ...
                                                   reducedRecord.State, D, baseRecord.K);

    fprintf('Fitting the nested model without dispersion BMI.\n');
    [reducedLikelihood, reducedLikelihoodAttempts] = refinement_fit_without_inference( ...
                                                                                      reducedRecord, reducedTrainData, reducedTestData, reducedInitial, cfg, ...
                                                                                      "reduced training likelihood");
    reducedFit = reducedLikelihood.Fit;

    baseHoldout = mean(BOMR.evaluate(baseTestData, baseFit.Parameters).LogPMF);
    reducedHoldout = reducedLikelihood.HoldoutMeanLogScore;
    [waldStatistic, waldDF, waldPValue, waldReliable] = refinement_block_wald( ...
                                                                              baseFit, baseRecord.State, D, "Dispersion", "BMI");
    lrStatistic = 2 * (baseFit.LogLikelihood - reducedFit.LogLikelihood);
    lrDF = baseFit.NumParameters - reducedFit.NumParameters;
    if reducedFit.Converged && lrDF > 0 && lrStatistic >= -cfg.LikelihoodTolerance
        lrStatistic = max(0, lrStatistic);
        lrPValue = gammainc(lrStatistic / 2, lrDF / 2, 'upper');
    else
        lrPValue = NaN;
    end

    removeBMI = reducedFit.Converged && isfinite(reducedFit.BIC) && ...
        reducedFit.BIC < baseFit.BIC && waldReliable && waldPValue >= cfg.Alpha && ...
        isfinite(lrPValue) && lrPValue >= cfg.Alpha;
    if removeBMI
        winnerRecord = reducedRecord;
        winnerInitial = reducedFit.Parameters;
        winnerTrainData = reducedTrainData;
        winnerTestData = reducedTestData;
        decision = "Remove dispersion BMI";
    else
        winnerRecord = baseRecord;
        winnerInitial = baseFit.Parameters;
        winnerTrainData = baseTrainData;
        winnerTestData = baseTestData;
        decision = "Retain dispersion BMI";
    end

    comparison = refinement_model_comparison(baseFit, reducedFit, baseRecord, reducedRecord, ...
                                             baseHoldout, reducedHoldout, removeBMI);
    nestedTest = table(lrStatistic, lrDF, lrPValue, waldStatistic, waldDF, waldPValue, ...
                       waldReliable, removeBMI, 'VariableNames', {'LRStatistic', 'LRDF', 'LRPValue', ...
                                                                'WaldStatistic', 'WaldDF', 'WaldPValue', 'WaldReliable', 'RemoveDispersionBMI'});

    fprintf('Decision: %s. Running full inference for the training winner.\n', decision);
    if ~removeBMI && cfg.Mode == "full"
        finalTraining = baseTraining;
        finalTrainingAttempts = baseAttempts;
    else
        [finalTraining, finalTrainingAttempts] = refinement_fit_with_inference(winnerRecord, ...
                                                                               winnerTrainData, winnerTestData, winnerInitial, cfg, "final training");
    end
    assert(finalTraining.Fit.Diagnostics.InferenceReliable, ...
           'The selected training model did not pass the inference audit.');

    fprintf('Refitting the frozen final specification to the complete sample.\n');
    fullData = shared_make_design(fullTable, winnerRecord.State, D);
    [finalFullSample, fullSampleAttempts] = refinement_fit_with_inference(winnerRecord, ...
                                                                          fullData, [], finalTraining.Fit.Parameters, cfg, "final full sample");
    assert(finalFullSample.Fit.Diagnostics.InferenceReliable, ...
           'The final full-sample model did not pass the inference audit.');

    fprintf('Profiling tau under the final specification.\n');
    tauProfile = refinement_profile_tau(fullData, winnerRecord, finalFullSample.Fit, cfg);

    trainingPrediction = BOMR.evaluate(winnerTrainData, finalTraining.Fit.Parameters);
    holdoutPrediction = BOMR.evaluate(winnerTestData, finalTraining.Fit.Parameters);
    fullPrediction = BOMR.evaluate(fullData, finalFullSample.Fit.Parameters);

    finalCoefficients = refinement_label_coefficients(finalFullSample.Fit.Coefficients, ...
                                                      winnerRecord.State, D, winnerRecord.K);
    blockTests = refinement_wald_block_tests(finalFullSample.Fit, winnerRecord.State, D);
    finalState = refinement_state_table(winnerRecord.State, D);
    trainingDiagnostics = refinement_diagnostics_table(finalTraining.Fit, finalTrainingAttempts, "Training");
    fullDiagnostics = refinement_diagnostics_table(finalFullSample.Fit, fullSampleAttempts, "Full sample");
    performance = [refinement_performance_summary(winnerTrainData.Y, trainingPrediction, "Training"); ...
                   refinement_performance_summary(winnerTestData.Y, holdoutPrediction, "Holdout"); ...
                   refinement_performance_summary(fullData.Y, fullPrediction, "Full sample")];
    association = refinement_association_outputs(finalFullSample.Fit, fullData, winnerRecord.State, D);
    conditional = refinement_conditional_outputs(finalFullSample.Fit, fullData, cfg.ConditionalLevels);
    jointEvents = refinement_joint_event_effects(finalFullSample.Fit, fullData);
    fullCovariance = refinement_covariance_table(finalFullSample.Fit);
    parameterCorrelation = refinement_correlation_table(finalFullSample.Fit);
    fitAttempts = refinement_attempts_table(baseAttempts, reducedLikelihoodAttempts, ...
                                            finalTrainingAttempts, fullSampleAttempts);
    tauSummary = refinement_tau_summary_table(tauProfile, finalFullSample.Fit);
    summary = refinement_summary_table(cfg, decision, winnerRecord, comparison, nestedTest, ...
                                       finalTraining, finalFullSample, tauProfile, height(trainingTable), ...
                                       height(testTable), height(fullTable));
    protocol = refinement_protocol_table(cfg, selection, winnerRecord, tauProfile, scriptFile, ...
                                         height(trainingTable), height(testTable));
    holdoutPredictions = refinement_prediction_table(winnerTestData.Y, holdoutPrediction, "Holdout");
    fullPredictions = refinement_prediction_table(fullData.Y, fullPrediction, "Full sample");

    FinalTauResults = struct;
    FinalTauResults.Status = "Complete";
    FinalTauResults.Started = cfg.Started;
    FinalTauResults.Completed = datetime('now', 'TimeZone', 'local');
    FinalTauResults.Protocol = cfg;
    FinalTauResults.Protocol.ScriptFile = scriptFile;
    FinalTauResults.Protocol.ScriptSHA256 = refinement_sha256_file(scriptFile);
    FinalTauResults.Source = struct('InputFile', cfg.InputFile, ...
                                    'InputStatus', selection.Status, 'InputProtocol', selection.Protocol, ...
                                    'CandidateComparison', selection.CandidateComparison, ...
                                    'SelectedCandidateID', selection.SelectedCandidateID);
    FinalTauResults.Decision = decision;
    FinalTauResults.BaseRecord = baseRecord;
    FinalTauResults.ReducedRecord = reducedRecord;
    FinalTauResults.WinnerRecord = winnerRecord;
    FinalTauResults.BaseTraining = baseTraining;
    FinalTauResults.BaseAttempts = baseAttempts;
    FinalTauResults.ReducedTrainingLikelihood = reducedLikelihood;
    FinalTauResults.ReducedLikelihoodAttempts = reducedLikelihoodAttempts;
    FinalTauResults.FinalTraining = finalTraining;
    FinalTauResults.FinalTrainingAttempts = finalTrainingAttempts;
    FinalTauResults.FinalFullSample = finalFullSample;
    FinalTauResults.FullSampleAttempts = fullSampleAttempts;
    FinalTauResults.NestedTest = nestedTest;
    FinalTauResults.TauProfile = tauProfile;
    FinalTauResults.Association = association;
    FinalTauResults.Conditional = conditional;
    FinalTauResults.JointEvents = jointEvents;
    FinalTauResults.Predictions = struct('Training', trainingPrediction, ...
                                         'Holdout', holdoutPrediction, 'FullSample', fullPrediction);
    FinalTauResults.Data = struct('TrainingTable', trainingTable, 'TestTable', testTable, ...
                                  'FullTable', fullTable, 'CovariateDictionary', D, ...
                                  'SourceSummary', selection.Data.SourceSummary, 'Split', selection.Data.Split, ...
                                  'Scaling', selection.Data.Scaling);
    FinalTauResults.Tables = struct('Summary', summary, 'ModelComparison', comparison, ...
                                    'NestedTest', nestedTest, ...
                                    'TauSummary', tauSummary, 'TauProfile', tauProfile.Table, ...
                                    'FinalState', finalState, 'FinalCoefficients', finalCoefficients, ...
                                    'BlockTests', blockTests, 'Performance', performance, ...
                                    'TrainingDiagnostics', trainingDiagnostics, 'FullDiagnostics', fullDiagnostics, ...
                                    'FitAttempts', fitAttempts, 'Gamma', association.GammaCoefficients, ...
                                    'ThetaSummary', association.ThetaSummary, ...
                                    'FeatureCorrelation', association.FeatureCorrelationSummary, ...
                                    'CountCorrelation', association.CountCorrelation, ...
                                    'AssociationTest', association.JointTest, ...
                                    'Conditional', conditional, 'JointEvents', jointEvents, ...
                                    'FullCovariance', fullCovariance, 'ParameterCorrelation', parameterCorrelation, ...
                                    'HoldoutPredictions', holdoutPredictions, 'FullPredictions', fullPredictions, ...
                                    'Protocol', protocol);

    save(cfg.OutputMat, 'FinalTauResults', '-v7.3');
    refinement_write_workbook(cfg.OutputExcel, FinalTauResults.Tables);
    refinement_validate_outputs(cfg);

    fprintf('\nFinal estimated-tau analysis completed.\n');
    fprintf('  Model: BOMR-%d | parameters: %d\n', winnerRecord.K, finalTraining.Fit.NumParameters);
    fprintf('  Training AIC: %.3f | BIC: %.3f | holdout log score: %.6f\n', ...
            finalTraining.Fit.AIC, finalTraining.Fit.BIC, finalTraining.HoldoutMeanLogScore);
    fprintf('  Full-sample tau: %.6f | profile CI: [%.6f, %.6f]\n', ...
            finalFullSample.Fit.Parameters.Tau, tauProfile.Interval.Lower, tauProfile.Interval.Upper);
    fprintf('  MAT: %s\n', cfg.OutputMat);
    fprintf('  Excel: %s\n', cfg.OutputExcel);

    %% Local functions
end

function cfg = refinement_configuration(scriptDirectory)
    mode = lower(strtrim(string(getenv('BNRN_TAU_FINAL_MODE'))));
    if strlength(mode) == 0
        mode = "full";
    end
    assert(any(mode == ["full", "smoke"]), 'BNRN_TAU_FINAL_MODE must be full or smoke.');

    projectRoot = fileparts(fileparts(scriptDirectory));
    classesDirectory = fullfile(projectRoot, 'Classes');
    assert(isfile(fullfile(classesDirectory, 'BOMR.m')), 'Missing BOMR class directory.');

    override = strtrim(string(getenv('BNRN_TAU_FINAL_INPUT')));
    if strlength(override) > 0
        inputFile = char(override);
    else
        inputFile = fullfile(scriptDirectory, 'BNRN_TauSelection_AllResults.mat');
    end
    assert(isfile(inputFile), 'Missing estimated-tau selection input: %s', inputFile);

    parallelText = lower(strtrim(string(getenv('BNRN_TAU_FINAL_PARALLEL'))));
    if strlength(parallelText) == 0
        useParallel = true;
    else
        assert(any(parallelText == ["true", "false", "1", "0"]), ...
               'BNRN_TAU_FINAL_PARALLEL must be true or false.');
        useParallel = any(parallelText == ["true", "1"]);
    end
    workersText = strtrim(string(getenv('BNRN_TAU_FINAL_WORKERS')));
    if strlength(workersText) == 0
        numWorkers = 8;
    else
        numWorkers = str2double(workersText);
        assert(isfinite(numWorkers) && numWorkers >= 1 && fix(numWorkers) == numWorkers, ...
               'BNRN_TAU_FINAL_WORKERS must be a positive integer.');
    end

    cfg = struct;
    cfg.Started = datetime('now', 'TimeZone', 'local');
    cfg.ProtocolVersion = "BNRN-estimated-tau-final-v1";
    cfg.Mode = mode;
    cfg.InputFile = inputFile;
    cfg.ClassesDirectory = classesDirectory;
    cfg.Alpha = .05;
    cfg.SelectionCriterion = "Training-sample BIC with joint LR and Wald confirmation";
    cfg.UseParallel = useParallel;
    cfg.NumWorkers = numWorkers;
    cfg.NumStarts = 1;
    cfg.RescueNumStarts = 3;
    cfg.MaxIterations = 1000;
    cfg.MaxFunctionEvaluations = 100000;
    cfg.LikelihoodTolerance = 1e-5;
    cfg.Seed = 20261011;
    cfg.ConditionalLevels = [0; 1; 2; 3; 5];
    cfg.TauGrid = logspace(log10(.05), log10(5), 31)';
    cfg.SmokeTrainingRows = 600;
    cfg.SmokeTestRows = 250;
    suffix = '';
    if mode == "smoke"
        cfg.UseParallel = false;
        cfg.RescueNumStarts = 1;
        cfg.MaxIterations = 350;
        cfg.MaxFunctionEvaluations = 35000;
        cfg.ConditionalLevels = [0; 1];
        cfg.TauGrid = [.12; .2; .35; 1];
        suffix = '_SMOKE';
    end
    cfg.OutputMat = fullfile(scriptDirectory, ['BNRN_TauFinal_AllResults' suffix '.mat']);
    cfg.OutputExcel = fullfile(scriptDirectory, ['BNRN_TauFinal_Tables' suffix '.xlsx']);
end

function refinement_validate_input(R)
    assert(isstruct(R) && startsWith(string(R.Status), "Complete"), ...
           'The estimated-tau selection input is incomplete.');
    required = {'SelectedRecord', 'SelectedTraining', 'SelectedFullSample', 'Data', 'CandidateComparison'};
    for j = 1:numel(required)
        assert(isfield(R, required{j}), 'Input lacks %s.', required{j});
    end
    assert(R.SelectedTraining.Fit.Converged && R.SelectedFullSample.Fit.Converged, ...
           'The saved selected fits did not converge.');
    assert(isfield(R.Data, 'TrainingTable') && isfield(R.Data, 'TestTable') && ...
           isfield(R.Data, 'CovariateDictionary'), 'Input data protocol is incomplete.');
end

function T = refinement_sample_table(T, n, seed)
    if height(T) <= n
        return
    end
    previous = rng;
    guard = onCleanup(@()rng(previous));
    rng(seed, 'twister');
    ix = sort(randperm(height(T), n));
    T = T(ix, :);
end

function a = refinement_attempt_from_saved_fit(fit, label)
    a = struct('Stage', string(label), 'Attempt', 0, 'ComputeInference', true, ...
               'NumStarts', 0, 'Fit', fit, 'HoldoutMeanLogScore', NaN, 'Seconds', 0, ...
               'ErrorIdentifier', "", 'ErrorMessage', "");
end

function [out, attempts] = refinement_fit_without_inference(record, trainData, testData, initial, cfg, label)
    attempts = {refinement_run_fit(record, trainData, testData, initial, false, cfg.NumStarts, cfg, label, 1)};
    if isempty(attempts{1}.Fit) || ~attempts{1}.Fit.Converged
        rescueInitial = initial;
        if ~isempty(attempts{1}.Fit)
            rescueInitial = attempts{1}.Fit.Parameters;
        end
        attempts{end + 1} = refinement_run_fit(record, trainData, testData, rescueInitial, false, ...
                                               cfg.RescueNumStarts, cfg, label, 2);
    end
    best = refinement_choose_attempt(attempts, false);
    out = refinement_attempt_output(attempts{best}, best, label);
end

function [out, attempts] = refinement_fit_with_inference(record, trainData, testData, initial, cfg, label)
    attempts = {refinement_run_fit(record, trainData, testData, initial, true, cfg.NumStarts, cfg, label, 1)};
    if isempty(attempts{1}.Fit) || ~attempts{1}.Fit.Diagnostics.InferenceReliable
        rescueInitial = initial;
        if ~isempty(attempts{1}.Fit)
            rescueInitial = attempts{1}.Fit.Parameters;
        end
        attempts{end + 1} = refinement_run_fit(record, trainData, testData, rescueInitial, true, ...
                                               cfg.RescueNumStarts, cfg, label, 2);
    end
    best = refinement_choose_attempt(attempts, true);
    out = refinement_attempt_output(attempts{best}, best, label);
end

function attempt = refinement_run_fit(record, trainData, testData, initial, inference, numStarts, cfg, label, number)
    attempt = struct('Stage', string(label), 'Attempt', number, 'ComputeInference', inference, ...
                     'NumStarts', numStarts, 'Fit', [], 'HoldoutMeanLogScore', NaN, 'Seconds', NaN, ...
                     'ErrorIdentifier', "", 'ErrorMessage', "");
    timer = tic;
    try
        tau = initial.Tau;
        model = BOMR(trainData, 'K', record.K, 'Thresholds', refinement_thresholds_for(record), ...
                      'MarginFamily', cellstr(record.Families), 'VariancePower', shared_variance_power(record), ...
                      'Tau', tau, 'EstimateTau', true, 'Model', 'BOMR', 'FitRestrictions', false, ...
                      'ComputeInference', inference, 'InitialParameters', initial, ...
                      'NumStarts', numStarts, 'MaxIterations', cfg.MaxIterations, ...
                      'MaxFunctionEvaluations', cfg.MaxFunctionEvaluations, 'Display', 'off');
        attempt.Fit = model.Fit.BOMR;
        if ~isempty(testData)
            q = BOMR.evaluate(testData, attempt.Fit.Parameters);
            attempt.HoldoutMeanLogScore = mean(q.LogPMF);
        end
    catch ex
        attempt.ErrorIdentifier = string(ex.identifier);
        attempt.ErrorMessage = string(ex.message);
    end
    attempt.Seconds = toc(timer);
end

function ix = refinement_choose_attempt(attempts, requireInference)
    score = -inf(numel(attempts), 3);
    for j = 1:numel(attempts)
        f = attempts{j}.Fit;
        if isempty(f)
            continue
        end
        reliable = isfield(f, 'Diagnostics') && f.Diagnostics.InferenceReliable;
        score(j, :) = [requireInference && reliable, f.Converged, f.LogLikelihood];
    end
    if requireInference && ~any(score(:, 1) > 0)
        score(:, 1) = 0;
    end
    [~, order] = sortrows(score, [-1 -2 -3]);
    ix = order(1);
    assert(~isempty(attempts{ix}.Fit), 'Every fit attempt failed.');
end

function out = refinement_attempt_output(a, index, label)
    out = struct('Label', string(label), 'Fit', a.Fit, ...
                 'HoldoutMeanLogScore', a.HoldoutMeanLogScore, ...
                 'BestAttemptIndex', index, 'ErrorMessage', a.ErrorMessage);
end

function p = refinement_project_parameters(old, oldState, newState, D, K)
    p = struct('Beta', refinement_project_component(old.Beta, shared_selected_columns(oldState.Mean, D), ...
                                                    shared_selected_columns(newState.Mean, D)), ...
               'Delta', refinement_project_component(old.Delta, shared_selected_columns(oldState.Dispersion, D), ...
                                                   shared_selected_columns(newState.Dispersion, D)), ...
               'Gamma', refinement_project_gamma(old.Gamma, shared_selected_columns(oldState.Association, D), ...
                                               shared_selected_columns(newState.Association, D), K), 'Tau', old.Tau);
end

function out = refinement_project_component(old, oldColumns, newColumns)
    [found, locations] = ismember(newColumns, oldColumns);
    assert(all(found), 'Cannot project an added covariate from the old parameters.');
    out = old(locations, :);
end

function out = refinement_project_gamma(old, oldColumns, newColumns, K)
    [found, locations] = ismember(newColumns, oldColumns);
    assert(all(found) && size(old, 1) == (K + 1)^2, 'Cannot project association parameters.');
    out = old(:, locations);
end

function T = refinement_model_comparison(base, reduced, baseRecord, reducedRecord, baseHoldout, reducedHoldout, removeBMI)
    Model = ["With dispersion BMI"; "Without dispersion BMI"];
    CandidateID = [string(baseRecord.CandidateID); string(reducedRecord.CandidateID)];
    Parameters = [base.NumParameters; reduced.NumParameters];
    LogLikelihood = [base.LogLikelihood; reduced.LogLikelihood];
    AIC = [base.AIC; reduced.AIC];
    BIC = [base.BIC; reduced.BIC];
    HoldoutMeanLogScore = [baseHoldout; reducedHoldout];
    Converged = [base.Converged; reduced.Converged];
    Selected = [~removeBMI; removeBMI];
    DeltaAIC = AIC - min(AIC(Converged));
    DeltaBIC = BIC - min(BIC(Converged));
    T = table(Model, CandidateID, Parameters, LogLikelihood, AIC, BIC, DeltaAIC, DeltaBIC, ...
              HoldoutMeanLogScore, Converged, Selected);
end

function [stat, df, p, reliable] = refinement_block_wald(fit, state, D, component, block)
    L = refinement_label_coefficients(fit.Coefficients, state, D, fit.K);
    ix = find(L.BaseComponent == component & L.Block == block);
    df = numel(ix);
    stat = NaN;
    p = NaN;
    reliable = fit.Diagnostics.InferenceReliable && df > 0;
    if reliable
        C = fit.Covariance(ix, ix);
        b = fit.ParameterVector(ix);
        reliable = all(isfinite(C), 'all') && all(isfinite(b)) && rcond(C) > 1e-12;
        if reliable
            stat = b' * (C \ b);
            p = gammainc(stat / 2, df / 2, 'upper');
        end
    end
end

function out = refinement_profile_tau(data, record, adaptiveFit, cfg)
    tauHat = adaptiveFit.Parameters.Tau;
    grid = unique([cfg.TauGrid(:); tauHat; 1]);
    n = numel(grid);
    fits = cell(n, 1);
    ll = nan(n, 1);
    converged = false(n, 1);
    errors = strings(n, 1);
    elapsed = nan(n, 1);
    hatIndex = find(abs(grid - tauHat) <= eps(max(1, tauHat)) * 8, 1);
    fits{hatIndex} = adaptiveFit;
    ll(hatIndex) = adaptiveFit.LogLikelihood;
    converged(hatIndex) = adaptiveFit.Converged;
    elapsed(hatIndex) = 0;
    fitIndices = setdiff((1:n)', hatIndex);
    [useParallel, pool, parallelNote] = refinement_prepare_parallel_pool(cfg);
    if useParallel
        baseParameters = adaptiveFit.Parameters;
        profileTau = grid(fitIndices);
        temporaryFits = cell(numel(fitIndices), 1);
        temporaryLL = nan(numel(fitIndices), 1);
        temporaryConverged = false(numel(fitIndices), 1);
        temporaryErrors = strings(numel(fitIndices), 1);
        temporaryElapsed = nan(numel(fitIndices), 1);
        parfor q = 1:numel(fitIndices)
            [temporaryFits{q}, temporaryLL(q), temporaryConverged(q), ...
                temporaryErrors(q), temporaryElapsed(q)] = refinement_fixed_tau_fit( ...
                                                                                    data, record, baseParameters, profileTau(q), cfg);
        end
        fits(fitIndices) = temporaryFits;
        ll(fitIndices) = temporaryLL;
        converged(fitIndices) = temporaryConverged;
        errors(fitIndices) = temporaryErrors;
        elapsed(fitIndices) = temporaryElapsed;
    else
        for q = 1:numel(fitIndices)
            j = fitIndices(q);
            [fits{j}, ll(j), converged(j), errors(j), elapsed(j)] = ...
                refinement_fixed_tau_fit(data, record, adaptiveFit.Parameters, grid(j), cfg);
        end
    end

    failed = find(~converged);
    for q = 1:numel(failed)
        j = failed(q);
        good = find(converged);
        if isempty(good)
            continue
        end
        [~, nearest] = min(abs(log(grid(good)) - log(grid(j))));
        initial = fits{good(nearest)}.Parameters;
        [retryFit, retryLL, retryOK, retryError, retrySeconds] = ...
            refinement_fixed_tau_fit(data, record, initial, grid(j), cfg);
        if retryOK || (~isfinite(ll(j)) && isfinite(retryLL))
            fits{j} = retryFit;
            ll(j) = retryLL;
            converged(j) = retryOK;
            errors(j) = retryError;
        else
            errors(j) = errors(j) + " | nearest-profile retry: " + retryError;
        end
        elapsed(j) = elapsed(j) + retrySeconds;
    end

    assert(nnz(converged) >= 3, 'Fewer than three fixed-tau profile fits converged.');
    lr = max(0, 2 * (adaptiveFit.LogLikelihood - ll));
    cutoff = 2 * gammaincinv(1 - cfg.Alpha, .5);
    support = converged & lr <= cutoff;
    profileTable = table(grid, ll, converged, lr, ll - adaptiveFit.LogLikelihood, support, ...
                         errors, elapsed, 'VariableNames', {'Tau', 'LogLikelihood', 'Converged', 'LRDrop', ...
                                                          'RelativeLogLikelihood', 'In95PercentSupport', 'Error', 'Seconds'});
    interval = refinement_profile_interval(profileTable, cutoff, tauHat, cfg.Alpha);
    reference = find(abs(grid - 1) <= eps(1) * 8, 1);
    referenceRegular = ~isempty(reference) && converged(reference) && interval.Enclosed && ...
        adaptiveFit.Diagnostics.InferenceReliable;
    referenceP = NaN;
    if referenceRegular
        referenceP = gammainc(lr(reference) / 2, .5, 'upper');
    end
    summary = struct('TauHat', tauHat, 'LogLikelihoodHat', adaptiveFit.LogLikelihood, ...
                     'ReferenceTau', 1, 'ReferenceLogLikelihood', ll(reference), ...
                     'ReferenceLR', lr(reference), 'ReferencePValue', referenceP, ...
                     'ReferenceRegular', referenceRegular, 'Cutoff', cutoff, ...
                     'FixedParameters', adaptiveFit.NumParameters - 1, ...
                     'EstimatedParameters', adaptiveFit.NumParameters, ...
                     'FixedAIC', -2 * ll(reference) + 2 * (adaptiveFit.NumParameters - 1), ...
                     'EstimatedAIC', adaptiveFit.AIC, ...
                     'FixedBIC', -2 * ll(reference) + log(size(data.Y, 1)) * (adaptiveFit.NumParameters - 1), ...
                     'EstimatedBIC', adaptiveFit.BIC);
    out = struct('Table', sortrows(profileTable, 'Tau'), 'Fits', {fits}, ...
                 'Summary', summary, 'Interval', interval, ...
                 'Parallel', struct('Requested', cfg.UseParallel, 'Used', useParallel, ...
                                  'Workers', shared_worker_count(pool, useParallel), 'Note', parallelNote));
end

function [fit, ll, ok, message, seconds] = refinement_fixed_tau_fit(data, record, initial, tau, cfg)
    timer = tic;
    fit = [];
    ll = NaN;
    ok = false;
    message = "";
    try
        initial.Tau = tau;
        model = BOMR(data, 'K', record.K, 'Thresholds', refinement_thresholds_for(record), ...
                      'MarginFamily', cellstr(record.Families), 'VariancePower', shared_variance_power(record), ...
                      'Tau', tau, 'EstimateTau', false, 'Model', 'BOMR', 'FitRestrictions', false, ...
                      'ComputeInference', false, 'InitialParameters', initial, 'NumStarts', 1, ...
                      'MaxIterations', cfg.MaxIterations, 'MaxFunctionEvaluations', ...
                      cfg.MaxFunctionEvaluations, 'Display', 'off');
        fit = model.Fit.BOMR;
        ll = fit.LogLikelihood;
        ok = fit.Converged && isfinite(ll);
        if ~ok
            message = "Fit failed the optimizer/score audit.";
        end
    catch ex
        message = string(ex.identifier) + ": " + string(ex.message);
    end
    seconds = toc(timer);
end

function I = refinement_profile_interval(T, cutoff, tauHat, alpha)
    valid = T.Converged & isfinite(T.LRDrop);
    tau = T.Tau(valid);
    lr = T.LRDrop(valid);
    [tau, order] = sort(tau);
    lr = lr(order);
    [~, center] = min(abs(log(tau) - log(tauHat)));
    inside = lr <= cutoff;
    left = center;
    while left > 1 && inside(left - 1)
        left = left - 1;
    end
    right = center;
    while right < numel(tau) && inside(right + 1)
        right = right + 1;
    end
    lower = NaN;
    upper = NaN;
    if inside(center) && left > 1
        lower = exp(interp1([lr(left - 1), lr(left)], [log(tau(left - 1)), log(tau(left))], ...
                            cutoff, 'linear'));
    end
    if inside(center) && right < numel(tau)
        upper = exp(interp1([lr(right), lr(right + 1)], [log(tau(right)), log(tau(right + 1))], ...
                            cutoff, 'linear'));
    end
    I = struct('Level', 1 - alpha, 'Cutoff', cutoff, 'Lower', lower, 'Upper', upper, ...
               'Enclosed', isfinite(lower) && isfinite(upper), ...
               'InterpolationScale', "log(tau)");
end

function r = refinement_thresholds_for(record)
    r = [];
    if record.K > 1
        if isfield(record.Parameters, 'Specification') && ...
                isfield(record.Parameters.Specification, 'Thresholds')
            t = record.Parameters.Specification.Thresholds;
            if iscell(t)
                r = t{1};
            else
                r = t;
            end
        else
            r = [2 4];
            r = r(1:record.K - 1);
        end
    end
end

function [names, blocks] = refinement_component_names(mask, D)
    cols = shared_selected_columns(mask, D);
    names = string(D.ColumnNames(cols));
    blocks = strings(size(cols));
    blocks(1) = "Intercept";
    position = 1;
    for g = find(mask)
        count = numel(D.GroupColumns{g});
        blocks(position + (1:count)) = string(D.GroupNames(g));
        position = position + count;
    end
end

function T = refinement_label_coefficients(T, state, D, K)
    [xn, xb] = refinement_component_names(state.Mean, D);
    [wn, wb] = refinement_component_names(state.Dispersion, D);
    [zn, zb] = refinement_component_names(state.Association, D);
    n = height(T);
    BaseComponent = strings(n, 1);
    Equation = BaseComponent;
    Covariate = BaseComponent;
    Block = BaseComponent;
    for i = 1:n
        name = string(T.Parameter(i));
        token = regexp(name, '^(beta|delta)([12])_(\d+)$', 'tokens', 'once');
        if ~isempty(token)
            column = str2double(token{3});
            Equation(i) = "Margin " + string(token{2});
            if string(token{1}) == "beta"
                BaseComponent(i) = "Mean";
                Covariate(i) = xn(column);
                Block(i) = xb(column);
            else
                BaseComponent(i) = "Dispersion";
                Covariate(i) = wn(column);
                Block(i) = wb(column);
            end
            continue
        end
        token = regexp(name, '^gamma_(.+)_z(\d+)$', 'tokens', 'once');
        if ~isempty(token)
            BaseComponent(i) = "Association";
            Equation(i) = string(token{1});
            column = str2double(token{2});
            Covariate(i) = zn(column);
            Block(i) = zb(column);
        elseif name == "log_tau"
            BaseComponent(i) = "Tau";
            Equation(i) = "Joint";
            Covariate(i) = "tau";
            Block(i) = "Tau";
        end
    end
    T = addvars(T, BaseComponent, Equation, Covariate, Block, 'After', 'Parameter');
    T.Properties.UserData = struct('K', K);
end

function T = refinement_wald_block_tests(f, state, D)
    L = refinement_label_coefficients(f.Coefficients, state, D, f.K);
    components = ["Mean", "Dispersion", "Association"];
    Component = strings(0, 1);
    CovariateBlock = Component;
    Statistic = [];
    DF = [];
    PValue = [];
    Reliable = false(0, 1);
    for component = components
        blocks = unique(L.Block(L.BaseComponent == component), 'stable');
        for block = blocks'
            ix = find(L.BaseComponent == component & L.Block == block);
            if isempty(ix)
                continue
            end
            stat = NaN;
            p = NaN;
            reliable = f.Diagnostics.InferenceReliable;
            if reliable
                C = f.Covariance(ix, ix);
                b = f.ParameterVector(ix);
                reliable = all(isfinite(C), 'all') && all(isfinite(b)) && rcond(C) > 1e-12;
                if reliable
                    stat = b' * (C \ b);
                    p = gammainc(stat / 2, numel(ix) / 2, 'upper');
                end
            end
            Component(end + 1, 1) = component;
            CovariateBlock(end + 1, 1) = block; %#ok<AGROW>
            Statistic(end + 1, 1) = stat;
            DF(end + 1, 1) = numel(ix); %#ok<AGROW>
            PValue(end + 1, 1) = p;
            Reliable(end + 1, 1) = reliable; %#ok<AGROW>
        end
    end
    T = table(Component, CovariateBlock, Statistic, DF, PValue, Reliable);
end

function T = refinement_state_table(state, D)
    CovariateBlock = string(D.GroupNames(:));
    Mean = logical(state.Mean(:));
    Dispersion = logical(state.Dispersion(:));
    Association = logical(state.Association(:));
    T = table(CovariateBlock, Mean, Dispersion, Association);
end

function T = refinement_diagnostics_table(f, attempts, sample)
    d = f.Diagnostics;
    names = string(fieldnames(d));
    values = strings(numel(names), 1);
    for j = 1:numel(names)
        value = d.(names(j));
        if isscalar(value)
            values(j) = string(value);
        else
            values(j) = string(mat2str(value));
        end
    end
    T = table(repmat(string(sample), numel(names), 1), names, values, ...
              'VariableNames', {'Sample', 'Diagnostic', 'Value'});
    extra = table(repmat(string(sample), 4, 1), ...
                  ["Fit attempts"; "Estimated tau"; "Log likelihood"; "Parameters"], ...
                  [string(numel(attempts)); string(f.Parameters.Tau); string(f.LogLikelihood); ...
                   string(f.NumParameters)], 'VariableNames', {'Sample', 'Diagnostic', 'Value'});
    T = [extra; T];
end

function T = refinement_performance_summary(Y, p, sample)
    Sample = repmat(string(sample), 7, 1);
    Metric = ["Mean joint log score"; "Minimum corner factor"; "Observed both zero"; ...
              "Predicted both zero"; "Observed both positive"; "Predicted both positive"; ...
              "Mean fitted count correlation"];
    Value = [mean(p.LogPMF); min(p.MinCornerFactor); mean(all(Y == 0, 2)); ...
             mean(p.JointZeroProbability); mean(all(Y > 0, 2)); ...
             mean(p.JointPositiveProbability); mean(p.CountCorrelation)];
    T = table(Sample, Metric, Value);
end

function out = refinement_association_outputs(f, d, state, D)
    q = BOMR.evaluate(d, f.Parameters);
    K = f.K;
    L = K + 1;
    labels = ["B", compose("H%d", 1:K)];
    Channel = strings(L^2, 1);
    position = 0;
    Theta = zeros(size(d.X, 1), L^2);
    Rho = Theta;
    for column = 1:L
        for row = 1:L
            position = position + 1;
            Channel(position) = labels(row) + "-" + labels(column);
            Theta(:, position) = squeeze(q.Theta(row, column, :));
            Rho(:, position) = squeeze(q.FeatureCorrelation(row, column, :));
        end
    end
    ThetaSummary = shared_summary_columns(Channel, Theta);
    FeatureCorrelationSummary = shared_summary_columns(Channel, Rho);
    CountCorrelation = table(mean(q.CountCorrelation), std(q.CountCorrelation), ...
                             prctile(q.CountCorrelation, 2.5), median(q.CountCorrelation), ...
                             prctile(q.CountCorrelation, 97.5), min(q.CountCorrelation), max(q.CountCorrelation), ...
                             'VariableNames', {'Mean', 'StandardDeviation', 'P2_5', 'Median', 'P97_5', 'Minimum', 'Maximum'});
    coefficient = refinement_label_coefficients(f.Coefficients, state, D, K);
    gamma = coefficient.BaseComponent == "Association";
    GammaCoefficients = coefficient(gamma, :);
    JointWald = NaN;
    JointDF = sum(gamma);
    JointPValue = NaN;
    if f.Diagnostics.InferenceReliable && JointDF > 0
        b = f.ParameterVector(gamma);
        C = f.Covariance(gamma, gamma);
        if all(isfinite(C), 'all') && rcond(C) > 1e-12
            JointWald = b' * (C \ b);
            JointPValue = gammainc(JointWald / 2, JointDF / 2, 'upper');
        end
    end
    JointTest = table(JointWald, JointDF, JointPValue, f.Diagnostics.InferenceReliable, ...
                      'VariableNames', {'Statistic', 'DF', 'PValue', 'InferenceReliable'});
    out = struct('GammaCoefficients', GammaCoefficients, 'ThetaSummary', ThetaSummary, ...
                 'FeatureCorrelationSummary', FeatureCorrelationSummary, ...
                 'CountCorrelation', CountCorrelation, 'JointTest', JointTest, ...
                 'ThetaByObservation', Theta, 'FeatureCorrelationByObservation', Rho);
end

function T = refinement_conditional_outputs(f, d, levels)
    q = BOMR.evaluate(d, f.Parameters);
    n = numel(levels);
    Direction = [repmat("Doctor | non-doctor", n, 1); repmat("Non-doctor | doctor", n, 1)];
    ConditioningCount = [levels; levels];
    ConditionalMean = zeros(2 * n, 1);
    ProbabilityPositive = ConditionalMean;
    ProbabilityAtLeast3 = ConditionalMean;
    for j = 1:n
        given = repmat([levels(j), levels(j)], size(d.X, 1), 1);
        positive = BOMR.conditional(d, f.Parameters, given, 'EventLower', [1, 1], ...
                                     'EventUpper', [Inf, Inf]);
        high = BOMR.conditional(d, f.Parameters, given, 'EventLower', [3, 3], ...
                                 'EventUpper', [Inf, Inf]);
        weight1 = refinement_margin_pmf(levels(j), q, 1);
        weight2 = refinement_margin_pmf(levels(j), q, 2);
        weight1 = weight1 / sum(weight1);
        weight2 = weight2 / sum(weight2);
        ConditionalMean(j) = sum(weight2 .* positive.Mean(:, 1));
        ProbabilityPositive(j) = sum(weight2 .* positive.EventProbability(:, 1));
        ProbabilityAtLeast3(j) = sum(weight2 .* high.EventProbability(:, 1));
        row = n + j;
        ConditionalMean(row) = sum(weight1 .* positive.Mean(:, 2));
        ProbabilityPositive(row) = sum(weight1 .* positive.EventProbability(:, 2));
        ProbabilityAtLeast3(row) = sum(weight1 .* high.EventProbability(:, 2));
    end
    T = table(Direction, ConditioningCount, ConditionalMean, ProbabilityPositive, ProbabilityAtLeast3);
end

function T = refinement_joint_event_effects(f, d)
    full = f.Parameters;
    independent = full;
    independent.Gamma(:) = 0;
    Event = ["Both zero"; "Both positive"; "Both at least 2"; "Both at least 3"; ...
             "Doctor at least 3, non-doctor zero"; "Doctor zero, non-doctor at least 3"];
    lower = [0 0; 1 1; 2 2; 3 3; 3 0; 0 3];
    upper = [0 0; Inf Inf; Inf Inf; Inf Inf; Inf 0; 0 Inf];
    FullProbability = zeros(6, 1);
    IndependentProbability = FullProbability;
    for j = 1:6
        FullProbability(j) = mean(BOMR.event(d, full, lower(j, :), upper(j, :)));
        IndependentProbability(j) = mean(BOMR.event(d, independent, lower(j, :), upper(j, :)));
    end
    Difference = FullProbability - IndependentProbability;
    RelativeChangePercent = 100 * Difference ./ IndependentProbability;
    T = table(Event, FullProbability, IndependentProbability, Difference, RelativeChangePercent);
end

function p = refinement_margin_pmf(y, q, j)
    mu = q.Mu(:, j);
    family = string(q.Specification.MarginFamily(j));
    if family == "Poisson"
        p = exp(-mu + y .* log(mu) - gammaln(y + 1));
        return
    end
    a = q.Dispersion(:, j);
    power = q.VariancePower(j);
    term = a .* mu.^(power - 1);
    r = mu ./ term;
    p = exp(gammaln(y + r) - gammaln(r) - gammaln(y + 1) - r .* log1p(term) + ...
            y .* (log(term) - log1p(term)));
end

function T = refinement_covariance_table(fit)
    names = string(fit.Coefficients.Parameter);
    valid = matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(cellstr(names)));
    T = array2table(fit.Covariance, 'VariableNames', valid);
    T = addvars(T, names, 'Before', 1, 'NewVariableNames', 'Parameter');
end

function T = refinement_correlation_table(fit)
    names = string(fit.Coefficients.Parameter);
    scale = sqrt(diag(fit.Covariance));
    correlation = fit.Covariance ./ (scale * scale');
    valid = matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(cellstr(names)));
    T = array2table(correlation, 'VariableNames', valid);
    T = addvars(T, names, 'Before', 1, 'NewVariableNames', 'Parameter');
end

function T = refinement_attempts_table(varargin)
    Stage = strings(0, 1);
    Attempt = [];
    ComputeInference = false(0, 1);
    NumStarts = [];
    Tau = [];
    LogLikelihood = [];
    AIC = [];
    BIC = [];
    Converged = false(0, 1);
    InferenceReliable = false(0, 1);
    HoldoutMeanLogScore = [];
    Seconds = [];
    ErrorIdentifier = strings(0, 1);
    ErrorMessage = strings(0, 1);
    for group = 1:nargin
        attempts = varargin{group};
        for j = 1:numel(attempts)
            a = attempts{j};
            f = a.Fit;
            Stage(end + 1, 1) = a.Stage;
            Attempt(end + 1, 1) = a.Attempt; %#ok<AGROW>
            ComputeInference(end + 1, 1) = a.ComputeInference;
            NumStarts(end + 1, 1) = a.NumStarts; %#ok<AGROW>
            HoldoutMeanLogScore(end + 1, 1) = a.HoldoutMeanLogScore;
            Seconds(end + 1, 1) = a.Seconds; %#ok<AGROW>
            ErrorIdentifier(end + 1, 1) = a.ErrorIdentifier;
            ErrorMessage(end + 1, 1) = a.ErrorMessage; %#ok<AGROW>
            if isempty(f)
                Tau(end + 1, 1) = NaN;
                LogLikelihood(end + 1, 1) = NaN;
                AIC(end + 1, 1) = NaN;
                BIC(end + 1, 1) = NaN; %#ok<AGROW>
                Converged(end + 1, 1) = false;
                InferenceReliable(end + 1, 1) = false; %#ok<AGROW>
            else
                Tau(end + 1, 1) = f.Parameters.Tau;
                LogLikelihood(end + 1, 1) = f.LogLikelihood; %#ok<AGROW>
                AIC(end + 1, 1) = f.AIC;
                BIC(end + 1, 1) = f.BIC;
                Converged(end + 1, 1) = f.Converged; %#ok<AGROW>
                InferenceReliable(end + 1, 1) = f.Diagnostics.InferenceReliable; %#ok<AGROW>
            end
        end
    end
    T = table(Stage, Attempt, ComputeInference, NumStarts, Tau, LogLikelihood, AIC, BIC, ...
              HoldoutMeanLogScore, Converged, InferenceReliable, Seconds, ErrorIdentifier, ErrorMessage);
end

function T = refinement_tau_summary_table(profile, fit)
    S = profile.Summary;
    I = profile.Interval;
    row = find(fit.Coefficients.Parameter == "log_tau", 1);
    assert(~isempty(row), 'The estimated-tau coefficient is absent.');
    estimate = fit.Parameters.Tau;
    logSE = fit.Coefficients.StandardError(row);
    waldLower = exp(log(estimate) - 1.96 * logSE);
    waldUpper = exp(log(estimate) + 1.96 * logSE);
    waldStatistic = (log(estimate) / logSE)^2;
    waldPValue = gammainc(waldStatistic / 2, .5, 'upper');
    Metric = ["Estimated tau"; "Wald CI lower"; "Wald CI upper"; ...
              "Wald test statistic for tau=1"; "Wald p-value for tau=1"; ...
              "Profile CI lower"; "Profile CI upper"; "Profile LR statistic for tau=1"; ...
              "Profile LR p-value for tau=1"; "Fixed tau=1 AIC"; "Estimated tau AIC"; ...
              "AIC change (estimated-fixed)"; "Fixed tau=1 BIC"; "Estimated tau BIC"; ...
              "BIC change (estimated-fixed)"; "Profile interval enclosed"];
    Value = [estimate; waldLower; waldUpper; waldStatistic; waldPValue; I.Lower; I.Upper; ...
             S.ReferenceLR; S.ReferencePValue; S.FixedAIC; S.EstimatedAIC; ...
             S.EstimatedAIC - S.FixedAIC; S.FixedBIC; S.EstimatedBIC; ...
             S.EstimatedBIC - S.FixedBIC; double(I.Enclosed)];
    T = table(Metric, Value);
end

function T = refinement_summary_table(cfg, decision, record, comparison, nested, training, full, profile, nTrain, nTest, nFull)
    selected = find(comparison.Selected, 1);
    Metric = ["Final decision"; "Final model"; "Training observations"; ...
              "Holdout observations"; "Full-sample observations"; "Training parameters"; ...
              "Training tau"; "Training log likelihood"; "Training AIC"; "Training BIC"; ...
              "Holdout mean log score"; "Training inference reliable"; ...
              "Full-sample parameters"; "Full-sample tau"; "Full-sample log likelihood"; ...
              "Full-sample AIC"; "Full-sample BIC"; "Full-sample inference reliable"; ...
              "Dispersion BMI Wald p-value"; "Dispersion BMI LR p-value"; ...
              "Profile CI lower"; "Profile CI upper"; "Profile LR p-value for tau=1"; ...
              "Selection rule"];
    Value = [string(decision); "BOMR-" + string(record.K); string(nTrain); string(nTest); ...
             string(nFull); string(training.Fit.NumParameters); string(training.Fit.Parameters.Tau); ...
             string(training.Fit.LogLikelihood); string(training.Fit.AIC); string(training.Fit.BIC); ...
             string(training.HoldoutMeanLogScore); string(training.Fit.Diagnostics.InferenceReliable); ...
             string(full.Fit.NumParameters); string(full.Fit.Parameters.Tau); ...
             string(full.Fit.LogLikelihood); string(full.Fit.AIC); string(full.Fit.BIC); ...
             string(full.Fit.Diagnostics.InferenceReliable); string(nested.WaldPValue); ...
             string(nested.LRPValue); string(profile.Interval.Lower); string(profile.Interval.Upper); ...
             string(profile.Summary.ReferencePValue); string(cfg.SelectionCriterion)];
    T = table(Metric, Value);
    T.Properties.UserData = struct('SelectedComparisonRow', selected);
end

function T = refinement_protocol_table(cfg, selection, record, profile, scriptFile, nTrain, nTest)
    Item = ["Protocol version"; "Mode"; "Training observations"; "Holdout observations"; ...
            "Final K"; "Tau treatment"; "Selection criterion"; "Alpha"; ...
            "Profile grid minimum"; "Profile grid maximum"; "Profile grid points"; ...
            "Parallel requested"; "Parallel used"; "Parallel workers"; "Parallel note"; ...
            "Input selected candidate"; "Input file"; "Script file"; "Script SHA256"];
    Value = [cfg.ProtocolVersion; cfg.Mode; string(nTrain); string(nTest); string(record.K); ...
             "Estimated"; cfg.SelectionCriterion; string(cfg.Alpha); ...
             string(min(cfg.TauGrid)); string(max(cfg.TauGrid)); string(numel(cfg.TauGrid)); ...
             string(cfg.UseParallel); string(profile.Parallel.Used); ...
             string(profile.Parallel.Workers); string(profile.Parallel.Note); ...
             string(selection.SelectedCandidateID); string(cfg.InputFile); string(scriptFile); ...
             string(refinement_sha256_file(scriptFile))];
    T = table(Item, Value);
end

function T = refinement_prediction_table(Y, p, sample)
    n = size(Y, 1);
    Sample = repmat(string(sample), n, 1);
    Observation = (1:n)';
    DoctorVisits = Y(:, 1);
    NonDoctorVisits = Y(:, 2);
    LogPMF = p.LogPMF;
    DoctorMean = p.Mu(:, 1);
    NonDoctorMean = p.Mu(:, 2);
    DoctorDispersion = p.Dispersion(:, 1);
    NonDoctorDispersion = p.Dispersion(:, 2);
    DoctorPPositive = p.PPositive(:, 1);
    NonDoctorPPositive = p.PPositive(:, 2);
    JointZeroProbability = p.JointZeroProbability;
    JointPositiveProbability = p.JointPositiveProbability;
    CountCorrelation = p.CountCorrelation;
    T = table(Sample, Observation, DoctorVisits, NonDoctorVisits, LogPMF, DoctorMean, ...
              NonDoctorMean, DoctorDispersion, NonDoctorDispersion, DoctorPPositive, ...
              NonDoctorPPositive, JointZeroProbability, JointPositiveProbability, CountCorrelation);
end

function [useParallel, pool, note] = refinement_prepare_parallel_pool(cfg)
    useParallel = false;
    pool = [];
    note = "Parallel execution not requested.";
    if ~cfg.UseParallel
        return
    end
    if license('test', 'Distrib_Computing_Toolbox') ~= 1
        note = "Parallel Computing Toolbox unavailable; serial fallback used.";
        return
    end
    try
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool('Processes', cfg.NumWorkers);
            note = "Started a process-based pool.";
        else
            note = "Reused the existing parallel pool.";
        end
        addAttachedFiles(pool, {fullfile(cfg.ClassesDirectory, 'BOMR.m'), which('empirical_search')});
        useParallel = true;
    catch ex
        pool = [];
        note = "Parallel initialization failed; serial fallback used: " + string(ex.message);
        warning('BNRN:TauFinalParallelFallback', '%s', note);
    end
end

function refinement_write_workbook(path, tables)
    if isfile(path)
        delete(path);
    end
    names = fieldnames(tables);
    sheetMap = struct('Summary', 'Summary', 'ModelComparison', 'Model_Comparison', ...
                      'NestedTest', 'Nested_Test', ...
                      'TauSummary', 'Tau_Summary', 'TauProfile', 'Tau_Profile', ...
                      'FinalState', 'Final_State', 'FinalCoefficients', 'Final_Coefficients', ...
                      'BlockTests', 'Block_Tests', 'Performance', 'Performance', ...
                      'TrainingDiagnostics', 'Train_Diagnostics', 'FullDiagnostics', 'Full_Diagnostics', ...
                      'FitAttempts', 'Fit_Attempts', 'Gamma', 'Gamma', 'ThetaSummary', 'Theta', ...
                      'FeatureCorrelation', 'Feature_Correlation', 'CountCorrelation', 'Count_Correlation', ...
                      'AssociationTest', 'Association_Test', 'Conditional', 'Conditional', ...
                      'JointEvents', 'Joint_Events', 'FullCovariance', 'Full_Covariance', ...
                      'ParameterCorrelation', 'Parameter_Correlation', ...
                      'HoldoutPredictions', 'Holdout_Predictions', 'FullPredictions', 'Full_Predictions', ...
                      'Protocol', 'Protocol');
    for j = 1:numel(names)
        writetable(tables.(names{j}), path, 'Sheet', sheetMap.(names{j}));
    end
end

function refinement_validate_outputs(cfg)
    assert(isfile(cfg.OutputMat) && dir(cfg.OutputMat).bytes > 0, 'MAT output was not created.');
    assert(isfile(cfg.OutputExcel) && dir(cfg.OutputExcel).bytes > 0, 'Excel output was not created.');
    saved = load(cfg.OutputMat, 'FinalTauResults');
    assert(isfield(saved, 'FinalTauResults') && saved.FinalTauResults.Status == "Complete", ...
           'Saved MAT output failed validation.');
    expected = ["Summary", "Model_Comparison", "Nested_Test", ...
                "Tau_Summary", "Tau_Profile", "Final_State", "Final_Coefficients", ...
                "Block_Tests", "Performance", "Train_Diagnostics", "Full_Diagnostics", ...
                "Fit_Attempts", "Gamma", "Theta", "Feature_Correlation", "Count_Correlation", ...
                "Association_Test", "Conditional", "Joint_Events", "Full_Covariance", ...
                "Parameter_Correlation", "Holdout_Predictions", "Full_Predictions", "Protocol"];
    actual = string(sheetnames(cfg.OutputExcel));
    assert(all(ismember(expected, actual)), 'Excel workbook is missing required sheets.');
end

function h = refinement_sha256_file(path)
    fid = fopen(path, 'rb');
    assert(fid >= 0, 'Cannot open script for hashing.');
    guard = onCleanup(@()fclose(fid));
    bytes = fread(fid, Inf, '*uint8');
    digest = java.security.MessageDigest.getInstance('SHA-256');
    digest.update(bytes);
    h = upper(reshape(dec2hex(typecast(digest.digest(), 'uint8'), 2)', 1, []));
end

%% Inference
function run_inference(stageDirectory, sourceFile)
    section6Mode = lower(strtrim(string(getenv('BNRN_SECTION6_MODE'))));
    if strlength(section6Mode) == 0
        section6Mode = "full";
    end

    scriptPath = sourceFile;
    scriptDirectory = stageDirectory;
    cfg6 = inference_configuration(scriptDirectory, section6Mode);
    addpath(cfg6.ClassDirectory);
    assert(exist('BOMR', 'class') == 8, 'BOMR class was not found in %s.', cfg6.ClassDirectory);

    fprintf('Definitive Section 6 analysis | mode: %s\n', cfg6.RunMode);
    fprintf('Final BOMR input : %s\n', cfg6.FinalTauFile);
    fprintf('Tau selection input: %s\n', cfg6.TauSelectionFile);
    fprintf('Output directory : %s\n\n', cfg6.OutputDirectory);

    started6 = datetime('now', 'TimeZone', 'local');
    try
        loadedFinal = load(cfg6.FinalTauFile, 'FinalTauResults');
        loadedSelection = load(cfg6.TauSelectionFile, 'TauSelectionResults');
        assert(isfield(loadedFinal, 'FinalTauResults') && isfield(loadedSelection, 'TauSelectionResults'), ...
               'The required MAT variables are missing.');
        Section6Results = inference_run_pipeline(loadedFinal.FinalTauResults, ...
                                                 loadedSelection.TauSelectionResults, cfg6, scriptPath, started6);

        fprintf('Writing and validating definitive outputs.\n');
        temporaryWorkbook = [tempname(cfg6.OutputDirectory) '.xlsx'];
        temporaryMat = [tempname(cfg6.OutputDirectory) '.mat'];
        temporaryConditional = [tempname(cfg6.OutputDirectory) '.pdf'];
        temporaryResidual = [tempname(cfg6.OutputDirectory) '.pdf'];
        temporaryCalibration = [tempname(cfg6.OutputDirectory) '.pdf'];
        cleanup6 = onCleanup(@()inference_delete_temporary({temporaryWorkbook, temporaryMat, ...
                                                            temporaryConditional, temporaryResidual, temporaryCalibration}));

        if cfg6.RenderFigures
            fprintf('  Rendering three PDF figures...\n');
            inference_create_figures(Section6Results, temporaryConditional, temporaryResidual, temporaryCalibration);
            fprintf('  PDF figures complete.\n');
            figureFiles = [string(cfg6.ConditionalFigureFile); string(cfg6.ResidualFigureFile); string(cfg6.CalibrationFigureFile)];
            figureNames = ["Conditional utilization"; "Holdout residual Q-Q"; "Holdout joint calibration"];
            hashes = [inference_sha256_file(temporaryConditional); inference_sha256_file(temporaryResidual); inference_sha256_file(temporaryCalibration)];
            Section6Results.Figures = table(figureNames, figureFiles, true(3, 1), hashes, ...
                                            'VariableNames', {'Figure', 'OutputFile', 'Generated', 'SHA256'});
        else
            Section6Results.Figures = table(["Conditional utilization"; "Holdout residual Q-Q"; "Holdout joint calibration"], ...
                                            [string(cfg6.ConditionalFigureFile); string(cfg6.ResidualFigureFile); string(cfg6.CalibrationFigureFile)], ...
                                            false(3, 1), strings(3, 1), 'VariableNames', {'Figure', 'OutputFile', 'Generated', 'SHA256'});
        end

        Section6Results.Protocol.Completed = datetime('now', 'TimeZone', 'local');
        Section6Results.Protocol.ElapsedSeconds = seconds(Section6Results.Protocol.Completed - started6);
        fprintf('  Exporting Excel sheets...\n');
        expected6 = inference_export_workbook(Section6Results, temporaryWorkbook);
        fprintf('  Excel export complete; validating sheets...\n');
        manifest6 = inference_validate_workbook(temporaryWorkbook, expected6);
        assert(all(manifest6.Readable), 'One or more workbook sheets failed validation.');
        Section6Results.Export = struct('WorkbookManifest', manifest6, ...
                                        'WorkbookSHA256', inference_sha256_file(temporaryWorkbook), 'OutputMatFile', cfg6.OutputMatFile, ...
                                        'OutputExcelFile', cfg6.OutputExcelFile, 'ConditionalFigureFile', cfg6.ConditionalFigureFile, ...
                                        'ResidualFigureFile', cfg6.ResidualFigureFile, 'CalibrationFigureFile', cfg6.CalibrationFigureFile);
        save(temporaryMat, 'Section6Results', '-v7.3');

        inference_archive_existing(cfg6.OutputMatFile);
        inference_archive_existing(cfg6.OutputExcelFile);
        [ok, msg] = movefile(temporaryMat, cfg6.OutputMatFile, 'f');
        assert(ok, '%s', msg);
        [ok, msg] = movefile(temporaryWorkbook, cfg6.OutputExcelFile, 'f');
        assert(ok, '%s', msg);
        if cfg6.RenderFigures
            inference_archive_existing(cfg6.ConditionalFigureFile);
            inference_archive_existing(cfg6.ResidualFigureFile);
            inference_archive_existing(cfg6.CalibrationFigureFile);
            [ok, msg] = movefile(temporaryConditional, cfg6.ConditionalFigureFile, 'f');
            assert(ok, '%s', msg);
            [ok, msg] = movefile(temporaryResidual, cfg6.ResidualFigureFile, 'f');
            assert(ok, '%s', msg);
            [ok, msg] = movefile(temporaryCalibration, cfg6.CalibrationFigureFile, 'f');
            assert(ok, '%s', msg);
        end

        fprintf('\nDEFINITIVE SECTION 6 ANALYSIS COMPLETE\n');
        fprintf('Model: BOMR-1 | estimated tau %.6f | parameters %d\n', ...
                Section6Results.FullSample.Fit.Parameters.Tau, Section6Results.Training.Fit.NumParameters);
        fprintf('Training AIC %.3f | BIC %.3f | holdout log score %.6f\n', ...
                Section6Results.Training.Fit.AIC, Section6Results.Training.Fit.BIC, ...
                Section6Results.Training.HoldoutMeanLogScore);
        fprintf('MAT   : %s\nExcel : %s\n', cfg6.OutputMatFile, cfg6.OutputExcelFile);
    catch ME
        FailureReport = struct('Status', "Failed", 'RunMode', section6Mode, 'Started', started6, ...
                               'Failed', datetime('now', 'TimeZone', 'local'), 'ScriptPath', scriptPath, ...
                               'Identifier', string(ME.identifier), 'Message', string(ME.message), ...
                               'Report', string(getReport(ME, 'extended', 'hyperlinks', 'off')));
        try
            save(cfg6.FailureMatFile, 'FailureReport', '-v7.3');
        catch
        end
        fprintf(2, '\nDefinitive Section 6 analysis failed: %s\n', ME.message);
        rethrow(ME);
    end

end

function d = inference_make_design(t, state, D)
    base = empirical_predictors(t);
    d = struct('Y', [t.dvisit, t.ndvisit], ...
               'X', base(:, shared_selected_columns(state.Mean, D)), 'W', base(:, shared_selected_columns(state.Dispersion, D)), ...
               'Z', base(:, shared_selected_columns(state.Association, D)));
end

function [names, blocks] = inference_component_names(mask, D)
    cols = shared_selected_columns(mask, D);
    names = D.ColumnNames(cols);
    blocks = strings(size(cols));
    blocks(1) = "Intercept";
    pos = 1;
    for g = find(mask)
        k = numel(D.GroupColumns{g});
        blocks(pos + (1:k)) = D.GroupNames(g);
        pos = pos + k;
    end
end

function T = inference_label_coefficients(T, state, D, K)
    [xn, xb] = inference_component_names(state.Mean, D);
    [wn, wb] = inference_component_names(state.Dispersion, D);
    [zn, zb] = inference_component_names(state.Association, D);
    n = height(T);
    BaseComponent = strings(n, 1);
    Equation = BaseComponent;
    Covariate = BaseComponent;
    Block = BaseComponent;
    for i = 1:n
        nm = string(T.Parameter(i));
        tok = regexp(nm, '^(beta|delta)([12])_(\d+)$', 'tokens', 'once');
        if ~isempty(tok)
            col = str2double(tok{3});
            Equation(i) = "Margin " + string(tok{2});
            if string(tok{1}) == "beta"
                BaseComponent(i) = "Mean";
                Covariate(i) = xn(col);
                Block(i) = xb(col);
            else
                BaseComponent(i) = "Dispersion";
                Covariate(i) = wn(col);
                Block(i) = wb(col);
            end
        else
            tok = regexp(nm, '^gamma_(.+)_z(\d+)$', 'tokens', 'once');
            if ~isempty(tok)
                BaseComponent(i) = "Association";
                Equation(i) = string(tok{1});
                col = str2double(tok{2});
                Covariate(i) = zn(col);
                Block(i) = zb(col);
            end
            if nm == "log_tau"
                BaseComponent(i) = "Tau";
                Equation(i) = "Joint";
                Covariate(i) = "tau";
                Block(i) = "Tau";
            end
        end
    end
    T = addvars(T, BaseComponent, Equation, Covariate, Block, 'After', 'Parameter');
    T.Properties.UserData = struct('K', K);
end

function T = inference_enhance_coefficients(T)
    Significance = repmat("", height(T), 1);
    p = T.PValue;
    Significance(p < .1) = ".";
    Significance(p < .05) = "*";
    Significance(p < .01) = "**";
    Significance(p < .001) = "***";
    SignificantAt5Percent = p < .05;
    EffectScale = repmat("Link scale", height(T), 1);
    continuous = ismember(T.Block, ["BMI", "Income", "Age", "Education"]);
    categorical = ~continuous & T.Block ~= "Intercept" & T.BaseComponent ~= "Association";
    EffectScale(continuous) = "Per one training-sample standard deviation";
    EffectScale(categorical) = "Relative to the stated reference category";
    EffectScale(T.Block == "Intercept") = "Baseline intercept";
    T = addvars(T, EffectScale, Significance, SignificantAt5Percent, 'After', 'Block');
end

function T = inference_ratio_effects(C, component, newName)
    T = C(C.BaseComponent == component, :);
    Ratio = exp(T.Estimate);
    RatioCI95Low = exp(T.CI95Low);
    RatioCI95High = exp(T.CI95High);
    T = addvars(T, Ratio, RatioCI95Low, RatioCI95High, 'After', 'CI95High');
    ratioNames = [string(newName), string(newName) + "CI95Low", string(newName) + "CI95High"];
    T.Properties.VariableNames(end - 2:end) = cellstr(ratioNames);
end

function T = inference_wald_block_tests(f, state, D)
    L = inference_label_coefficients(f.Coefficients, state, D, f.K);
    components = ["Mean", "Dispersion", "Association"];
    Component = strings(0, 1);
    CovariateBlock = Component;
    Statistic = [];
    DF = [];
    PValue = [];
    Reliable = false(0, 1);
    for c = components
        blocks = unique(L.Block(L.BaseComponent == c), 'stable');
        for b = blocks'
            ix = find(L.BaseComponent == c & L.Block == b);
            if isempty(ix)
                continue
            end
            stat = NaN;
            pv = NaN;
            reliable = f.Diagnostics.InferenceReliable;
            if reliable
                C = f.Covariance(ix, ix);
                v = f.ParameterVector(ix);
                if all(isfinite(C), 'all') && all(isfinite(v)) && rcond(C) > 1e-12
                    stat = v' * (C \ v);
                    pv = gammainc(stat / 2, numel(ix) / 2, 'upper');
                else
                    reliable = false;
                end
            end
            Component(end + 1, 1) = c;
            CovariateBlock(end + 1, 1) = b;
            Statistic(end + 1, 1) = stat; %#ok<AGROW>
            DF(end + 1, 1) = numel(ix);
            PValue(end + 1, 1) = pv;
            Reliable(end + 1, 1) = reliable; %#ok<AGROW>
        end
    end
    SignificantAt5Percent = PValue < .05;
    T = table(Component, CovariateBlock, Statistic, DF, PValue, SignificantAt5Percent, Reliable);
end

function T = inference_state_table(state, D)
    Covariate = D.GroupNames';
    Mean = state.Mean';
    Dispersion = state.Dispersion';
    Association = state.Association';
    T = table(Covariate, Mean, Dispersion, Association);
end

function s = inference_join_covariates(mask, D)
    if ~any(mask)
        s = "Intercept only";
    else
        s = "Intercept, " + join(D.GroupNames(mask), ", ");
    end
end

function T = inference_diagnostics_table(f, attempts, n)
    Observations = n;
    Parameters = f.NumParameters;
    LogLikelihood = f.LogLikelihood;
    AIC = f.AIC;
    BIC = f.BIC;
    Converged = f.Converged;
    InferenceReliable = f.Diagnostics.InferenceReliable;
    PositiveDefinite = f.Diagnostics.PositiveDefinite;
    ConditionNumber = f.Diagnostics.ConditionNumber;
    CurvatureStable = f.Diagnostics.CurvatureStable;
    CurvatureRelativeDifference = f.Diagnostics.CurvatureRelativeDifference;
    ScaledMeanScoreInfinityNorm = f.Diagnostics.ScaledMeanScoreInfinityNorm;
    NearBoundary = f.Diagnostics.NearBoundary;
    MinCornerFactor = f.Diagnostics.MinCornerFactor;
    ExitFlag = f.ExitFlag;
    InferenceAttempts = attempts;
    Seconds = f.Seconds;
    T = table(Observations, Parameters, LogLikelihood, AIC, BIC, Converged, InferenceReliable, PositiveDefinite, ...
              ConditionNumber, CurvatureStable, CurvatureRelativeDifference, ScaledMeanScoreInfinityNorm, ...
              NearBoundary, MinCornerFactor, ExitFlag, InferenceAttempts, Seconds);
end

function T = inference_performance_summary(Y, p, sample)
    Sample = repmat(string(sample), 6, 1);
    Metric = ["Mean joint log score"; "Minimum corner factor"; ...
              "Observed both zero"; "Predicted both zero"; "Observed both positive"; "Predicted both positive"];
    Value = [mean(p.LogPMF); min(p.MinCornerFactor); mean(all(Y == 0, 2)); mean(p.JointZeroProbability); ...
             mean(all(Y > 0, 2)); mean(p.JointPositiveProbability)];
    T = table(Sample, Metric, Value);
end

function T = inference_marginal_calibration(Y, q, sample)
    Sample = strings(0, 1);
    Outcome = Sample;
    CountCategory = Sample;
    ObservedProbability = [];
    PredictedProbability = [];
    labels = ["0", "1", "2", "3", "4", "5+"];
    for j = 1:2
        outcome = ["Doctor", "Non-doctor"];
        pred = zeros(size(Y, 1), 6);
        for y = 0:4
            pred(:, y + 1) = inference_margin_pmf(y, q, j);
        end
        pred(:, 6) = max(0, 1 - sum(pred(:, 1:5), 2));
        for c = 1:6
            if c <= 5
                obs = mean(Y(:, j) == c - 1);
            else
                obs = mean(Y(:, j) >= 5);
            end
            Sample(end + 1, 1) = string(sample);
            Outcome(end + 1, 1) = outcome(j);
            CountCategory(end + 1, 1) = labels(c); %#ok<AGROW>
            ObservedProbability(end + 1, 1) = obs;
            PredictedProbability(end + 1, 1) = mean(pred(:, c)); %#ok<AGROW>
        end
    end
    Difference = PredictedProbability - ObservedProbability;
    T = table(Sample, Outcome, CountCategory, ObservedProbability, PredictedProbability, Difference);
end

function out = inference_randomized_quantile_residual_outputs(Y, q, seed, sample)
    oldRng = rng;
    guard = onCleanup(@()rng(oldRng));
    rng(seed, 'twister');
    R = zeros(size(Y));
    outcome = ["Doctor"; "Non-doctor"];
    Sample = repmat(string(sample), 2, 1);
    N = repmat(size(Y, 1), 2, 1);
    Mean = zeros(2, 1);
    StandardDeviation = Mean;
    Skewness = Mean;
    ExcessKurtosis = Mean;
    FractionWithin196 = Mean;
    QQRMSE = Mean;
    Probability = (.005:.01:.995)';
    TheoreticalQuantile = sqrt(2) * erfinv(2 * Probability - 1);
    QQ = table;
    for j = 1:2
        [lower, upper] = inference_marginal_cdf_bounds(Y(:, j), q, j);
        u = lower + rand(size(lower)) .* (upper - lower);
        u = min(max(u, realmin), 1 - eps);
        r = sqrt(2) * erfinv(2 * u - 1);
        R(:, j) = r;
        z = (r - mean(r)) / std(r);
        Mean(j) = mean(r);
        StandardDeviation(j) = std(r);
        Skewness(j) = mean(z.^3);
        ExcessKurtosis(j) = mean(z.^4) - 3;
        FractionWithin196(j) = mean(abs(r) <= 1.96);
        observed = quantile(r, Probability);
        QQRMSE(j) = sqrt(mean((observed - TheoreticalQuantile).^2));
        QQ = [QQ; table(repmat(string(sample), numel(Probability), 1), repmat(outcome(j), numel(Probability), 1), ...
                        Probability, TheoreticalQuantile, observed, 'VariableNames', ...
                        {'Sample', 'Outcome', 'Probability', 'TheoreticalQuantile', 'ObservedQuantile'})]; %#ok<AGROW>
    end
    Summary = table(Sample, outcome, N, Mean, StandardDeviation, Skewness, ExcessKurtosis, FractionWithin196, QQRMSE, ...
                    'VariableNames', {'Sample', 'Outcome', 'N', 'Mean', 'StandardDeviation', 'Skewness', 'ExcessKurtosis', 'FractionWithin196', 'QQRMSE'});
    Observation = (1:size(Y, 1))';
    Residuals = table(Observation, R(:, 1), R(:, 2), ...
                      'VariableNames', {'HoldoutRow', 'DoctorResidual', 'NonDoctorResidual'});
    out = struct('Summary', Summary, 'QQ', QQ, 'Residuals', Residuals, 'Seed', seed);
end

function [lower, upper] = inference_marginal_cdf_bounds(y, q, j)
    assert(all(y >= 0 & y == floor(y)), 'Randomized quantile residuals require nonnegative integer outcomes.');
    mu = q.Mu(:, j);
    p0 = q.PZero(:, j);
    lower = zeros(size(y));
    upper = zeros(size(y));
    at0 = y == 0;
    upper(at0) = p0(at0);
    term = p0;
    cdf = p0;
    if string(q.Specification.MarginFamily(j)) == "Poisson"
        t = zeros(size(mu));
    else
        t = q.Dispersion(:, j) .* mu.^(q.VariancePower(j) - 1);
    end
    for k = 1:max(y)
        if string(q.Specification.MarginFamily(j)) == "Poisson"
            next = term .* mu / k;
        else
            next = term .* (mu + (k - 1) .* t) ./ (k .* (1 + t));
        end
        use = y == k;
        lower(use) = cdf(use);
        upper(use) = cdf(use) + next(use);
        cdf = cdf + next;
        term = next;
    end
    assert(all(upper > lower & lower >= 0 & upper <= 1 + 1e-10), 'Invalid marginal CDF bounds for residual calculation.');
    upper = min(upper, 1);
end

function T = inference_adequacy_summary(marginalCalibration, jointCalibration, residualSummary)
    Metric = ["Maximum absolute holdout marginal-calibration gap"; ...
              "Maximum absolute holdout joint-event calibration gap"; ...
              "Doctor holdout randomized-quantile-residual mean"; ...
              "Doctor holdout randomized-quantile-residual standard deviation"; ...
              "Non-doctor holdout randomized-quantile-residual mean"; ...
              "Non-doctor holdout randomized-quantile-residual standard deviation"];
    doctor = residualSummary.Outcome == "Doctor";
    nonDoctor = residualSummary.Outcome == "Non-doctor";
    Value = [max(abs(marginalCalibration.Difference)); max(abs(jointCalibration.Difference)); ...
             residualSummary.Mean(doctor); residualSummary.StandardDeviation(doctor); ...
             residualSummary.Mean(nonDoctor); residualSummary.StandardDeviation(nonDoctor)];
    Reference = ["Closer to zero is better"; "Closer to zero is better"; "Reference 0"; "Reference 1"; "Reference 0"; "Reference 1"];
    T = table(Metric, Value, Reference);
end

function tf = inference_observed_event(Y, lo, hi)
    tf = true(size(Y, 1), 1);
    for j = 1:2
        tf = tf & Y(:, j) >= lo(j) & Y(:, j) <= hi(j);
    end
end

function out = inference_association_outputs(f, d, state, D)
    q = BOMR.evaluate(d, f.Parameters);
    K = f.K;
    L = K + 1;
    labels = ["B", compose("H%d", 1:K)];
    Channel = strings(L^2, 1);
    pos = 0;
    Theta = zeros(size(d.X, 1), L^2);
    Rho = Theta;
    for col = 1:L
        for row = 1:L
            pos = pos + 1;
            Channel(pos) = labels(row) + "-" + labels(col);
            Theta(:, pos) = squeeze(q.Theta(row, col, :));
            Rho(:, pos) = squeeze(q.FeatureCorrelation(row, col, :));
        end
    end
    ThetaSummary = shared_summary_columns(Channel, Theta);
    FeatureCorrelationSummary = shared_summary_columns(Channel, Rho);
    CountCorrelation = table(mean(q.CountCorrelation), std(q.CountCorrelation), prctile(q.CountCorrelation, 2.5), ...
                             median(q.CountCorrelation), prctile(q.CountCorrelation, 97.5), min(q.CountCorrelation), max(q.CountCorrelation), ...
                             'VariableNames', {'Mean', 'StandardDeviation', 'P2_5', 'Median', 'P97_5', 'Minimum', 'Maximum'});
    coef = inference_label_coefficients(f.Coefficients, state, D, K);
    gamma = coef.BaseComponent == "Association";
    GammaCoefficients = inference_enhance_coefficients(coef(gamma, :));
    JointWald = NaN;
    JointDF = sum(gamma);
    JointPValue = NaN;
    if f.Diagnostics.InferenceReliable && JointDF > 0
        b = f.ParameterVector(gamma);
        C = f.Covariance(gamma, gamma);
        if all(isfinite(C), 'all') && rcond(C) > 1e-12
            JointWald = b' * (C \ b);
            JointPValue = gammainc(JointWald / 2, JointDF / 2, 'upper');
        end
    end
    JointTest = table(JointWald, JointDF, JointPValue, f.Diagnostics.InferenceReliable, ...
                      'VariableNames', {'Statistic', 'DF', 'PValue', 'InferenceReliable'});
    out = struct('GammaCoefficients', GammaCoefficients, 'ThetaSummary', ThetaSummary, ...
                 'FeatureCorrelationSummary', FeatureCorrelationSummary, 'CountCorrelation', CountCorrelation, ...
                 'JointTest', JointTest, 'Channel', Channel, 'ThetaByObservation', Theta, 'FeatureCorrelationByObservation', Rho);
end

function out = inference_conditional_outputs(f, d, levels)
    q = BOMR.evaluate(d, f.Parameters);
    n = numel(levels);
    Direction = [repmat("Doctor | non-doctor", n, 1); repmat("Non-doctor | doctor", n, 1)];
    ConditioningCount = [levels; levels];
    ConditionalMean = zeros(2 * n, 1);
    ProbabilityPositive = ConditionalMean;
    ProbabilityAtLeast3 = ConditionalMean;
    for j = 1:n
        g = levels(j);
        given = repmat([g, g], size(d.X, 1), 1);
        cp = BOMR.conditional(d, f.Parameters, given, 'EventLower', [1, 1], 'EventUpper', [Inf, Inf]);
        ch = BOMR.conditional(d, f.Parameters, given, 'EventLower', [3, 3], 'EventUpper', [Inf, Inf]);
        w1 = inference_margin_pmf(g, q, 1);
        w2 = inference_margin_pmf(g, q, 2);
        w1 = w1 / sum(w1);
        w2 = w2 / sum(w2);
        ConditionalMean(j) = sum(w2 .* cp.Mean(:, 1));
        ProbabilityPositive(j) = sum(w2 .* cp.EventProbability(:, 1));
        ProbabilityAtLeast3(j) = sum(w2 .* ch.EventProbability(:, 1));
        r = n + j;
        ConditionalMean(r) = sum(w1 .* cp.Mean(:, 2));
        ProbabilityPositive(r) = sum(w1 .* cp.EventProbability(:, 2));
        ProbabilityAtLeast3(r) = sum(w1 .* ch.EventProbability(:, 2));
    end
    ConditionalTable = table(Direction, ConditioningCount, ConditionalMean, ProbabilityPositive, ProbabilityAtLeast3);
    MarginalTable = table(["Doctor"; "Non-doctor"], mean(q.Mu, 1)', mean(q.PPositive, 1)', ...
                          [mean(1 - inference_margin_cdf2(q, 1)); mean(1 - inference_margin_cdf2(q, 2))], ...
                          'VariableNames', {'Outcome', 'Mean', 'ProbabilityPositive', 'ProbabilityAtLeast3'});
    out = struct('ConditionalTable', ConditionalTable, 'MarginalTable', MarginalTable);
end

function out = inference_theta_effect_outputs(f, d, levels)
    v = inference_theta_effect_point_values(d, f.Parameters, levels);
    n = numel(levels);
    Direction = [repmat("Doctor | non-doctor", n, 1); repmat("Non-doctor | doctor", n, 1)];
    ConditioningCount = [levels; levels];
    IndependentMean = v.IndependentMean;
    FullMean = v.FullMean;
    IndependentPPositive = v.IndependentPPositive;
    FullPPositive = v.FullPPositive;
    IndependentPAtLeast3 = v.IndependentPAtLeast3;
    FullPAtLeast3 = v.FullPAtLeast3;
    ConditionalEffects = table(Direction, ConditioningCount, IndependentMean, FullMean, FullMean - IndependentMean, ...
                               100 * (FullMean - IndependentMean) ./ IndependentMean, IndependentPPositive, FullPPositive, ...
                               FullPPositive - IndependentPPositive, 100 * (FullPPositive - IndependentPPositive) ./ IndependentPPositive, ...
                               IndependentPAtLeast3, FullPAtLeast3, FullPAtLeast3 - IndependentPAtLeast3, ...
                               100 * (FullPAtLeast3 - IndependentPAtLeast3) ./ IndependentPAtLeast3, ...
                               'VariableNames', {'Direction', 'ConditioningCount', 'IndependentMean', 'FullMean', 'MeanEffect', 'MeanPercent', ...
                                               'IndependentPPositive', 'FullPPositive', 'PositiveEffect', 'PositivePercent', ...
                                               'IndependentPAtLeast3', 'FullPAtLeast3', 'HighEffect', 'HighPercent'});
    Event = inference_joint_event_names();
    FullProbability = v.FullJoint;
    IndependentProbability = v.IndependentJoint;
    JointEventEffects = table(Event, IndependentProbability, FullProbability, FullProbability - IndependentProbability, ...
                              100 * (FullProbability - IndependentProbability) ./ IndependentProbability, ...
                              'VariableNames', {'Event', 'IndependentProbability', 'FullProbability', 'ThetaEffect', 'RelativeChangePercent'});
    out = struct('ConditionalEffects', ConditionalEffects, 'JointEventEffects', JointEventEffects);
end

function v = inference_theta_effect_point_values(d, full, levels)
    q = BOMR.evaluate(d, full);
    n = numel(levels);
    m = 2 * n;
    v = struct('IndependentMean', zeros(m, 1), 'FullMean', zeros(m, 1), ...
               'IndependentPPositive', zeros(m, 1), 'FullPPositive', zeros(m, 1), ...
               'IndependentPAtLeast3', zeros(m, 1), 'FullPAtLeast3', zeros(m, 1), ...
               'IndependentJoint', zeros(6, 1), 'FullJoint', zeros(6, 1));
    tail3 = [1 - inference_margin_cdf2(q, 1), 1 - inference_margin_cdf2(q, 2)];
    for j = 1:n
        g = levels(j);
        given = repmat([g, g], size(d.X, 1), 1);
        fp = BOMR.conditional(d, full, given, 'EventLower', [1, 1], 'EventUpper', [Inf, Inf]);
        fh = BOMR.conditional(d, full, given, 'EventLower', [3, 3], 'EventUpper', [Inf, Inf]);
        w1 = inference_normalized_weights(inference_margin_pmf(g, q, 1));
        w2 = inference_normalized_weights(inference_margin_pmf(g, q, 2));
        v.FullMean(j) = sum(w2 .* fp.Mean(:, 1));
        v.IndependentMean(j) = sum(w2 .* q.Mu(:, 1));
        v.FullPPositive(j) = sum(w2 .* fp.EventProbability(:, 1));
        v.IndependentPPositive(j) = sum(w2 .* q.PPositive(:, 1));
        v.FullPAtLeast3(j) = sum(w2 .* fh.EventProbability(:, 1));
        v.IndependentPAtLeast3(j) = sum(w2 .* tail3(:, 1));
        r = n + j;
        v.FullMean(r) = sum(w1 .* fp.Mean(:, 2));
        v.IndependentMean(r) = sum(w1 .* q.Mu(:, 2));
        v.FullPPositive(r) = sum(w1 .* fp.EventProbability(:, 2));
        v.IndependentPPositive(r) = sum(w1 .* q.PPositive(:, 2));
        v.FullPAtLeast3(r) = sum(w1 .* fh.EventProbability(:, 2));
        v.IndependentPAtLeast3(r) = sum(w1 .* tail3(:, 2));
    end
    lo = [0 0; 1 1; 2 2; 3 3; 3 0; 0 3];
    hi = [0 0; Inf Inf; Inf Inf; Inf Inf; Inf 0; 0 Inf];
    for j = 1:6
        v.FullJoint(j) = mean(BOMR.event(d, full, lo(j, :), hi(j, :)));
    end
    p1 = inference_margin_pmf(1, q, 1);
    p2 = inference_margin_pmf(1, q, 2);
    tail2 = [q.PPositive(:, 1) - p1, q.PPositive(:, 2) - p2];
    v.IndependentJoint = [mean(q.PZero(:, 1) .* q.PZero(:, 2)); mean(q.PPositive(:, 1) .* q.PPositive(:, 2)); ...
                          mean(tail2(:, 1) .* tail2(:, 2)); mean(tail3(:, 1) .* tail3(:, 2)); ...
                          mean(tail3(:, 1) .* q.PZero(:, 2)); mean(q.PZero(:, 1) .* tail3(:, 2))];
end

function w = inference_normalized_weights(w)
    s = sum(w);
    assert(isfinite(s) && s > 0, 'Conditioning-event weights are degenerate.');
    w = w / s;
end

function Event = inference_joint_event_names()
    Event = ["Both zero"; "Both positive"; "Both at least 2"; "Both at least 3"; ...
             "Doctor at least 3, non-doctor zero"; "Doctor zero, non-doctor at least 3"];
end

function [lo, hi] = inference_interval_columns(X)
    q = prctile(X, [2.5 97.5], 1);
    lo = q(1, :)';
    hi = q(2, :)';
end

function p = inference_margin_pmf(y, q, j)
    mu = q.Mu(:, j);
    fam = string(q.Specification.MarginFamily(j));
    if fam == "Poisson"
        p = exp(-mu + y .* log(mu) - gammaln(y + 1));
        return
    end
    a = q.Dispersion(:, j);
    nu = q.VariancePower(j);
    t = a .* mu.^(nu - 1);
    r = mu ./ t;
    p = exp(gammaln(y + r) - gammaln(r) - gammaln(y + 1) - r .* log1p(t) + y .* (log(t) - log1p(t)));
end

function c = inference_margin_cdf2(q, j)
    c = inference_margin_pmf(0, q, j) + inference_margin_pmf(1, q, j) + inference_margin_pmf(2, q, j);
end

function [C, R] = inference_covariance_tables(f, L)
    names = matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(string(L.Parameter)));
    C = array2table(f.Covariance, 'VariableNames', cellstr(names));
    C = addvars(C, string(L.Parameter), 'Before', 1, 'NewVariableNames', 'Parameter');
    s = sqrt(max(diag(f.Covariance), 0));
    den = s * s';
    corr = f.Covariance ./ den;
    corr(~isfinite(corr)) = NaN;
    R = array2table(corr, 'VariableNames', cellstr(names));
    R = addvars(R, string(L.Parameter), 'Before', 1, 'NewVariableNames', 'Parameter');
end

function T = inference_sample_summary(t, label)
    Sample = string(label);
    N = height(t);
    DoctorMean = mean(t.dvisit);
    DoctorVariance = var(t.dvisit);
    DoctorZero = mean(t.dvisit == 0);
    NonDoctorMean = mean(t.ndvisit);
    NonDoctorVariance = var(t.ndvisit);
    NonDoctorZero = mean(t.ndvisit == 0);
    BothZero = mean(t.dvisit == 0 & t.ndvisit == 0);
    BothPositive = mean(t.dvisit > 0 & t.ndvisit > 0);
    BothAtLeast3 = mean(t.dvisit >= 3 & t.ndvisit >= 3);
    T = table(Sample, N, DoctorMean, DoctorVariance, DoctorZero, NonDoctorMean, NonDoctorVariance, NonDoctorZero, BothZero, BothPositive, BothAtLeast3);
end

function T = inference_continuous_summary(train, test, full, names)
    T = table;
    tables = {train, test, full};
    labels = ["Original training", "Original holdout", "Complete sample"];
    for s = 1:3
        for j = 1:numel(names)
            x = tables{s}.(names{j});
            row = table(labels(s), string(names{j}), numel(x), mean(x), std(x), min(x), ...
                        prctile(x, 25), median(x), prctile(x, 75), max(x), ...
                        'VariableNames', {'Sample', 'Variable', 'N', 'Mean', 'StandardDeviation', 'Minimum', 'P25', 'Median', 'P75', 'Maximum'});
            T = [T; row]; %#ok<AGROW>
        end
    end
end

function T = inference_categorical_summary(train, test, full)
    T = table;
    tables = {train, test, full};
    samples = ["Original training", "Original holdout", "Complete sample"];
    variables = ["ethnicity", "region", "gender", "hypertension", "hyperlipidemia"];
    labels = {{"White", "Black", "Native American", "Other"}, {"Northeast", "Midwest", "South", "West"}, ...
              {"Female", "Male"}, {"No", "Yes"}, {"No", "Yes"}};
    for s = 1:3
        for v = 1:numel(variables)
            x = tables{s}.(variables(v));
            codes = unique(x)';
            for code = codes
                c = double(code) + double(ismember(variables(v), ["gender", "hypertension", "hyperlipidemia"]));
                if ismember(variables(v), ["ethnicity", "region"])
                    c = double(code);
                end
                if c >= 1 && c <= numel(labels{v})
                    category = string(labels{v}{c});
                else
                    category = "Code " + string(code);
                end
                Count = sum(x == code);
                Percent = 100 * Count / numel(x);
                row = table(samples(s), variables(v), double(code), category, Count, Percent, ...
                            'VariableNames', {'Sample', 'Variable', 'Code', 'Category', 'Count', 'Percent'});
                T = [T; row]; %#ok<AGROW>
            end
        end
    end
end

function M = inference_validate_workbook(file, expected)
    actual = sheetnames(file);
    Sheet = expected(:);
    Present = ismember(Sheet, actual);
    Readable = false(size(Sheet));
    FirstCell = strings(size(Sheet));
    for j = 1:numel(Sheet)
        if ~Present(j)
            continue
        end
        try
            c = readcell(file, 'Sheet', Sheet(j), 'Range', 'A1:A2');
            Readable(j) = ~isempty(c);
            FirstCell(j) = string(c{1});
        catch
            Readable(j) = false;
        end
    end
    M = table(Sheet, Present, Readable, FirstCell);
end

function h = inference_sha256_file(path)
    fid = fopen(path, 'rb');
    assert(fid >= 0, 'Cannot open %s for hashing.', path);
    guard = onCleanup(@()fclose(fid));
    bytes = fread(fid, Inf, '*uint8');
    md = java.security.MessageDigest.getInstance('SHA-256');
    md.update(bytes);
    h = upper(reshape(dec2hex(typecast(md.digest(), 'uint8'), 2)', 1, []));
end

%% DEFINITIVE SECTION 6 LOCAL FUNCTIONS

function cfg = inference_configuration(scriptDirectory, mode)
    assert(any(mode == ["full", "smoke"]), 'BNRN_SECTION6_MODE must be full or smoke.');
    cfg = struct;
    cfg.ProtocolVersion = "BNRN-section6-definitive-v1";
    cfg.RunMode = mode;
    cfg.ScriptDirectory = scriptDirectory;
    cfg.Started = datetime('now', 'TimeZone', 'local');
    inputOverride = strtrim(string(getenv('BNRN_SECTION6_INPUT_DIR')));
    if strlength(inputOverride) > 0
        inputDirectory = char(inputOverride);
    else
        inputDirectory = scriptDirectory;
    end
    if ~isfile(fullfile(inputDirectory, 'BNRN_TauFinal_AllResults.mat'))
        candidates = {scriptDirectory, fullfile(fileparts(scriptDirectory), 'Tau')};
        inputDirectory = '';
        for j = 1:numel(candidates)
            if isfile(fullfile(candidates{j}, 'BNRN_TauFinal_AllResults.mat')) && ...
                    isfile(fullfile(candidates{j}, 'BNRN_TauSelection_AllResults.mat'))
                inputDirectory = candidates{j};
                break
            end
        end
    end
    assert(~isempty(inputDirectory), 'Cannot locate the completed estimated-tau inputs.');
    cfg.InputDirectory = inputDirectory;
    cfg.FinalTauFile = fullfile(inputDirectory, 'BNRN_TauFinal_AllResults.mat');
    cfg.TauSelectionFile = fullfile(inputDirectory, 'BNRN_TauSelection_AllResults.mat');
    assert(isfile(cfg.FinalTauFile) && isfile(cfg.TauSelectionFile), 'Both estimated-tau MAT inputs are required.');

    outputOverride = strtrim(string(getenv('BNRN_SECTION6_OUTPUT_DIR')));
    if strlength(outputOverride) > 0
        cfg.OutputDirectory = char(outputOverride);
    else
        cfg.OutputDirectory = scriptDirectory;
    end
    if ~isfolder(cfg.OutputDirectory)
        mkdir(cfg.OutputDirectory);
    end
    classOverride = strtrim(string(getenv('BNRN_CLASS_DIR')));
    if strlength(classOverride) > 0
        cfg.ClassDirectory = char(classOverride);
    else
        projectRoot = fileparts(fileparts(scriptDirectory));
        choices = {fullfile(projectRoot, 'Classes'), fullfile(fileparts(scriptDirectory), 'Classes'), fullfile(scriptDirectory, 'Classes')};
        cfg.ClassDirectory = '';
        for j = 1:numel(choices)
            if isfile(fullfile(choices{j}, 'BOMR.m'))
                cfg.ClassDirectory = choices{j};
                break
            end
        end
    end
    assert(~isempty(cfg.ClassDirectory) && isfile(fullfile(cfg.ClassDirectory, 'BOMR.m')), 'BOMR.m was not found.');

    parallelText = lower(strtrim(string(getenv('BNRN_SECTION6_PARALLEL'))));
    if strlength(parallelText) == 0
        cfg.UseParallel = true;
    else
        cfg.UseParallel = any(parallelText == ["true", "1", "yes"]);
    end
    workersText = strtrim(string(getenv('BNRN_SECTION6_WORKERS')));
    if strlength(workersText) == 0
        cfg.NumWorkers = 8;
    else
        cfg.NumWorkers = str2double(workersText);
    end
    assert(isfinite(cfg.NumWorkers) && cfg.NumWorkers >= 1 && fix(cfg.NumWorkers) == cfg.NumWorkers, 'Invalid worker count.');
    gjrmText = lower(strtrim(string(getenv('BNRN_SECTION6_RUN_GJRM'))));
    if strlength(gjrmText) == 0
        cfg.RunGJRM = true;
    else
        cfg.RunGJRM = any(gjrmText == ["true", "1", "yes"]);
    end
    cfg.RBackend = fullfile(fileparts(scriptDirectory), 'Benchmark_table', 'copula_benchmarks.R');
    [rscript, rLibrary] = configure_r(cfg.RBackend);
    cfg.Rscript = string(rscript);
    cfg.RLibrary = string(rLibrary);
    cfg.RenderFigures = true;
    cfg.UncertaintyDraws = 500;
    cfg.UncertaintySeed = 20261027;
    cfg.ResidualSeed = 20261031;
    cfg.ConditionalLevels = (0:5)';
    cfg.Seed = 20261011;
    cfg.NumStarts = 2;
    cfg.RescueNumStarts = 4;
    cfg.MaxIterations = 1200;
    cfg.MaxFunctionEvaluations = 120000;
    cfg.BootstrapDraws = 2000;
    cfg.SmokeTrainingRows = 600;
    cfg.SmokeTestRows = 250;
    cfg.AllowSmokeCovarianceAdjustment = false;
    suffix = '';
    if mode == "smoke"
        suffix = '_SMOKE';
        cfg.UncertaintyDraws = 20;
        cfg.BootstrapDraws = 100;
        cfg.ConditionalLevels = [0; 1; 2];
        cfg.NumStarts = 1;
        cfg.RescueNumStarts = 1;
        cfg.MaxIterations = 350;
        cfg.MaxFunctionEvaluations = 35000;
        cfg.RenderFigures = false;
        cfg.UseParallel = false;
    end
    renderText = lower(strtrim(string(getenv('BNRN_SECTION6_RENDER_FIGURES'))));
    if strlength(renderText) > 0
        cfg.RenderFigures = any(renderText == ["true", "1", "yes"]);
    end
    cfg.OutputMatFile = fullfile(cfg.OutputDirectory, ['BNRN_Section6Final_AllResults' suffix '.mat']);
    cfg.OutputExcelFile = fullfile(cfg.OutputDirectory, ['BNRN_Section6Final_Tables' suffix '.xlsx']);
    cfg.ConditionalFigureFile = fullfile(cfg.OutputDirectory, ['BNRN_Section6_ConditionalDependence' suffix '.pdf']);
    cfg.ResidualFigureFile = fullfile(cfg.OutputDirectory, ['BNRN_Section6_HoldoutResidualQQ' suffix '.pdf']);
    cfg.CalibrationFigureFile = fullfile(cfg.OutputDirectory, ['BNRN_Section6_JointCalibration' suffix '.pdf']);
    cfg.FailureMatFile = fullfile(cfg.OutputDirectory, ['BNRN_Section6Final_FAILED' suffix '.mat']);
end

function R = inference_run_pipeline(F, S, cfg, scriptPath, started)
    assert(startsWith(string(F.Status), "Complete") && startsWith(string(S.Status), "Complete"), 'Inputs are incomplete.');
    record = F.WinnerRecord;
    training = F.FinalTraining;
    fullSample = F.FinalFullSample;
    assert(record.K == 1 && training.Fit.K == 1 && fullSample.Fit.K == 1, 'The definitive model must be BOMR-1.');
    assert(training.Fit.NumParameters == 45 && fullSample.Fit.NumParameters == 45, 'Expected the 45-parameter final model.');
    assert(training.Fit.Diagnostics.InferenceReliable && fullSample.Fit.Diagnostics.InferenceReliable, ...
           'Final training or full-sample inference is unreliable.');
    assert(abs(training.Fit.Parameters.Tau - 1) > .05 && abs(fullSample.Fit.Parameters.Tau - 1) > .05, ...
           'Tau does not appear to have been estimated.');

    D = F.Data.CovariateDictionary;
    trainTable = F.Data.TrainingTable;
    testTable = F.Data.TestTable;
    if cfg.RunMode == "smoke"
        trainTable = trainTable(1:min(cfg.SmokeTrainingRows, height(trainTable)), :);
        testTable = testTable(1:min(cfg.SmokeTestRows, height(testTable)), :);
    end
    fullTable = [trainTable; testTable];
    trainData = inference_make_design(trainTable, record.State, D);
    testData = inference_make_design(testTable, record.State, D);
    fullData = inference_make_design(fullTable, record.State, D);
    trainPrediction = BOMR.evaluate(trainData, training.Fit.Parameters);
    testPrediction = BOMR.evaluate(testData, training.Fit.Parameters);
    fullPrediction = BOMR.evaluate(fullData, fullSample.Fit.Parameters);

    fprintf('Stage 1/4: recomputing final BOMR-1 paper quantities.\n');
    coefficients = inference_enhance_coefficients(inference_label_coefficients(fullSample.Fit.Coefficients, record.State, D, 1));
    meanEffects = inference_ratio_effects(coefficients, "Mean", "RateRatio");
    dispersionEffects = inference_ratio_effects(coefficients, "Dispersion", "DispersionRatio");
    marginalEffects = inference_marginal_effects_table(meanEffects, dispersionEffects);
    blockTests = inference_wald_block_tests(fullSample.Fit, record.State, D);
    association = inference_association_outputs(fullSample.Fit, fullData, record.State, D);
    conditionals = inference_conditional_outputs(fullSample.Fit, fullData, cfg.ConditionalLevels);
    thetaEffects = inference_theta_effect_outputs(fullSample.Fit, fullData, cfg.ConditionalLevels);
    [thetaEffects, uncertaintyDiagnostics] = inference_add_summary_uncertainty(fullSample.Fit, fullData, ...
                                                                               cfg.ConditionalLevels, thetaEffects, cfg);
    thetaEffects = inference_add_effect_tests(thetaEffects);
    [covarianceTable, parameterCorrelation] = inference_covariance_tables(fullSample.Fit, coefficients);

    fprintf('Stage 2/4: recomputing holdout adequacy and calibration.\n');
    holdoutPerformance = [inference_performance_summary(trainData.Y, trainPrediction, "Training"); ...
                          inference_performance_summary(testData.Y, testPrediction, "Holdout test")];
    holdoutMarginal = inference_marginal_calibration(testData.Y, testPrediction, "Holdout test");
    holdoutJoint = inference_joint_calibration(testData, training.Fit.Parameters, "Holdout test");
    holdoutResiduals = inference_randomized_quantile_residual_outputs(testData.Y, testPrediction, cfg.ResidualSeed, "Holdout test");
    adequacy = inference_adequacy_summary(holdoutMarginal, holdoutJoint(:, {'Sample', 'Event', 'ObservedProbability', ...
                                                                            'PredictedProbability', 'Difference'}), holdoutResiduals.Summary);

    fprintf('Stage 3/4: assembling estimated-tau selection evidence.\n');
    orderTable = inference_order_table(S.CandidateComparison, F);
    stateTable = inference_state_table(record.State, D);
    specification = inference_specification_table(record, D, training.Fit, fullSample.Fit);
    sampleSummary = [inference_sample_summary(trainTable, "Original training"); inference_sample_summary(testTable, "Original holdout"); ...
                     inference_sample_summary(fullTable, "Complete sample")];
    continuousSummary = inference_continuous_summary(trainTable, testTable, fullTable, {'bmi', 'income', 'age', 'education'});
    categoricalSummary = inference_categorical_summary(trainTable, testTable, fullTable);

    fprintf('Stage 4/4: refitting matched BOMR/GJRM benchmark models.\n');
    [benchmark, benchmarkDetails] = inference_benchmark_models(trainTable, testTable, F, S, cfg, D, record);

    trainingDiagnostics = inference_diagnostics_table(training.Fit, 1, height(F.Data.TrainingTable));
    fullDiagnostics = inference_diagnostics_table(fullSample.Fit, 1, height(F.Data.FullTable));
    trainingPredictionTable = inference_prediction_table((1:height(testTable))', "Holdout test", testTable, testPrediction);
    fullPredictionTable = inference_prediction_table((1:height(fullTable))', [repmat("Original training", height(trainTable), 1); ...
                                                                              repmat("Original holdout", height(testTable), 1)], fullTable, fullPrediction);
    jointEvents = thetaEffects.JointEventEffects;
    conditionalEffects = thetaEffects.ConditionalEffects;

    summary = inference_summary_table(F, orderTable, benchmark, uncertaintyDiagnostics);
    protocol = cfg;
    protocol.Started = started;
    protocol.ScriptPath = scriptPath;
    protocol.ScriptSHA256 = inference_sha256_file(scriptPath);
    protocol.FinalTauSHA256 = inference_sha256_file(cfg.FinalTauFile);
    protocol.TauSelectionSHA256 = inference_sha256_file(cfg.TauSelectionFile);
    protocol.BOMRSHA256 = inference_sha256_file(fullfile(cfg.ClassDirectory, 'BOMR.m'));
    protocol.MATLABVersion = version;
    protocol.Computer = computer;

    R = struct;
    R.Status = "Complete";
    R.ReadyForPaper = true;
    R.Protocol = protocol;
    R.Summary = summary;
    R.Selection = struct('OrderTable', orderTable, 'FinalState', stateTable, 'Specification', specification, ...
                         'NestedTest', F.NestedTest, 'SourceCandidateComparison', S.CandidateComparison);
    R.Training = struct('Fit', training.Fit, 'HoldoutMeanLogScore', training.HoldoutMeanLogScore, ...
                        'Diagnostics', trainingDiagnostics, 'Performance', holdoutPerformance, 'Prediction', trainPrediction);
    R.Validation = struct('Performance', holdoutPerformance, 'MarginalCalibration', holdoutMarginal, ...
                          'JointCalibration', holdoutJoint, 'ResidualDiagnostics', holdoutResiduals, 'AdequacySummary', adequacy, ...
                          'Prediction', testPrediction, 'PredictionTable', trainingPredictionTable);
    R.FullSample = struct('Fit', fullSample.Fit, 'Diagnostics', fullDiagnostics, 'Prediction', fullPrediction, ...
                          'PredictionTable', fullPredictionTable, 'Coefficients', coefficients, 'MeanEffects', meanEffects, ...
                          'DispersionEffects', dispersionEffects, 'MarginalEffectsTable', marginalEffects, ...
                          'BlockTests', blockTests, 'Association', association, ...
                          'Conditionals', conditionals, 'ThetaEffects', thetaEffects, 'JointEvents', jointEvents, ...
                          'ConditionalEffects', conditionalEffects, 'UncertaintyDiagnostics', uncertaintyDiagnostics, ...
                          'CovarianceTable', covarianceTable, 'ParameterCorrelationTable', parameterCorrelation);
    R.Benchmark = struct('Comparison', benchmark, 'Details', benchmarkDetails);
    R.Data = struct('TrainingTable', trainTable, 'TestTable', testTable, 'FullTable', fullTable, ...
                    'CovariateDictionary', D, 'Scaling', F.Data.Scaling, 'Split', F.Data.Split, ...
                    'SampleSummary', sampleSummary, 'ContinuousSummary', continuousSummary, 'CategoricalSummary', categoricalSummary);
end

function T = inference_order_table(candidateComparison, F)
    assert(all(ismember({'K', 'WithinKFixedTauBICRank', 'EstimatedTau', 'EstimatedParameters', ...
                         'LogLikelihood', 'AIC', 'BIC', 'HoldoutMeanLogScore', 'Converged'}, ...
                        candidateComparison.Properties.VariableNames)), 'Tau-selection comparison is incomplete.');
    leaders = candidateComparison(candidateComparison.WithinKFixedTauBICRank == 1, :);
    [~, order] = sort(leaders.K);
    leaders = leaders(order, :);
    Specification = "BOMR-" + string(leaders.K);
    CandidateID = string(leaders.CandidateID);
    K = leaders.K;
    Parameters = leaders.EstimatedParameters;
    EstimatedTau = leaders.EstimatedTau;
    LogLikelihood = leaders.LogLikelihood;
    AIC = leaders.AIC;
    BIC = leaders.BIC;
    HoldoutMeanLogScore = leaders.HoldoutMeanLogScore;
    Converged = leaders.Converged;
    final = F.FinalTraining.Fit;
    Specification(end + 1, 1) = "Final BOMR-1";
    CandidateID(end + 1, 1) = string(F.WinnerRecord.CandidateID);
    K(end + 1, 1) = 1;
    Parameters(end + 1, 1) = final.NumParameters;
    EstimatedTau(end + 1, 1) = final.Parameters.Tau;
    LogLikelihood(end + 1, 1) = final.LogLikelihood;
    AIC(end + 1, 1) = final.AIC;
    BIC(end + 1, 1) = final.BIC;
    HoldoutMeanLogScore(end + 1, 1) = F.FinalTraining.HoldoutMeanLogScore;
    Converged(end + 1, 1) = final.Converged;
    DeltaAIC = AIC - min(AIC(Converged));
    DeltaBIC = BIC - min(BIC(Converged));
    Selected = false(size(K));
    Selected(end) = true;
    T = table(Specification, CandidateID, K, Parameters, EstimatedTau, LogLikelihood, AIC, BIC, DeltaAIC, DeltaBIC, ...
              HoldoutMeanLogScore, Converged, Selected);
end

function T = inference_specification_table(record, D, trainingFit, fullFit)
    Component = ["Responses"; "Margins"; "Mean predictors"; "Dispersion predictors"; "Association predictors"; ...
                 "Dependence order"; "Tau treatment"; "Training tau"; "Full-sample tau"];
    Specification = ["Doctor and non-doctor visit counts"; "NB2 / NB2"; inference_join_covariates(record.State.Mean, D); ...
                     inference_join_covariates(record.State.Dispersion, D); inference_join_covariates(record.State.Association, D); ...
                     "K=1"; "Estimated by maximum likelihood"; string(trainingFit.Parameters.Tau); string(fullFit.Parameters.Tau)];
    Details = ["Y1 and Y2"; "Variance mu + phi*mu^2"; "Outcome-specific coefficients; common retained blocks"; ...
               "Outcome-specific coefficients; common retained blocks"; "Four BOMR-1 channels; intercept only"; ...
               "Selected by training-sample BIC"; "Natural-scale tau=exp(log_tau)"; "Selection/evaluation fit"; "Paper coefficient fit"];
    T = table(Component, Specification, Details);
end

function T = inference_summary_table(F, orderTable, benchmark, uncertainty)
    fit = F.FinalTraining.Fit;
    full = F.FinalFullSample.Fit;
    Metric = ["Status"; "Final model"; "Training observations"; "Holdout observations"; "Full-sample observations"; ...
              "Training parameters"; "Training tau"; "Training log likelihood"; "Training AIC"; "Training BIC"; ...
              "Holdout mean log score"; "Full-sample parameters"; "Full-sample tau"; "Full-sample log likelihood"; ...
              "Full-sample AIC"; "Full-sample BIC"; "Dispersion BMI Wald p-value"; "Dispersion BMI LR p-value"; ...
              "Profile lower limit"; "Profile upper limit"; "Profile LR p-value for tau=1"; ...
              "Accepted uncertainty draws"; "Benchmark rows completed"];
    Value = ["Complete"; "BOMR-1 with estimated tau"; string(height(F.Data.TrainingTable)); string(height(F.Data.TestTable)); ...
             string(height(F.Data.FullTable)); string(fit.NumParameters); string(fit.Parameters.Tau); string(fit.LogLikelihood); ...
             string(fit.AIC); string(fit.BIC); string(F.FinalTraining.HoldoutMeanLogScore); string(full.NumParameters); ...
             string(full.Parameters.Tau); string(full.LogLikelihood); string(full.AIC); string(full.BIC); ...
             string(F.NestedTest.WaldPValue); string(F.NestedTest.LRPValue); string(F.TauProfile.Interval.Lower); ...
             string(F.TauProfile.Interval.Upper); string(F.TauProfile.Summary.ReferencePValue); ...
             string(uncertainty.AcceptedDraws); string(sum(benchmark.Completed))];
    T = table(Metric, Value);
    T.Properties.UserData = struct('FinalOrderRow', height(orderTable));
end

function [out, Diagnostics] = inference_add_summary_uncertainty(f, d, levels, out, cfg)
    requested = cfg.UncertaintyDraws;
    maxAttempts = max(ceil(1.25 * requested), requested + 20);
    m = 2 * numel(levels);
    names = {'IndependentMean', 'FullMean', 'IndependentPPositive', 'FullPPositive', ...
             'IndependentPAtLeast3', 'FullPAtLeast3'};
    C = (f.Covariance + f.Covariance') / 2;
    [L, flag] = chol(C, 'lower');
    assert(flag == 0 && all(isfinite(L), 'all') && f.Diagnostics.InferenceReliable, ...
           'Reliable positive-definite covariance is required for paper uncertainty.');
    oldRng = rng;
    guard = onCleanup(@()rng(oldRng));
    rng(cfg.UncertaintySeed, 'twister');
    vectors = f.ParameterVector + L * randn(numel(f.ParameterVector), maxAttempts);
    values = cell(maxAttempts, 1);
    valid = false(maxAttempts, 1);
    useParallel = inference_prepare_parallel(cfg);
    if useParallel
        parfor b = 1:maxAttempts
            try
                values{b} = inference_theta_effect_point_values(d, inference_parameters_from_vector(vectors(:, b), f.Parameters), levels);
                valid(b) = true;
            catch
            end
        end
    else
        for b = 1:maxAttempts
            try
                values{b} = inference_theta_effect_point_values(d, inference_parameters_from_vector(vectors(:, b), f.Parameters), levels);
                valid(b) = true;
            catch
            end
        end
    end
    acceptedIndex = find(valid, requested, 'first');
    accepted = numel(acceptedIndex);
    assert(accepted >= max(10, ceil(.9 * requested)), 'Only %d of %d uncertainty draws were valid.', accepted, requested);
    draws = struct;
    for j = 1:numel(names)
        draws.(names{j}) = nan(accepted, m);
    end
    draws.IndependentJoint = nan(accepted, 6);
    draws.FullJoint = nan(accepted, 6);
    for a = 1:accepted
        v = values{acceptedIndex(a)};
        for j = 1:numel(names)
            draws.(names{j})(a, :) = v.(names{j})';
        end
        draws.IndependentJoint(a, :) = v.IndependentJoint';
        draws.FullJoint(a, :) = v.FullJoint';
    end
    T = out.ConditionalEffects;
    [T.IndependentMeanCI95Low, T.IndependentMeanCI95High] = inference_interval_columns(draws.IndependentMean);
    [T.FullMeanCI95Low, T.FullMeanCI95High] = inference_interval_columns(draws.FullMean);
    [T.MeanEffectCI95Low, T.MeanEffectCI95High] = inference_interval_columns(draws.FullMean - draws.IndependentMean);
    [T.IndependentPPositiveCI95Low, T.IndependentPPositiveCI95High] = inference_interval_columns(draws.IndependentPPositive);
    [T.FullPPositiveCI95Low, T.FullPPositiveCI95High] = inference_interval_columns(draws.FullPPositive);
    [T.PositiveEffectCI95Low, T.PositiveEffectCI95High] = inference_interval_columns(draws.FullPPositive - draws.IndependentPPositive);
    [T.IndependentPAtLeast3CI95Low, T.IndependentPAtLeast3CI95High] = inference_interval_columns(draws.IndependentPAtLeast3);
    [T.FullPAtLeast3CI95Low, T.FullPAtLeast3CI95High] = inference_interval_columns(draws.FullPAtLeast3);
    [T.HighEffectCI95Low, T.HighEffectCI95High] = inference_interval_columns(draws.FullPAtLeast3 - draws.IndependentPAtLeast3);
    J = out.JointEventEffects;
    [J.IndependentProbabilityCI95Low, J.IndependentProbabilityCI95High] = inference_interval_columns(draws.IndependentJoint);
    [J.FullProbabilityCI95Low, J.FullProbabilityCI95High] = inference_interval_columns(draws.FullJoint);
    [J.ThetaEffectCI95Low, J.ThetaEffectCI95High] = inference_interval_columns(draws.FullJoint - draws.IndependentJoint);
    out.ConditionalEffects = T;
    out.JointEventEffects = J;
    out.UncertaintyDraws = draws;
    Method = "Asymptotic ML parameter simulation; paired contrasts preserve common parameter draws";
    RequestedDraws = requested;
    AcceptedDraws = accepted;
    RejectedDraws = maxAttempts - sum(valid);
    Seed = cfg.UncertaintySeed;
    ParallelUsed = useParallel;
    Diagnostics = table(Method, RequestedDraws, AcceptedDraws, RejectedDraws, Seed, ParallelUsed);
end

function out = inference_add_effect_tests(out)
    T = out.ConditionalEffects;
    D = out.UncertaintyDraws;
    T.MeanEffectPValue = inference_wald_p(T.MeanEffect, D.FullMean - D.IndependentMean);
    T.PositiveEffectPValue = inference_wald_p(T.PositiveEffect, D.FullPPositive - D.IndependentPPositive);
    T.HighEffectPValue = inference_wald_p(T.HighEffect, D.FullPAtLeast3 - D.IndependentPAtLeast3);
    J = out.JointEventEffects;
    J.PValue = inference_wald_p(J.ThetaEffect, D.FullJoint - D.IndependentJoint);
    out.ConditionalEffects = T;
    out.JointEventEffects = J;
end

function p = inference_wald_p(point, draws)
    se = std(draws, 0, 1)';
    z = point ./ se;
    p = erfc(abs(z) / sqrt(2));
    p(~isfinite(p)) = NaN;
end

function p = inference_parameters_from_vector(v, template)
    p = template;
    ix = 0;
    nb = numel(template.Beta);
    p.Beta = reshape(v(ix + (1:nb)), size(template.Beta));
    ix = ix + nb;
    nd = numel(template.Delta);
    p.Delta = reshape(v(ix + (1:nd)), size(template.Delta));
    ix = ix + nd;
    ng = numel(template.Gamma);
    p.Gamma = reshape(v(ix + (1:ng)), size(template.Gamma));
    ix = ix + ng;
    if isfield(template, 'Tau') && ix < numel(v)
        ix = ix + 1;
        p.Tau = exp(v(ix));
    end
    assert(ix == numel(v), 'Unexpected fitted-parameter layout.');
end

function used = inference_prepare_parallel(cfg)
    used = false;
    if ~cfg.UseParallel || license('test', 'Distrib_Computing_Toolbox') ~= 1
        return
    end
    try
        pool = gcp('nocreate');
        if isempty(pool)
            pool = parpool('Processes', cfg.NumWorkers);
        end
        addAttachedFiles(pool, {fullfile(cfg.ClassDirectory, 'BOMR.m'), which('empirical_search')});
        used = true;
    catch ME
        warning('BNRN:Section6Parallel', 'Parallel fallback: %s', ME.message);
    end
end

function T = inference_joint_calibration(data, parameters, sample)
    v = inference_theta_effect_point_values(data, parameters, (0:1)');
    Event = inference_joint_event_names();
    lo = [0 0; 1 1; 2 2; 3 3; 3 0; 0 3];
    hi = [0 0; Inf Inf; Inf Inf; Inf Inf; Inf 0; 0 Inf];
    n = size(data.Y, 1);
    ObservedProbability = zeros(6, 1);
    for j = 1:6
        ObservedProbability(j) = mean(inference_observed_event(data.Y, lo(j, :), hi(j, :)));
    end
    z = 1.95996398454005;
    den = 1 + z^2 / n;
    center = (ObservedProbability + z^2 / (2 * n)) / den;
    half = z * sqrt(ObservedProbability .* (1 - ObservedProbability) / n + z^2 / (4 * n^2)) / den;
    ObservedCI95Low = max(0, center - half);
    ObservedCI95High = min(1, center + half);
    PredictedProbability = v.FullJoint;
    IndependentProbability = v.IndependentJoint;
    Difference = PredictedProbability - ObservedProbability;
    IndependenceDifference = IndependentProbability - ObservedProbability;
    Sample = repmat(string(sample), 6, 1);
    T = table(Sample, Event, ObservedProbability, ObservedCI95Low, ObservedCI95High, PredictedProbability, ...
              IndependentProbability, Difference, IndependenceDifference);
end

function T = inference_prediction_table(index, sample, t, q)
    OriginalIndex = index(:);
    Sample = string(sample(:));
    if isscalar(Sample)
        Sample = repmat(Sample, height(t), 1);
    end
    DoctorVisits = t.dvisit;
    NonDoctorVisits = t.ndvisit;
    DoctorMean = q.Mu(:, 1);
    NonDoctorMean = q.Mu(:, 2);
    DoctorDispersion = q.Dispersion(:, 1);
    NonDoctorDispersion = q.Dispersion(:, 2);
    CountCorrelation = q.CountCorrelation;
    JointZeroProbability = q.JointZeroProbability;
    JointPositiveProbability = q.JointPositiveProbability;
    LogProbabilityObserved = q.LogPMF;
    MinimumCornerFactor = q.MinCornerFactor;
    T = table(OriginalIndex, Sample, DoctorVisits, NonDoctorVisits, DoctorMean, NonDoctorMean, DoctorDispersion, ...
              NonDoctorDispersion, CountCorrelation, JointZeroProbability, JointPositiveProbability, LogProbabilityObserved, MinimumCornerFactor);
end

function T = inference_marginal_effects_table(M, D)
    keys = ["BMI"; "Income"; "Age"; "Education"; "Ethnicity_Black"; "Ethnicity_NativeAmerican"; ...
            "Ethnicity_Other"; "Region_Midwest"; "Region_South"; "Region_West"; "Gender_Male"; ...
            "Hypertension"; "Hyperlipidemia"];
    Covariate = ["BMI"; "Income"; "Age"; "Education"; "Black"; "Native American"; "Other ethnicity"; ...
                 "Midwest"; "South"; "West"; "Male"; "Hypertension"; "Hyperlipidemia"];
    n = numel(keys);
    values = nan(n, 16);
    for i = 1:n
        for margin = 1:2
            r = M.Covariate == keys(i) & M.Equation == "Margin " + string(margin);
            if any(r)
                j = (margin - 1) * 4 + (1:4);
                values(i, j) = [M.RateRatio(r), M.RateRatioCI95Low(r), M.RateRatioCI95High(r), M.PValue(r)];
            end
            r = D.Covariate == keys(i) & D.Equation == "Margin " + string(margin);
            if any(r)
                j = 8 + (margin - 1) * 4 + (1:4);
                values(i, j) = [D.DispersionRatio(r), D.DispersionRatioCI95Low(r), D.DispersionRatioCI95High(r), D.PValue(r)];
            end
        end
    end
    T = array2table(values, 'VariableNames', {'DoctorMeanRatio', 'DoctorMeanCI95Low', 'DoctorMeanCI95High', 'DoctorMeanPValue', ...
                                              'NonDoctorMeanRatio', 'NonDoctorMeanCI95Low', 'NonDoctorMeanCI95High', 'NonDoctorMeanPValue', ...
                                              'DoctorDispersionRatio', 'DoctorDispersionCI95Low', 'DoctorDispersionCI95High', 'DoctorDispersionPValue', ...
                                              'NonDoctorDispersionRatio', 'NonDoctorDispersionCI95Low', 'NonDoctorDispersionCI95High', 'NonDoctorDispersionPValue'});
    T = addvars(T, Covariate, 'Before', 1);
end

function [T, details] = inference_benchmark_models(trainTable, testTable, F, ~, cfg, D, record)
    finalFit = F.FinalTraining.Fit;
    finalData = inference_make_design(testTable, record.State, D);
    finalPrediction = BOMR.evaluate(finalData, finalFit.Parameters);
    rows = cell(5, 1);
    predictions = cell(5, 1);
    diagnostics = cell(5, 1);
    rows{2} = inference_benchmark_row(1, "Final BOMR-1", "Selected BOMR", "NB2-NB2", ...
                                      finalFit.NumParameters, finalFit.LogLikelihood, finalFit.AIC, finalFit.BIC, ...
                                      mean(finalPrediction.LogPMF), finalFit.Parameters.Tau, "Estimated", true, "Final saved training fit");
    predictions{2} = finalPrediction.LogPMF;
    diagnostics{2} = finalFit.Diagnostics;

    marraRecord = record;
    marraRecord.CandidateID = "SECTION6_BOMR1_MARRA";
    marraRecord.NamedSpecification = "Marra-Radice covariate allocation";
    marraRecord.State.Mean = true(size(record.State.Mean));
    marraRecord.State.Dispersion = ismember(string(D.GroupNames), ...
                                            ["BMI", "Income", "Age", "Ethnicity", "Region", "Gender"]);
    marraRecord.State.Association = ismember(string(D.GroupNames), ["Income", "Region"]);
    if cfg.RunMode == "smoke"
        marraFit = [];
        marraAttempts = table;
        rows{3} = inference_benchmark_row(2, "BOMR-1", "Marra-Radice", "NB2-NB2", NaN, NaN, NaN, NaN, NaN, NaN, ...
                                          "Estimated", false, "Skipped in smoke mode; executed in the full run");
    else
        [marraFit, marraScore, marraAttempts] = inference_fit_bomr_marra(trainTable, testTable, marraRecord, D, finalFit.Parameters.Tau, cfg);
        rows{3} = inference_benchmark_row(2, "BOMR-1", "Marra-Radice", "NB2-NB2", marraFit.NumParameters, ...
                                          marraFit.LogLikelihood, marraFit.AIC, marraFit.BIC, marraScore, marraFit.Parameters.Tau, "Estimated", ...
                                          marraFit.Converged, "Re-estimated in this analysis");
        marraTest = inference_make_design(testTable, marraRecord.State, D);
        marraPrediction = BOMR.evaluate(marraTest, marraFit.Parameters);
        predictions{3} = marraPrediction.LogPMF;
        diagnostics{3} = marraFit.Diagnostics;
    end

    if cfg.RunGJRM && cfg.RunMode == "full"
        assert(isfile(cfg.Rscript), 'Rscript was not found: %s', cfg.Rscript);
        assert(isfolder(cfg.RLibrary), 'R library was not found: %s', cfg.RLibrary);
        % Keep the complete R-side audit trail (data passed to GJRM, fitted RDS
        % objects, predictions and convergence summaries) beside the definitive
        % outputs instead of deleting it as temporary state.
        work = fullfile(cfg.OutputDirectory, 'GJRM_Audit');
        if ~isfolder(work)
            mkdir(work);
        end
        trainPath = fullfile(work, 'train.csv');
        testPath = fullfile(work, 'test.csv');
        writetable(trainTable, trainPath);
        writetable(testTable, testPath);
        specs = ["published", "selected", "marra"];
        gjrm = cell(3, 1);
        for j = 1:3
            gjrm{j} = inference_run_gjrm(specs(j), trainPath, testPath, work, cfg);
        end
        rows{1} = inference_benchmark_row(0, "GJRM", "Published", "NBII-PIG", gjrm{1}.EDF, gjrm{1}.LogLikelihood, ...
                                          gjrm{1}.AIC, gjrm{1}.BIC, gjrm{1}.HoldoutMeanLogScore, NaN, "Not applicable", gjrm{1}.Converged, ...
                                          "Re-estimated published specification on the common split with audited NBII compatibility repair");
        rows{4} = inference_benchmark_row(3, "GJRM", "Selected BOMR", "NB2-NB2", gjrm{2}.EDF, gjrm{2}.LogLikelihood, ...
                                          gjrm{2}.AIC, gjrm{2}.BIC, gjrm{2}.HoldoutMeanLogScore, NaN, "Not applicable", gjrm{2}.Converged, ...
                                          "Re-estimated in this analysis");
        rows{5} = inference_benchmark_row(4, "GJRM", "Marra-Radice", "NB2-NB2", gjrm{3}.EDF, gjrm{3}.LogLikelihood, ...
                                          gjrm{3}.AIC, gjrm{3}.BIC, gjrm{3}.HoldoutMeanLogScore, NaN, "Not applicable", gjrm{3}.Converged, ...
                                          "Re-estimated in this analysis");
        predictions{1} = gjrm{1}.LogPMF;
        predictions{4} = gjrm{2}.LogPMF;
        predictions{5} = gjrm{3}.LogPMF;
        diagnostics{1} = gjrm{1}.Diagnostics;
        diagnostics{4} = gjrm{2}.Diagnostics;
        diagnostics{5} = gjrm{3}.Diagnostics;
    else
        rows{1} = inference_benchmark_row(0, "GJRM", "Published", "NBII-PIG", NaN, NaN, NaN, NaN, NaN, NaN, ...
                                          "Not applicable", false, "Skipped in smoke mode or by explicit environment override");
        rows{4} = inference_benchmark_row(3, "GJRM", "Selected BOMR", "NB2-NB2", NaN, NaN, NaN, NaN, NaN, NaN, ...
                                          "Not applicable", false, "Skipped in smoke mode or by explicit environment override");
        rows{5} = inference_benchmark_row(4, "GJRM", "Marra-Radice", "NB2-NB2", NaN, NaN, NaN, NaN, NaN, NaN, ...
                                          "Not applicable", false, "Skipped in smoke mode or by explicit environment override");
    end

    T = vertcat(rows{:});
    T = sortrows(T, 'ModelID');
    contrasts = inference_benchmark_contrasts(predictions, cfg);
    details = struct('BOMRMarraRecord', marraRecord, 'BOMRMarraFit', marraFit, 'BOMRMarraAttempts', marraAttempts, ...
                     'Predictions', {predictions}, 'Diagnostics', {diagnostics}, 'PairedContrasts', contrasts);
end

function row = inference_benchmark_row(id, model, covariates, margins, df, ll, aic, bic, score, tau, tauTreatment, completed, source)
    ModelID = id;
    Model = string(model);
    CovariateSpecification = string(covariates);
    Margins = string(margins);
    ModelDF = df;
    LogLikelihood = ll;
    AIC = aic;
    BIC = bic;
    HoldoutLogScore = score;
    EstimatedTau = tau;
    TauTreatment = string(tauTreatment);
    Completed = logical(completed);
    Source = string(source);
    row = table(ModelID, Model, CovariateSpecification, Margins, ModelDF, LogLikelihood, AIC, BIC, ...
                HoldoutLogScore, EstimatedTau, TauTreatment, Completed, Source);
end

function [fit, score, attempts] = inference_fit_bomr_marra(trainTable, testTable, record, D, tauStart, cfg)
    trainData = inference_make_design(trainTable, record.State, D);
    testData = inference_make_design(testTable, record.State, D);
    best = [];
    initial = [];
    rows = table;
    for a = 1:2
        timer = tic;
        errorMessage = "";
        model = [];
        try
            starts = cfg.NumStarts;
            if a > 1
                starts = cfg.RescueNumStarts;
            end
            args = {'K', 1, 'Thresholds', [], 'MarginFamily', {'NB2', 'NB2'}, 'VariancePower', [2 2], ...
                    'Tau', tauStart, 'EstimateTau', true, 'Model', 'BOMR', 'FitRestrictions', false, ...
                    'ComputeInference', false, 'NumStarts', starts, 'MaxIterations', a * cfg.MaxIterations, ...
                    'MaxFunctionEvaluations', a * cfg.MaxFunctionEvaluations, 'Display', 'off'};
            if ~isempty(initial)
                args = [args, {'InitialParameters', initial}];
            end
            model = BOMR(trainData, args{:});
            candidate = model.Fit.BOMR;
            if isempty(best) || candidate.LogLikelihood > best.LogLikelihood
                best = candidate;
            end
            initial = best.Parameters;
        catch ME
            errorMessage = string(ME.message);
        end
        Attempt = a;
        ElapsedSeconds = toc(timer);
        Converged = ~isempty(model) && model.Fit.BOMR.Converged;
        if isempty(model)
            LogLikelihood = NaN;
        else
            LogLikelihood = model.Fit.BOMR.LogLikelihood;
        end
        rows = [rows; table(Attempt, ElapsedSeconds, Converged, LogLikelihood, errorMessage)]; %#ok<AGROW>
        if ~isempty(best) && best.Converged
            break
        end
    end
    assert(~isempty(best) && best.Converged, 'BOMR-1 Marra-covariate benchmark failed.');
    fit = best;
    q = BOMR.evaluate(testData, fit.Parameters);
    score = mean(q.LogPMF);
    attempts = rows;
end

function out = inference_run_gjrm(spec, trainPath, testPath, work, cfg)
    rfile = cfg.RBackend;
    assert(isfile(rfile), 'Missing R benchmark backend: %s', rfile);
    pred = fullfile(work, 'pred_' + spec + '.csv');
    json = fullfile(work, 'summary_' + spec + '.json');
    rds = fullfile(work, 'model_' + spec + '.rds');
    old = getenv('R_LIBS_USER');
    guard = onCleanup(@()setenv('R_LIBS_USER', old));
    setenv('R_LIBS_USER', char(cfg.RLibrary));
    args = {char(cfg.Rscript), rfile, '--section6', char(spec), trainPath, testPath, pred, json, rds};
    quoted = cellfun(@(x)['"' strrep(char(x), '"', '\"') '"'], args, 'UniformOutput', false);
    [status, message] = system(strjoin(quoted, ' '));
    assert(status == 0 && isfile(json) && isfile(pred), 'GJRM %s fit failed: %s', spec, message);
    summary = jsondecode(fileread(json));
    prediction = readtable(pred, 'VariableNamingRule', 'preserve');
    assert(all(isfinite(prediction.LogPMF)) && height(prediction) > 0, 'GJRM %s predictions are invalid.', spec);
    assert(logical(summary.Converged), 'GJRM %s failed the penalized convergence audit: %s', ...
           spec, string(summary.Diagnostics.ConvergenceReport));
    out = summary;
    out.LogPMF = prediction.LogPMF;
    out.Predictions = prediction;
    out.BackendOutput = string(message);
end

function T = inference_benchmark_contrasts(predictions, cfg)
    Pair = ["Final BOMR-1 minus GJRM selected"; "BOMR-1 Marra minus GJRM Marra"];
    left = [2; 3];
    right = [4; 5];
    MeanDifference = nan(2, 1);
    StandardError = MeanDifference;
    NormalCI95Low = MeanDifference;
    NormalCI95High = MeanDifference;
    BootstrapCI95Low = MeanDifference;
    BootstrapCI95High = MeanDifference;
    old = rng;
    guard = onCleanup(@()rng(old));
    rng(cfg.Seed + 99, 'twister');
    for j = 1:2
        if isempty(predictions{left(j)}) || isempty(predictions{right(j)})
            continue
        end
        d = predictions{left(j)} - predictions{right(j)};
        MeanDifference(j) = mean(d);
        StandardError(j) = std(d) / sqrt(numel(d));
        NormalCI95Low(j) = MeanDifference(j) - 1.95996398454 * StandardError(j);
        NormalCI95High(j) = MeanDifference(j) + 1.95996398454 * StandardError(j);
        b = zeros(cfg.BootstrapDraws, 1);
        n = numel(d);
        for k = 1:cfg.BootstrapDraws
            b(k) = mean(d(randi(n, n, 1)));
        end
        q = prctile(b, [2.5 97.5]);
        BootstrapCI95Low(j) = q(1);
        BootstrapCI95High(j) = q(2);
    end
    T = table(Pair, MeanDifference, StandardError, NormalCI95Low, NormalCI95High, BootstrapCI95Low, BootstrapCI95High);
end

function inference_create_figures(R, conditionalFile, residualFile, calibrationFile)
    blue = [0.00 0.35 0.65];
    grey = [0.25 0.25 0.25];
    orange = [0.75 0.28 0.00];
    fontName = 'Times New Roman';
    fontSize = 11;
    T = R.FullSample.ConditionalEffects;
    directions = ["Doctor | non-doctor", "Non-doctor | doctor"];
    fullNames = ["FullMean", "FullPPositive", "FullPAtLeast3"];
    indNames = ["IndependentMean", "IndependentPPositive", "IndependentPAtLeast3"];
    lowNames = ["FullMeanCI95Low", "FullPPositiveCI95Low", "FullPAtLeast3CI95Low"];
    highNames = ["FullMeanCI95High", "FullPPositiveCI95High", "FullPAtLeast3CI95High"];
    ylabels = ["$E[Y_1\mid Y_2=y]$", "$P(Y_1>0\mid Y_2=y)$", "$P(Y_1\geq3\mid Y_2=y)$"; ...
               "$E[Y_2\mid Y_1=y]$", "$P(Y_2>0\mid Y_1=y)$", "$P(Y_2\geq3\mid Y_1=y)$"];
    fig = figure('Visible', 'off', 'Color', 'white', 'Units', 'pixels', 'Position', [50 50 1400 700]);
    cleanup = onCleanup(@()close(fig));
    layout = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
    for row = 1:2
        use = T.Direction == directions(row);
        x = T.ConditioningCount(use);
        for col = 1:3
            ax = nexttile(layout, (row - 1) * 3 + col);
            hold(ax, 'on');
            lo = T.(lowNames(col))(use);
            hi = T.(highNames(col))(use);
            full = T.(fullNames(col))(use);
            ind = T.(indNames(col))(use);
            fill(ax, [x; flipud(x)], [lo; flipud(hi)], blue, 'FaceAlpha', .14, 'EdgeColor', 'none');
            plot(ax, x, full, '-o', 'Color', blue, 'MarkerFaceColor', blue, 'MarkerSize', 3.5, 'LineWidth', 1.35);
            plot(ax, x, ind, '--', 'Color', grey, 'LineWidth', 1.2);
            grid(ax, 'on');
            box(ax, 'off');
            xlabel(ax, '$y$', 'Interpreter', 'latex');
            ylabel(ax, ylabels(row, col), 'Interpreter', 'latex');
            if col > 1
                ylim(ax, [0 1]);
            end
            if row == 1 && col == 1
                legend(ax, {"95% interval", "BOMR-1", "Conditional independence"}, ...
                       'Location', 'northwest', 'Box', 'off', 'FontSize', 9);
            end
        end
    end
    set(findall(fig, 'Type', 'axes'), 'FontName', fontName, 'FontSize', fontSize);
    drawnow;
    fprintf('    conditional PDF\n');
    exportgraphics(fig, conditionalFile, 'ContentType', 'vector', 'BackgroundColor', 'white', 'Padding', 'tight');
    clear cleanup;

    Q = R.Validation.ResidualDiagnostics.QQ;
    outcomes = ["Doctor", "Non-doctor"];
    fig = figure('Visible', 'off', 'Color', 'white', 'Units', 'pixels', 'Position', [50 50 900 450]);
    cleanup = onCleanup(@()close(fig));
    layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    for j = 1:2
        ax = nexttile(layout, j);
        use = Q.Outcome == outcomes(j);
        x = Q.TheoreticalQuantile(use);
        y = Q.ObservedQuantile(use);
        plot(ax, x, y, 'o', 'Color', blue, 'MarkerFaceColor', blue, 'MarkerSize', 2.8);
        hold(ax, 'on');
        limits = [min([x; y]), max([x; y])];
        plot(ax, limits, limits, '--', 'Color', grey, 'LineWidth', 1.1);
        xlim(ax, limits);
        ylim(ax, limits);
        axis(ax, 'square');
        grid(ax, 'on');
        box(ax, 'off');
        xlabel(ax, 'Theoretical normal quantile');
        ylabel(ax, 'Residual quantile');
        title(ax, outcomes(j), 'FontWeight', 'normal');
    end
    set(findall(fig, 'Type', 'axes'), 'FontName', fontName, 'FontSize', fontSize);
    drawnow;
    fprintf('    residual Q-Q PDF\n');
    exportgraphics(fig, residualFile, 'ContentType', 'vector', 'BackgroundColor', 'white', 'Padding', 'tight');
    clear cleanup;

    C = R.Validation.JointCalibration;
    n = height(C);
    y = (1:n)';
    fig = figure('Visible', 'off', 'Color', 'white', 'Units', 'pixels', 'Position', [50 50 1000 480]);
    cleanup = onCleanup(@()close(fig));
    ax = axes(fig);
    hold(ax, 'on');
    errorbar(ax, 100 * C.ObservedProbability, y, 100 * (C.ObservedProbability - C.ObservedCI95Low), ...
             100 * (C.ObservedCI95High - C.ObservedProbability), 'horizontal', 'o', 'Color', grey, ...
             'MarkerFaceColor', 'white', 'LineWidth', 1.0, 'CapSize', 4);
    plot(ax, 100 * C.PredictedProbability, y, 'd', 'Color', blue, 'MarkerFaceColor', blue, 'MarkerSize', 5);
    plot(ax, 100 * C.IndependentProbability, y, 's', 'Color', orange, 'MarkerFaceColor', orange, 'MarkerSize', 5);
    set(ax, 'YDir', 'reverse', 'YTick', y, 'YTickLabel', cellstr(C.Event), 'FontName', fontName, 'FontSize', fontSize);
    xlabel(ax, 'Holdout frequency / average predicted probability (%)');
    grid(ax, 'on');
    box(ax, 'off');
    legend(ax, {"Observed (95% interval)", "BOMR-1", "Conditional independence"}, 'Location', 'southeast', 'Box', 'off');
    drawnow;
    fprintf('    calibration PDF\n');
    exportgraphics(fig, calibrationFile, 'ContentType', 'vector', 'BackgroundColor', 'white', 'Padding', 'tight');
    clear cleanup;
end

function sheets = inference_export_workbook(R, file)
    if isfile(file)
        delete(file);
    end
    sheets = strings(0, 1);
    write('ReadMe', inference_readme_table());
    write('Summary', R.Summary);
    write('Protocol', inference_protocol_table(R.Protocol));
    write('Input_Hashes', inference_input_hashes(R.Protocol));
    write('Order_Selection', R.Selection.OrderTable);
    write('Nested_Test', R.Selection.NestedTest);
    write('Model_Specification', R.Selection.Specification);
    write('Final_State', R.Selection.FinalState);
    write('Benchmark_Comparison', R.Benchmark.Comparison);
    write('Benchmark_Contrasts', R.Benchmark.Details.PairedContrasts);
    write('BOMR_Marra_Attempts', R.Benchmark.Details.BOMRMarraAttempts);
    write('Sample_Summary', R.Data.SampleSummary);
    write('Scaling', R.Data.Scaling);
    write('Continuous_Stats', R.Data.ContinuousSummary);
    write('Categorical_Stats', R.Data.CategoricalSummary);
    write('Coefficients', R.FullSample.Coefficients);
    write('Mean_Effects', R.FullSample.MeanEffects);
    write('Dispersion_Effects', R.FullSample.DispersionEffects);
    write('Block_Tests', R.FullSample.BlockTests);
    write('Marginal_Effects', R.FullSample.MarginalEffectsTable);
    write('Gamma', R.FullSample.Association.GammaCoefficients);
    write('Theta', R.FullSample.Association.ThetaSummary);
    write('Feature_Correlation', R.FullSample.Association.FeatureCorrelationSummary);
    write('Count_Correlation', R.FullSample.Association.CountCorrelation);
    write('Association_Test', R.FullSample.Association.JointTest);
    write('Conditional', R.FullSample.Conditionals.ConditionalTable);
    write('Conditional_Effects', R.FullSample.ConditionalEffects);
    write('Joint_Events', R.FullSample.JointEvents);
    write('Uncertainty', R.FullSample.UncertaintyDiagnostics);
    write('Holdout_Performance', R.Validation.Performance);
    write('Holdout_MarginalCal', R.Validation.MarginalCalibration);
    write('Holdout_JointCal', R.Validation.JointCalibration);
    write('Adequacy_Summary', R.Validation.AdequacySummary);
    write('Holdout_RQR_Summary', R.Validation.ResidualDiagnostics.Summary);
    write('Holdout_RQR_QQ', R.Validation.ResidualDiagnostics.QQ);
    write('Holdout_RQR', R.Validation.ResidualDiagnostics.Residuals);
    write('Train_Diagnostics', R.Training.Diagnostics);
    write('Full_Diagnostics', R.FullSample.Diagnostics);
    write('Covariance', R.FullSample.CovarianceTable);
    write('Parameter_Correlation', R.FullSample.ParameterCorrelationTable);
    write('Holdout_Predictions', R.Validation.PredictionTable);
    write('Full_Predictions', R.FullSample.PredictionTable);
    write('Figure_Files', R.Figures);

    function write(sheet, T)
        assert(istable(T), 'Sheet %s did not receive a table.', sheet);
        fprintf('    %s\n', sheet);
        writetable(T, file, 'Sheet', sheet);
        sheets(end + 1, 1) = sheet;
    end

end

function T = inference_readme_table()
    Sheet = ["Summary"; "Order_Selection"; "Nested_Test"; "Model_Specification"; "Final_State"; ...
             "Benchmark_Comparison"; "Benchmark_Contrasts"; "Coefficients"; "Marginal_Effects"; "Mean_Effects"; "Dispersion_Effects"; ...
             "Block_Tests"; "Conditional_Effects"; "Joint_Events"; "Holdout_MarginalCal"; "Holdout_JointCal"; ...
             "Holdout_RQR_Summary"; "Figure_Files"];
    Description = ["Definitive headline results"; "Estimated-tau order leaders and final BMI-dispersion refinement"; ...
                   "Joint LR and Wald evidence for removing dispersion BMI"; "Frozen 45-parameter BOMR-1 specification"; ...
                   "Covariates retained in each model component"; "Re-estimated BOMR/GJRM comparison on the common split"; ...
                   "Paired holdout log-score contrasts"; "Full-sample estimates and inference"; ...
                   "Paper-ready combined mean and dispersion effects"; "Exponentiated mean effects"; ...
                   "Exponentiated NB2 dispersion effects"; "Joint Wald tests by covariate block"; ...
                   "Conditional summaries with paired uncertainty and tests"; "Joint-event probabilities with paired uncertainty and tests"; ...
                   "Holdout marginal calibration"; "Observed, BOMR-1 and independence joint calibration"; ...
                   "Randomized-quantile-residual diagnostics"; "Publication PDF locations and hashes"];
    T = table(Sheet, Description);
end

function T = inference_protocol_table(P)
    Key = ["Protocol version"; "Run mode"; "Parallel requested"; "Workers requested"; "GJRM requested"; ...
           "Uncertainty draws"; "Uncertainty seed"; "Residual seed"; "Bootstrap draws"; "Final BOMR input"; ...
           "Tau-selection input"; "Class directory"; "Rscript"; "R library"; "Started"; "Completed"; ...
           "Elapsed seconds"; "Script path"; "MATLAB version"; "Computer"];
    Value = [string(P.ProtocolVersion); string(P.RunMode); string(P.UseParallel); string(P.NumWorkers); string(P.RunGJRM); ...
             string(P.UncertaintyDraws); string(P.UncertaintySeed); string(P.ResidualSeed); string(P.BootstrapDraws); ...
             string(P.FinalTauFile); string(P.TauSelectionFile); string(P.ClassDirectory); string(P.Rscript); string(P.RLibrary); ...
             string(P.Started); string(P.Completed); string(P.ElapsedSeconds); string(P.ScriptPath); string(P.MATLABVersion); string(P.Computer)];
    T = table(Key, Value);
end

function T = inference_input_hashes(P)
    File = ["Definitive script"; "Final estimated-tau results"; "Estimated-tau selection results"; "BOMR class"];
    Path = [string(P.ScriptPath); string(P.FinalTauFile); string(P.TauSelectionFile); string(fullfile(P.ClassDirectory, 'BOMR.m'))];
    SHA256 = [string(P.ScriptSHA256); string(P.FinalTauSHA256); string(P.TauSelectionSHA256); string(P.BOMRSHA256)];
    T = table(File, Path, SHA256);
end

function inference_archive_existing(path)
    if ~isfile(path)
        return
    end
    [folder, name, ext] = fileparts(path);
    stamp = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    backup = fullfile(folder, [name '_backup_' stamp ext]);
    [ok, msg] = movefile(path, backup);
    assert(ok, 'Cannot archive %s: %s', path, msg);
end

function inference_delete_temporary(files)
    for j = 1:numel(files)
        if isfile(files{j})
            try
                delete(files{j});
            catch
            end
        end
    end
end

%% Correlations
function run_correlations(stageDirectory, sourceFile)

    fprintf('BOMR feature-correlation uncertainty analysis\n');

    %% Configuration and paths
    scriptPath = sourceFile;
    scriptDirectory = stageDirectory;

    runMode = lower(strtrim(string(getenv('BNRN_QCI_MODE'))));
    if strlength(runMode) == 0
        runMode = "full";
    end
    assert(ismember(runMode, ["full", "smoke"]), ...
           'BNRN_QCI_MODE must be either full or smoke.');

    cfg = struct;
    cfg.RunMode = runMode;
    cfg.Alpha = 0.05;
    cfg.StepScale = 1e-4;
    cfg.MaximumStepReductions = 8;
    cfg.UseParallel = runMode == "full";
    cfg.MaximumWorkers = 8;
    cfg.SmokeRows = 500;
    cfg.InputFile = fullfile(scriptDirectory, 'BNRN_Section6Final_AllResults.mat');
    cfg.OutputMatFile = fullfile(scriptDirectory, ...
                                 correlations_conditional_name(runMode == "smoke", 'corr_Q_CI_smoke.mat', 'corr_Q_CI.mat'));
    cfg.OutputExcelFile = fullfile(scriptDirectory, ...
                                   correlations_conditional_name(runMode == "smoke", 'corr_Q_CI_smoke.xlsx', 'corr_Q_CI.xlsx'));

    projectRoot = fileparts(fileparts(scriptDirectory));
    classDirectory = fullfile(projectRoot, 'Classes');
    if ~isfolder(classDirectory)
        classDirectory = fullfile(fileparts(scriptDirectory), 'Classes');
    end
    assert(isfolder(classDirectory), 'Cannot locate the Classes directory.');
    assert(isfile(fullfile(classDirectory, 'BOMR.m')), ...
           'Cannot locate BOMR.m in %s.', classDirectory);
    assert(isfile(cfg.InputFile), 'Missing definitive result file: %s', cfg.InputFile);
    addpath(classDirectory);

    %% Load and audit the definitive fit
    loaded = load(cfg.InputFile);
    assert(isfield(loaded, 'Section6Results'), ...
           'The input must contain Section6Results.');
    R = loaded.Section6Results;
    assert(isfield(R, 'ReadyForPaper') && R.ReadyForPaper, ...
           'The definitive Section 6 result is not marked ReadyForPaper.');

    fit = R.FullSample.Fit;
    assert(strcmpi(string(fit.Model), "BOMR") && fit.K == 1, ...
           'This script requires the definitive BOMR-1 fit.');
    assert(fit.Converged, 'The saved full-sample fit is not converged.');
    assert(isfield(fit.Diagnostics, 'InferenceReliable') && fit.Diagnostics.InferenceReliable, ...
           'The saved fit does not pass its inference audit.');
    assert(contains(lower(string(fit.CovarianceType)), "observed"), ...
           'Expected the observed-information covariance, found: %s', fit.CovarianceType);

    theta = double(fit.ParameterVector(:));
    V = double(fit.Covariance);
    assert(isequal(size(V), [numel(theta), numel(theta)]) && all(isfinite(V), 'all'), ...
           'The saved parameter covariance is missing or nonfinite.');
    V = (V + V') / 2;
    eigenvalues = eig(V);
    assert(min(eigenvalues) > -1e-8 * max(1, max(abs(eigenvalues))), ...
           'The saved covariance is materially indefinite.');
    if min(eigenvalues) < 0
        % Remove only floating-point negative eigenvalues; never repair a
        % materially indefinite covariance matrix.
        [U, L] = eig(V);
        L = diag(max(diag(L), 0));
        V = U * L * U';
        V = (V + V') / 2;
    end

    D = R.Data.CovariateDictionary;
    state = correlations_state_from_table(R.Selection.FinalState, D);
    analysisTable = R.Data.FullTable;
    if runMode == "smoke"
        analysisTable = analysisTable(1:min(cfg.SmokeRows, height(analysisTable)), :);
    end
    data = correlations_make_design(analysisTable, state, D);

    template = fit.Parameters;
    pointParameters = correlations_unpack_parameter_vector(theta, data, template);
    [pointSummary, pointByObservation] = correlations_correlation_summaries(data, pointParameters);
    channels = ["B-B"; "H1-B"; "B-H1"; "H1-H1"];

    savedQ = double(R.FullSample.Association.FeatureCorrelationSummary.Mean(:));
    savedCount = double(R.FullSample.Association.CountCorrelation.Mean);
    if runMode == "full"
        validationDifference = max(abs(pointSummary(1:4) - savedQ));
        countValidationDifference = abs(pointSummary(5) - savedCount);
        assert(validationDifference < 1e-9 && countValidationDifference < 1e-9, ...
               'Reconstructed summaries do not match the definitive saved results.');
    else
        validationDifference = NaN;
        countValidationDifference = NaN;
    end

    fprintf('Input audited: %d observations, %d parameters, covariance=%s\n', ...
            size(data.X, 1), numel(theta), fit.CovarianceType);

    %% Numerical delta-method Jacobian
    parameterSE = sqrt(max(diag(V), 0));
    baseStep = cfg.StepScale * max([ones(numel(theta), 1), abs(theta), parameterSE], [], 2);
    nSummary = numel(pointSummary);
    nParameter = numel(theta);
    gradient = zeros(nSummary, nParameter);
    gradientDiscrepancy = zeros(nParameter, 1);
    stepUsed = zeros(nParameter, 1);
    stepReductions = zeros(nParameter, 1);
    maximumStepReductions = cfg.MaximumStepReductions;

    useParallel = cfg.UseParallel && license('test', 'Distrib_Computing_Toolbox');
    if useParallel
        try
            pool = gcp('nocreate');
            if isempty(pool)
                available = max(1, feature('numcores'));
                pool = parpool('Processes', min(cfg.MaximumWorkers, available));
            end
            addAttachedFiles(pool, {which('BOMR'), which('empirical_search')});
        catch err
            warning('BOMR:SerialFallback', 'Parallel setup failed; using serial execution: %s', err.message);
            useParallel = false;
        end
    end
    if useParallel
        fprintf('Computing Jacobian with %d parallel workers\n', pool.NumWorkers);
        parfor j = 1:nParameter
            [gradient(:, j), gradientDiscrepancy(j), stepUsed(j), stepReductions(j)] = ...
                correlations_derivative_column(theta, j, baseStep(j), data, template, maximumStepReductions);
        end
    else
        fprintf('Computing Jacobian serially\n');
        for j = 1:nParameter
            [gradient(:, j), gradientDiscrepancy(j), stepUsed(j), stepReductions(j)] = ...
                correlations_derivative_column(theta, j, baseStep(j), data, template, maximumStepReductions);
        end
    end
    assert(all(isfinite(gradient), 'all'), 'The delta-method Jacobian is nonfinite.');

    summaryCovariance = gradient * V * gradient';
    summaryCovariance = (summaryCovariance + summaryCovariance') / 2;
    summaryVariance = diag(summaryCovariance);
    assert(all(summaryVariance >= -1e-10), ...
           'A propagated variance is materially negative.');
    summarySE = sqrt(max(summaryVariance, 0));

    %% Feature-correlation intervals and tests
    z95 = sqrt(2) * erfcinv(cfg.Alpha);
    zSimultaneous = sqrt(2) * erfcinv(cfg.Alpha / numel(channels));
    qEstimate = pointSummary(1:4);
    qSE = summarySE(1:4);
    qZ = qEstimate ./ qSE;
    qP = erfc(abs(qZ) / sqrt(2));
    qLow = qEstimate - z95 * qSE;
    qHigh = qEstimate + z95 * qSE;
    qSimLow = qEstimate - zSimultaneous * qSE;
    qSimHigh = qEstimate + zSimultaneous * qSE;

    % Bounded Fisher-z intervals are included as a sensitivity summary.
    fisherEstimate = atanh(max(min(qEstimate, 1 - eps), -1 + eps));
    fisherSE = qSE ./ max(1 - qEstimate.^2, eps);
    qFisherLow = tanh(fisherEstimate - z95 * fisherSE);
    qFisherHigh = tanh(fisherEstimate + z95 * fisherSE);

    qAcrossLow = prctile(pointByObservation(:, 1:4), 2.5, 1)';
    qAcrossHigh = prctile(pointByObservation(:, 1:4), 97.5, 1)';
    QSummary = table(channels, qEstimate, qSE, qLow, qHigh, qFisherLow, qFisherHigh, ...
                     qSimLow, qSimHigh, qZ, qP, qAcrossLow, qAcrossHigh, ...
                     'VariableNames', {'Channel', 'Estimate', 'StandardError', 'CI95Low', 'CI95High', ...
                                     'FisherCI95Low', 'FisherCI95High', 'SimultaneousCI95Low', 'SimultaneousCI95High', ...
                                     'Z', 'PValue', 'AcrossIndividualsP2_5', 'AcrossIndividualsP97_5'});

    %% All pairwise differences between feature correlations
    pairs = nchoosek(1:4, 2);
    nPair = size(pairs, 1);
    contrast = strings(nPair, 1);
    leftChannel = strings(nPair, 1);
    rightChannel = strings(nPair, 1);
    difference = zeros(nPair, 1);
    differenceSE = zeros(nPair, 1);
    differenceZ = zeros(nPair, 1);
    differenceP = zeros(nPair, 1);
    differenceLow = zeros(nPair, 1);
    differenceHigh = zeros(nPair, 1);
    simultaneousDifferenceLow = zeros(nPair, 1);
    simultaneousDifferenceHigh = zeros(nPair, 1);
    qCovariance = summaryCovariance(1:4, 1:4);
    zPairSimultaneous = sqrt(2) * erfcinv(cfg.Alpha / nPair);
    for j = 1:nPair
        a = zeros(4, 1);
        a(pairs(j, 1)) = 1;
        a(pairs(j, 2)) = -1;
        leftChannel(j) = channels(pairs(j, 1));
        rightChannel(j) = channels(pairs(j, 2));
        contrast(j) = leftChannel(j) + " minus " + rightChannel(j);
        difference(j) = a' * qEstimate;
        differenceSE(j) = sqrt(max(a' * qCovariance * a, 0));
        differenceZ(j) = difference(j) / differenceSE(j);
        differenceP(j) = erfc(abs(differenceZ(j)) / sqrt(2));
        differenceLow(j) = difference(j) - z95 * differenceSE(j);
        differenceHigh(j) = difference(j) + z95 * differenceSE(j);
        simultaneousDifferenceLow(j) = difference(j) - zPairSimultaneous * differenceSE(j);
        simultaneousDifferenceHigh(j) = difference(j) + zPairSimultaneous * differenceSE(j);
    end
    holmPValue = correlations_holm_adjust(differenceP);
    QDifferences = table(contrast, leftChannel, rightChannel, difference, differenceSE, ...
                         differenceLow, differenceHigh, simultaneousDifferenceLow, simultaneousDifferenceHigh, ...
                         differenceZ, differenceP, holmPValue, ...
                         'VariableNames', {'Contrast', 'LeftChannel', 'RightChannel', 'Difference', ...
                                         'StandardError', 'CI95Low', 'CI95High', 'SimultaneousCI95Low', ...
                                         'SimultaneousCI95High', 'Z', 'PValue', 'HolmPValue'});

    %% Mean fitted count-correlation interval
    countEstimate = pointSummary(5);
    countSE = summarySE(5);
    countZ = countEstimate / countSE;
    countP = erfc(abs(countZ) / sqrt(2));
    countLow = countEstimate - z95 * countSE;
    countHigh = countEstimate + z95 * countSE;
    countFisher = atanh(max(min(countEstimate, 1 - eps), -1 + eps));
    countFisherSE = countSE / max(1 - countEstimate^2, eps);
    countFisherLow = tanh(countFisher - z95 * countFisherSE);
    countFisherHigh = tanh(countFisher + z95 * countFisherSE);
    countAcrossLow = prctile(pointByObservation(:, 5), 2.5);
    countAcrossHigh = prctile(pointByObservation(:, 5), 97.5);
    CountCorrelationSummary = table(countEstimate, countSE, countLow, countHigh, ...
                                    countFisherLow, countFisherHigh, countZ, countP, countAcrossLow, countAcrossHigh, ...
                                    'VariableNames', {'Estimate', 'StandardError', 'CI95Low', 'CI95High', ...
                                                    'FisherCI95Low', 'FisherCI95High', 'Z', 'PValue', ...
                                                    'AcrossIndividualsP2_5', 'AcrossIndividualsP97_5'});

    %% Covariance, correlation, gradient, and diagnostics tables
    qCorrelation = correlations_covariance_to_correlation(qCovariance);
    safeNames = matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(cellstr(channels)));
    QCovarianceTable = array2table(qCovariance, 'VariableNames', safeNames);
    QCovarianceTable = addvars(QCovarianceTable, channels, 'Before', 1, 'NewVariableNames', 'Channel');
    QCorrelationTable = array2table(qCorrelation, 'VariableNames', safeNames);
    QCorrelationTable = addvars(QCorrelationTable, channels, 'Before', 1, 'NewVariableNames', 'Channel');

    parameterNames = string(fit.Coefficients.Parameter(:));
    assert(numel(parameterNames) == nParameter, 'Parameter labels do not match the covariance.');
    GradientTable = array2table(gradient', 'VariableNames', ...
                                {'Gradient_B_B', 'Gradient_H1_B', 'Gradient_B_H1', 'Gradient_H1_H1', 'Gradient_CountCorrelation'});
    GradientTable = addvars(GradientTable, parameterNames, parameterSE, stepUsed, stepReductions, ...
                            gradientDiscrepancy, 'Before', 1, 'NewVariableNames', ...
                            {'Parameter', 'ParameterSE', 'FiniteDifferenceStep', 'StepReductions', 'GradientDiscrepancy'});

    Metric = ["Run mode"; "Input observations"; "Parameters"; "Covariance type"; ...
              "Delta-method design"; "Finite-difference method"; "Base step scale"; ...
              "Maximum gradient discrepancy"; "Median gradient discrepancy"; ...
              "Minimum covariance eigenvalue"; "Point-estimate Q validation"; ...
              "Point-estimate count-correlation validation"; "Alpha"; ...
              "Individual simultaneous interval"; "Pairwise multiplicity adjustment"];
    Value = [string(runMode); string(size(data.X, 1)); string(nParameter); string(fit.CovarianceType); ...
             "Fixed empirical full-sample covariate distribution"; ...
             "Richardson-extrapolated central differences"; string(cfg.StepScale); ...
             string(max(gradientDiscrepancy)); string(median(gradientDiscrepancy)); ...
             string(min(eigenvalues)); string(validationDifference); ...
             string(countValidationDifference); string(cfg.Alpha); ...
             "Bonferroni across four Q channels"; ...
             "Holm p-values and Bonferroni intervals across six contrasts"];
    Diagnostics = table(Metric, Value);

    Item = ["Q_CI"; "Q_Differences"; "Q_Covariance"; "Q_Correlation"; ...
            "CountCorr_CI"; "Gradient"; "Gamma"; "Diagnostics"];
    Description = ["Pointwise and simultaneous delta-method intervals for mean fitted feature correlations"; ...
                   "All pairwise Q contrasts with pointwise and multiplicity-adjusted inference"; ...
                   "Delta-method covariance of the four mean feature correlations"; ...
                   "Delta-method correlation matrix of the four mean feature-correlation estimators"; ...
                   "Inference for the empirical-covariate mean fitted count correlation"; ...
                   "Numerical Jacobian and stability diagnostics by fitted parameter"; ...
                   "Saved association-predictor coefficients from the definitive fit"; ...
                   "Method, input, and numerical-audit information"];
    ReadMe = table(Item, Description);

    %% Save a complete reproducibility object
    CorrelationCIResults = struct;
    CorrelationCIResults.Status = "complete";
    CorrelationCIResults.Completed = datetime('now');
    CorrelationCIResults.InputFile = cfg.InputFile;
    CorrelationCIResults.OutputMatFile = cfg.OutputMatFile;
    CorrelationCIResults.OutputExcelFile = cfg.OutputExcelFile;
    CorrelationCIResults.Settings = cfg;
    CorrelationCIResults.Estimand = ...
        "Arithmetic mean of each fitted correlation over the empirical full-sample covariate distribution";
    CorrelationCIResults.Inference = ...
        "Delta method using the definitive full-sample observed-information covariance; conditional on the selected model";
    CorrelationCIResults.QSummary = QSummary;
    CorrelationCIResults.QDifferences = QDifferences;
    CorrelationCIResults.QCovariance = qCovariance;
    CorrelationCIResults.QCorrelation = qCorrelation;
    CorrelationCIResults.CountCorrelationSummary = CountCorrelationSummary;
    CorrelationCIResults.SummaryCovariance = summaryCovariance;
    CorrelationCIResults.Gradient = gradient;
    CorrelationCIResults.GradientTable = GradientTable;
    CorrelationCIResults.PointSummary = pointSummary;
    CorrelationCIResults.PointByObservation = pointByObservation;
    CorrelationCIResults.Diagnostics = Diagnostics;
    CorrelationCIResults.GammaCoefficients = R.FullSample.Association.GammaCoefficients;
    CorrelationCIResults.ParameterVector = theta;
    CorrelationCIResults.ParameterCovariance = V;

    save(cfg.OutputMatFile, 'CorrelationCIResults', '-v7.3');

    if isfile(cfg.OutputExcelFile)
        delete(cfg.OutputExcelFile);
    end
    writetable(ReadMe, cfg.OutputExcelFile, 'Sheet', 'ReadMe');
    writetable(QSummary, cfg.OutputExcelFile, 'Sheet', 'Q_CI');
    writetable(QDifferences, cfg.OutputExcelFile, 'Sheet', 'Q_Differences');
    writetable(QCovarianceTable, cfg.OutputExcelFile, 'Sheet', 'Q_Covariance');
    writetable(QCorrelationTable, cfg.OutputExcelFile, 'Sheet', 'Q_Correlation');
    writetable(CountCorrelationSummary, cfg.OutputExcelFile, 'Sheet', 'CountCorr_CI');
    writetable(GradientTable, cfg.OutputExcelFile, 'Sheet', 'Gradient');
    writetable(R.FullSample.Association.GammaCoefficients, cfg.OutputExcelFile, 'Sheet', 'Gamma');
    writetable(Diagnostics, cfg.OutputExcelFile, 'Sheet', 'Diagnostics');

    fprintf('\nCompleted successfully.\n');
    fprintf('MAT:   %s\n', cfg.OutputMatFile);
    fprintf('Excel: %s\n', cfg.OutputExcelFile);
    disp(QSummary(:, {'Channel', 'Estimate', 'StandardError', 'CI95Low', 'CI95High', 'PValue'}));
    fprintf('Key asymmetry contrast (H1-B minus B-H1):\n');
    disp(QDifferences(QDifferences.LeftChannel == "H1-B" & QDifferences.RightChannel == "B-H1", :));

    %% Local functions
end

function value = correlations_conditional_name(condition, trueValue, falseValue)
    if condition
        value = trueValue;
    else
        value = falseValue;
    end
end

function state = correlations_state_from_table(T, D)
    names = string(T.Covariate(:));
    expected = string(D.GroupNames(:));
    [present, location] = ismember(expected, names);
    assert(all(present), 'The selected-state table does not match the covariate dictionary.');
    state = struct('Mean', logical(T.Mean(location))', ...
                   'Dispersion', logical(T.Dispersion(location))', ...
                   'Association', logical(T.Association(location))');
end

function d = correlations_make_design(t, state, D)
    base = empirical_predictors(t);
    d = struct('Y', [t.dvisit, t.ndvisit], ...
               'X', base(:, correlations_selected_columns(state.Mean, D)), ...
               'W', base(:, correlations_selected_columns(state.Dispersion, D)), ...
               'Z', base(:, correlations_selected_columns(state.Association, D)));
end

function columns = correlations_selected_columns(mask, D)
    columns = 1;
    for g = find(mask)
        columns = [columns, D.GroupColumns{g}]; %#ok<AGROW>
    end
end

function p = correlations_unpack_parameter_vector(theta, d, template)
    theta = double(theta(:));
    nx = size(d.X, 2);
    nw = size(d.W, 2);
    nz = size(d.Z, 2);
    K = double(template.Specification.K);
    families = string(template.Specification.MarginFamily);

    p = template;
    p.Beta = reshape(theta(1:2 * nx), nx, 2);
    index = 2 * nx;
    p.Delta = zeros(nw, 2);
    for t = 1:2
        if families(t) ~= "Poisson"
            p.Delta(:, t) = theta(index + (1:nw));
            index = index + nw;
        end
    end

    nGamma = (K + 1)^2 * nz;
    p.Gamma = reshape(theta(index + (1:nGamma)), (K + 1)^2, nz);
    index = index + nGamma;

    remaining = numel(theta) - index;
    if remaining == 1
        p.Tau = exp(theta(index + 1));
        index = index + 1;
    elseif remaining ~= 0
        error('Unexpected parameter-vector length while reconstructing the model.');
    end
    assert(index == numel(theta), 'Parameter-vector reconstruction did not consume all entries.');
end

function [summary, byObservation] = correlations_correlation_summaries(data, parameters)
    q = BOMR.evaluate(data, parameters);
    n = size(data.X, 1);
    byObservation = zeros(n, 5);
    byObservation(:, 1) = reshape(q.FeatureCorrelation(1, 1, :), n, 1);
    byObservation(:, 2) = reshape(q.FeatureCorrelation(2, 1, :), n, 1);
    byObservation(:, 3) = reshape(q.FeatureCorrelation(1, 2, :), n, 1);
    byObservation(:, 4) = reshape(q.FeatureCorrelation(2, 2, :), n, 1);
    byObservation(:, 5) = q.CountCorrelation(:);
    assert(all(isfinite(byObservation), 'all'), 'A fitted correlation is nonfinite.');
    summary = mean(byObservation, 1)';
end

function [derivative, discrepancy, usedStep, reductions] = ...
    correlations_derivative_column(theta, j, initialStep, data, template, maximumReductions)
    lastError = "";
    for reductions = 0:maximumReductions
        usedStep = initialStep * 2^(-reductions);
        try
            coarsePlus = theta;
            coarsePlus(j) = coarsePlus(j) + usedStep;
            coarseMinus = theta;
            coarseMinus(j) = coarseMinus(j) - usedStep;
            finePlus = theta;
            finePlus(j) = finePlus(j) + usedStep / 2;
            fineMinus = theta;
            fineMinus(j) = fineMinus(j) - usedStep / 2;

            coarse = (correlations_evaluate_vector(coarsePlus, data, template) - ...
                      correlations_evaluate_vector(coarseMinus, data, template)) / (2 * usedStep);
            fine = (correlations_evaluate_vector(finePlus, data, template) - ...
                    correlations_evaluate_vector(fineMinus, data, template)) / usedStep;
            derivative = (4 * fine - coarse) / 3;
            discrepancy = max(abs(fine - coarse) ./ (1 + abs(derivative)));
            if all(isfinite(derivative)) && isfinite(discrepancy)
                return
            end
        catch ME
            lastError = string(ME.message);
        end
    end
    error('Finite difference failed for parameter %d after %d reductions: %s', ...
          j, maximumReductions, lastError);
end

function value = correlations_evaluate_vector(theta, data, template)
    parameters = correlations_unpack_parameter_vector(theta, data, template);
    value = correlations_correlation_summaries(data, parameters);
end

function adjusted = correlations_holm_adjust(p)
    p = p(:);
    m = numel(p);
    [ordered, order] = sort(p);
    candidate = (m - (1:m)' + 1) .* ordered;
    candidate = cummax(candidate);
    candidate = min(candidate, 1);
    adjusted = zeros(m, 1);
    adjusted(order) = candidate;
end

function R = correlations_covariance_to_correlation(V)
    s = sqrt(max(diag(V), 0));
    den = s * s';
    R = V ./ den;
    R(~isfinite(R)) = NaN;
    R(1:size(R, 1) + 1:end) = 1;
end

%% Benchmarks
function run_benchmarks(stageDirectory, sourceFile)
    scriptPath = sourceFile;
    assert(~isempty(scriptPath), 'Run this file as a saved MATLAB script.');
    outputDirectory = stageDirectory;
    fprintf('BNRN benchmark-table re-estimation\nOutput: %s\n', outputDirectory);

    sourceMat = fullfile(fileparts(outputDirectory), 'Tau', 'BNRN_Section6Final_AllResults.mat');
    sourceTrain = fullfile(outputDirectory, 'train_frozen.csv');
    sourceTest = fullfile(outputDirectory, 'test_frozen.csv');
    % Fresh runs use the split generated by the current empirical pipeline.
    auditDir = fullfile(fileparts(outputDirectory), 'Tau', 'GJRM_Audit');
    if isfile(fullfile(auditDir, 'train.csv'))
        sourceTrain = fullfile(auditDir, 'train.csv');
        sourceTest = fullfile(auditDir, 'test.csv');
    end
    rBackend = fullfile(outputDirectory, 'copula_benchmarks.R');
    [rscript, rLibrary] = configure_r(rBackend);

    assert(isfile(sourceMat), 'Missing definitive Section 6 input: %s', sourceMat);
    assert(isfile(sourceTrain) && isfile(sourceTest), 'Missing frozen split inputs.');
    assert(isfile(rBackend), 'Missing R backend: %s', rBackend);
    assert(isfile(rscript), 'Rscript not found: %s', rscript);
    assert(isfolder(rLibrary), 'R package library not found: %s', rLibrary);

    trainPath = fullfile(outputDirectory, 'train_frozen.csv');
    testPath = fullfile(outputDirectory, 'test_frozen.csv');
    if ~strcmp(sourceTrain, trainPath)
        copyfile(sourceTrain, trainPath, 'f');
    end
    if ~strcmp(sourceTest, testPath)
        copyfile(sourceTest, testPath, 'f');
    end
    trainTable = readtable(trainPath, 'VariableNamingRule', 'preserve');
    testTable = readtable(testPath, 'VariableNamingRule', 'preserve');
    assert(height(trainTable) == 7443 && height(testTable) == 3195, ...
           'The frozen split does not have the expected 7443/3195 observations.');

    specifications = ["selected", "marra"];
    summaries = cell(2, 1);
    predictions = cell(2, 1);
    backendOutput = strings(2, 1);
    oldLibrary = getenv('R_LIBS_USER');
    libraryGuard = onCleanup(@()setenv('R_LIBS_USER', oldLibrary));
    setenv('R_LIBS_USER', rLibrary);
    for j = 1:2
        spec = specifications(j);
        fprintf('\nRe-estimating GJRM %s specification (%d of 2) ...\n', spec, j);
        predPath = fullfile(outputDirectory, 'GJRM_' + specifications(j) + '_predictions.csv');
        jsonPath = fullfile(outputDirectory, 'GJRM_' + specifications(j) + '_summary.json');
        rdsPath = fullfile(outputDirectory, 'GJRM_' + specifications(j) + '_model.rds');
        args = {rscript, rBackend, char(spec), trainPath, testPath, predPath, jsonPath, rdsPath};
        quoted = cellfun(@benchmarks_quote_argument, args, 'UniformOutput', false);
        [status, message] = system(strjoin(quoted, ' '));
        backendOutput(j) = string(message);
        assert(status == 0 && isfile(predPath) && isfile(jsonPath) && isfile(rdsPath), ...
               'GJRM %s re-estimation failed:\n%s', spec, message);
        summaries{j} = jsondecode(fileread(jsonPath));
        predictions{j} = readtable(predPath, 'VariableNamingRule', 'preserve');
        assert(logical(summaries{j}.Converged), 'GJRM %s failed the strict audit.', spec);
        assert(height(predictions{j}) == height(testTable) && all(isfinite(predictions{j}.LogPMF)), ...
               'Invalid GJRM %s holdout predictions.', spec);
        fprintf('  logLik %.3f | EDF %.3f | AIC %.3f | BIC %.3f | score %.6f\n', ...
                summaries{j}.LogLikelihood, summaries{j}.EDF, summaries{j}.AIC, ...
                summaries{j}.BIC, summaries{j}.HoldoutMeanLogScore);
    end

    loaded = load(sourceMat, 'Section6Results');
    original = loaded.Section6Results;
    comparison = original.Benchmark.Comparison;
    for j = 1:2
        row = 3 + j;
        summary = summaries{j};
        comparison.ModelDF(row) = summary.EDF;
        comparison.LogLikelihood(row) = summary.LogLikelihood;
        comparison.AIC(row) = summary.AIC;
        comparison.BIC(row) = summary.BIC;
        comparison.HoldoutLogScore(row) = summary.HoldoutMeanLogScore;
        comparison.Completed(row) = summary.Converged;
        comparison.Source(row) = "Re-estimated on the frozen split with reconstructed and audited effective degrees of freedom";
    end

    savedPredictions = original.Benchmark.Details.Predictions;
    bomrSelected = savedPredictions{2};
    bomrMarra = savedPredictions{3};
    assert(numel(bomrSelected) == height(testTable) && numel(bomrMarra) == height(testTable), ...
           'Saved BOMR holdout predictions do not match the frozen test sample.');
    contrasts = benchmarks_paired_contrasts({bomrSelected, bomrMarra}, ...
                                            {predictions{1}.LogPMF, predictions{2}.LogPMF}, 2000, 20261110);

    auditSelected = benchmarks_audit_table(summaries{1});
    auditMarra = benchmarks_audit_table(summaries{2});
    edfAudit = [benchmarks_edf_table(summaries{1}); benchmarks_edf_table(summaries{2})];
    protocol = benchmarks_protocol_table(sourceMat, sourceTrain, sourceTest, rBackend, trainPath, testPath, rscript, rLibrary);

    BenchmarkResults = struct;
    BenchmarkResults.Status = "complete";
    BenchmarkResults.Created = datetime('now', 'TimeZone', 'local');
    BenchmarkResults.Comparison = comparison;
    BenchmarkResults.PairedContrasts = contrasts;
    BenchmarkResults.GJRM = struct('Selected', summaries{1}, 'MarraRadice', summaries{2});
    BenchmarkResults.Predictions = struct('GJRMSelected', predictions{1}, 'GJRMMarraRadice', predictions{2}, ...
                                          'BOMRSelectedLogPMF', bomrSelected, 'BOMRMarraRadiceLogPMF', bomrMarra);
    BenchmarkResults.Audit = struct('Selected', auditSelected, 'MarraRadice', auditMarra, 'EDF', edfAudit);
    BenchmarkResults.BackendOutput = backendOutput;
    BenchmarkResults.Protocol = protocol;

    matPath = fullfile(outputDirectory, 'BNRN_BenchmarkTable_AllResults.mat');
    xlsxPath = fullfile(outputDirectory, 'BNRN_BenchmarkTable_Tables.xlsx');
    save(matPath, 'BenchmarkResults', '-v7.3');
    if isfile(xlsxPath)
        delete(xlsxPath);
    end
    writetable(comparison, xlsxPath, 'Sheet', 'Benchmark_Comparison');
    writetable(contrasts, xlsxPath, 'Sheet', 'Paired_Contrasts');
    writetable(auditSelected, xlsxPath, 'Sheet', 'GJRM_Selected_Audit');
    writetable(auditMarra, xlsxPath, 'Sheet', 'GJRM_Marra_Audit');
    writetable(edfAudit, xlsxPath, 'Sheet', 'EDF_Audit');
    writetable(protocol, xlsxPath, 'Sheet', 'Protocol');

    check = load(matPath, 'BenchmarkResults');
    assert(check.BenchmarkResults.Status == "complete" && height(check.BenchmarkResults.Comparison) == 5, ...
           'MAT-file read-back validation failed.');
    assert(isequal(sheetnames(xlsxPath), ["Benchmark_Comparison"; "Paired_Contrasts"; ...
                                          "GJRM_Selected_Audit"; "GJRM_Marra_Audit"; "EDF_Audit"; "Protocol"]), ...
           'Excel workbook read-back validation failed.');
    assert(height(readtable(xlsxPath, 'Sheet', 'Benchmark_Comparison')) == 5, ...
           'Excel benchmark table is incomplete.');

    fprintf('\nCompleted and validated.\nMAT:   %s\nExcel: %s\n', matPath, xlsxPath);
    disp(comparison(:, {'ModelID', 'Model', 'CovariateSpecification', 'ModelDF', 'AIC', 'BIC', 'HoldoutLogScore'}));

end

function out = benchmarks_quote_argument(value)
    out = ['"' strrep(char(value), '"', '\"') '"'];
end

function T = benchmarks_paired_contrasts(bomr, gjrm, B, seed)
    Pair = ["Final BOMR-1 minus GJRM selected"; "BOMR-1 Marra-Radice minus GJRM Marra-Radice"];
    MeanDifference = nan(2, 1);
    StandardError = nan(2, 1);
    NormalCI95Low = nan(2, 1);
    NormalCI95High = nan(2, 1);
    BootstrapCI95Low = nan(2, 1);
    BootstrapCI95High = nan(2, 1);
    PValue = nan(2, 1);
    old = rng;
    guard = onCleanup(@()rng(old));
    rng(seed, 'twister');
    for j = 1:2
        d = bomr{j}(:) - gjrm{j}(:);
        n = numel(d);
        MeanDifference(j) = mean(d);
        StandardError(j) = std(d) / sqrt(n);
        z = MeanDifference(j) / StandardError(j);
        PValue(j) = erfc(abs(z) / sqrt(2));
        NormalCI95Low(j) = MeanDifference(j) - 1.95996398454 * StandardError(j);
        NormalCI95High(j) = MeanDifference(j) + 1.95996398454 * StandardError(j);
        bootstrap = zeros(B, 1);
        for b = 1:B
            bootstrap(b) = mean(d(randi(n, n, 1)));
        end
        q = prctile(bootstrap, [2.5 97.5]);
        BootstrapCI95Low(j) = q(1);
        BootstrapCI95High(j) = q(2);
    end
    T = table(Pair, MeanDifference, StandardError, NormalCI95Low, NormalCI95High, ...
              BootstrapCI95Low, BootstrapCI95High, PValue);
end

function T = benchmarks_audit_table(s)
    Specification = string(s.Specification);
    Converged = logical(s.Converged);
    NTrain = s.NTrain;
    NTest = s.NTest;
    LogLikelihood = s.LogLikelihood;
    EDF = s.EDF;
    AIC = s.AIC;
    BIC = s.BIC;
    HoldoutMeanLogScore = s.HoldoutMeanLogScore;
    ElapsedSeconds = s.Seconds;
    TrustRegionConverged = logical(s.Diagnostics.TrustRegionConverged);
    SmoothingConverged = logical(s.Diagnostics.SmoothingConverged);
    MaxAbsGradient = s.Diagnostics.MaxAbsGradient;
    MeanScoreInfinityNorm = s.Diagnostics.MeanScoreInfinityNorm;
    CurvatureScaledScore = s.Diagnostics.CurvatureScaledScore;
    MinHessianEigenvalue = s.Diagnostics.MinHessianEigenvalue;
    NewtonDecrement = s.Diagnostics.NewtonDecrement;
    HessianPositiveDefinite = logical(s.Diagnostics.HessianPositiveDefinite);
    AllProbabilitiesFinitePositive = logical(s.Diagnostics.AllProbabilitiesFinitePositive);
    GJRMVersion = string(s.GJRMVersion);
    GamlssDistVersion = string(s.GamlssDistVersion);
    T = table(Specification, Converged, NTrain, NTest, LogLikelihood, EDF, AIC, BIC, HoldoutMeanLogScore, ...
              ElapsedSeconds, TrustRegionConverged, SmoothingConverged, MaxAbsGradient, MeanScoreInfinityNorm, ...
              CurvatureScaledScore, MinHessianEigenvalue, NewtonDecrement, HessianPositiveDefinite, ...
              AllProbabilitiesFinitePositive, GJRMVersion, GamlssDistVersion);
end

function T = benchmarks_edf_table(s)
    Specification = string(s.Specification);
    RawCoefficientCount = s.EDFAudit.RawCoefficientCount;
    ReportedTEDF = s.EDFAudit.ReportedTEDF;
    ParametricDFTotal = s.EDFAudit.ParametricDFTotal;
    SmoothEDFTotal = s.EDFAudit.SmoothEDFTotal;
    ReconstructedEDF = s.EDFAudit.ReconstructedEDF;
    ReportedEDFConsistent = logical(s.EDFAudit.ReportedEDFConsistent);
    EDFSource = string(s.EDFAudit.EDFSource);
    NumberSmoothingParameters = s.EDFAudit.NumberSmoothingParameters;
    p = reshape(s.EDFAudit.ParametricDFByEquation, 1, []);
    q = reshape(s.EDFAudit.SmoothEDFByEquation, 1, []);
    T = table(Specification, RawCoefficientCount, ReportedTEDF, ParametricDFTotal, SmoothEDFTotal, ...
              ReconstructedEDF, ReportedEDFConsistent, NumberSmoothingParameters, EDFSource, ...
              p(1), p(2), p(3), p(4), p(5), q(1), q(2), q(3), q(4), q(5), ...
              'VariableNames', {'Specification', 'RawCoefficientCount', 'ReportedTEDF', 'ParametricDFTotal', ...
                              'SmoothEDFTotal', 'ReconstructedEDF', 'ReportedEDFConsistent', 'NumberSmoothingParameters', ...
                              'EDFSource', 'ParametricDFEquation1', 'ParametricDFEquation2', 'ParametricDFEquation3', ...
                              'ParametricDFEquation4', 'ParametricDFEquation5', 'SmoothEDFEquation1', 'SmoothEDFEquation2', ...
                              'SmoothEDFEquation3', 'SmoothEDFEquation4', 'SmoothEDFEquation5'});
end

function T = benchmarks_protocol_table(sourceMat, sourceTrain, sourceTest, rBackend, trainPath, testPath, rscript, rLibrary)
    Item = ["Analysis"; "Source benchmark MAT"; "Frozen training source"; "Frozen test source"; ...
            "Local frozen training copy"; "Local frozen test copy"; "R backend"; "Rscript"; "R library"; ...
            "Training observations"; "Test observations"; "Bootstrap draws"; "Bootstrap seed"; "Created"];
    Value = ["Matched GJRM benchmark-only re-estimation"; string(sourceMat); string(sourceTrain); string(sourceTest); ...
             string(trainPath); string(testPath); string(rBackend); string(rscript); string(rLibrary); "7443"; "3195"; ...
             "2000"; "20261110"; string(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss Z'))];
    T = table(Item, Value);
end

function cols = shared_selected_columns(mask, D)
    cols = 1;
    for g = find(mask)
        cols = [cols, D.GroupColumns{g}];
    end %#ok<AGROW>
end

function p = shared_variance_power(record)
    p = [2 2];
    if isfield(record.Parameters, 'Specification') && ...
            isfield(record.Parameters.Specification, 'VariancePower')
        p = record.Parameters.Specification.VariancePower;
    end
end

function d = shared_make_design(t, state, D)
    if isempty(t)
        d = [];
        return
    end
    base = empirical_predictors(t);
    d = struct('Y', [t.dvisit, t.ndvisit], ...
               'X', base(:, shared_selected_columns(state.Mean, D)), ...
               'W', base(:, shared_selected_columns(state.Dispersion, D)), ...
               'Z', base(:, shared_selected_columns(state.Association, D)));
end

function n = shared_worker_count(pool, useParallel)
    if useParallel
        n = pool.NumWorkers;
    else
        n = 0;
    end
end

function T = shared_summary_columns(Channel, X)
    T = table(Channel, mean(X, 1)', prctile(X, 2.5, 1)', median(X, 1)', ...
              prctile(X, 97.5, 1)', min(X, [], 1)', max(X, [], 1)', ...
              'VariableNames', {'Channel', 'Mean', 'P2_5', 'Median', 'P97_5', 'Minimum', 'Maximum'});
end

function X = empirical_predictors(t)
    X = [ones(height(t), 1), t.bmi, t.income, t.age, t.education, ...
         double(t.ethnicity == 2), double(t.ethnicity == 3), double(t.ethnicity == 4), ...
         double(t.region == 2), double(t.region == 3), double(t.region == 4), ...
         t.gender, t.hypertension, t.hyperlipidemia];
end

function [executable, libraryPath] = configure_r(backend)
    % Locate R and check the packages used by the copula benchmarks.
    assert(isfile(backend), 'Missing R backend: %s', backend);
    executable = getenv('BNRN_SECTION6_RSCRIPT');
    if isempty(executable)
        candidates = {};
        if ~isempty(getenv('R_HOME'))
            candidates{end + 1} = fullfile(getenv('R_HOME'), 'bin', 'Rscript');
            candidates{end + 1} = fullfile(getenv('R_HOME'), 'bin', 'Rscript.exe');
        end
        if ispc
            [status, result] = system('where Rscript');
            d = dir(fullfile(getenv('ProgramFiles'), 'R', 'R-*'));
            for j = numel(d):-1:1
                candidates{end + 1} = fullfile(d(j).folder, d(j).name, 'bin', 'Rscript.exe');
            end
        else
            [status, result] = system('command -v Rscript');
        end
        if status == 0
            candidates = [cellstr(splitlines(strtrim(string(result)))); candidates(:)];
        end
        reference = find(contains(string(candidates), 'R-4.5.2'), 1);
        if ~isempty(reference)
            candidates = [candidates(reference); candidates(:)];
        end
        for j = 1:numel(candidates)
            if isfile(candidates{j})
                executable = char(candidates{j});
                break
            end
        end
    end
    assert(isfile(executable), 'Install R and set BNRN_SECTION6_RSCRIPT to the full Rscript executable path.');
    libraryPath = getenv('BNRN_SECTION6_RLIB');
    if isempty(libraryPath)
        [status, result] = system(sprintf('"%s" "%s" --probe', executable, backend));
        assert(status == 0, 'Cannot query R libraries: %s', result);
        found = regexp(result, 'BOMR_LIB=([^\r\n]+)', 'tokens', 'once');
        assert(~isempty(found), 'Cannot parse R library path: %s', result);
        libraryPath = strtrim(found{1});
        rv = regexp(result, 'BOMR_VERSION=([0-9.]+)', 'tokens', 'once');
        if ~isempty(rv) && ispc
            candidate = fullfile(getenv('USERPROFILE'), 'R', 'win-library', rv{1});
            if isfolder(fullfile(candidate, 'GJRM'))
                libraryPath = candidate;
            end
        end
    end
    assert(isfolder(libraryPath), 'Set BNRN_SECTION6_RLIB to an existing R package library.');
    setenv('BNRN_SECTION6_RSCRIPT', executable);
    setenv('BNRN_SECTION6_RLIB', libraryPath);
    old = getenv('R_LIBS_USER');
    guard = onCleanup(@()setenv('R_LIBS_USER', old));
    setenv('R_LIBS_USER', libraryPath);
    [status, result] = system(sprintf('"%s" "%s" --check', executable, backend));
    assert(status == 0, 'R dependency check failed:\n%s', result);
    fprintf('%s', result);
end
