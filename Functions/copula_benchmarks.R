args <- commandArgs(trailingOnly = TRUE)
# Setup modes share this backend with the actual GJRM benchmark estimation.
if (identical(args, "--probe")) {
  cat('BOMR_LIB=',.libPaths()[1],'\n',sep='')
  cat('BOMR_VERSION=',R.version$major,'.',strsplit(R.version$minor,'[.]')[[1]][1],'\n',sep='')
  quit(status = 0L)
}
if (identical(args, "--check")) {
  required <- c('GJRM','gamlss.dist','jsonlite')
  missing <- required[!vapply(required, requireNamespace, logical(1), quietly=TRUE)]
  if(length(missing)) stop('Install missing packages in this R library: ',paste(missing,collapse=', '))
  cat(R.version.string,'\n')
  for(p in required) cat(p,as.character(packageVersion(p)),'\n')
  cat('Reference archive versions: GJRM 0.2.6.8; gamlss.dist 6.1.11.\n')
  quit(status = 0L)
}
# Section 6 uses the original benchmark seed and convergence/EDF audit.
# Keeping that protocol explicit preserves the archived published comparison.
run_section6 <- function(args) {
    if (length(args) != 6L) 
        stop("spec train test pred json rds required")
    spec <- args[1]
    trainPath <- args[2]
    testPath <- args[3]
    predPath <- args[4]
    jsonPath <- args[5]
    rdsPath <- args[6]
    suppressPackageStartupMessages(library(GJRM))
    suppressPackageStartupMessages(library(jsonlite))
    repair_nbii <- function() {
        ns <- asNamespace("gamlss.dist")
        bad <- abs(get("pNBII", ns)(0, mu = 2, sigma = 0.5) - get("dNBII", ns)(0, mu = 2, sigma = 0.5)) > 
            1e-10
        if (!bad) 
            return(list(Applied = FALSE, PackageVersion = as.character(packageVersion("gamlss.dist"))))
        version <- as.character(packageVersion("gamlss.dist"))
        if (version != "6.1.11") 
            stop(paste("Unknown NBII density/CDF inconsistency in gamlss.dist", version))
        cdf <- function(q, mu = 1, sigma = 1, lower.tail = TRUE, log.p = FALSE) {
            if (any(mu <= 0) || any(sigma <= 0)) 
                stop("mu and sigma must be positive")
            n <- max(length(q), length(mu), length(sigma))
            q <- rep_len(q, n)
            mu <- rep_len(mu, n)
            sigma <- rep_len(sigma, n)
            z <- pnbinom(q, size = mu/sigma, mu = mu, lower.tail = lower.tail, log.p = log.p)
            near <- sigma <= 1e-04
            z[near] <- ppois(q[near], lambda = mu[near], lower.tail = lower.tail, log.p = log.p)
            z
        }
        density <- function(x, mu = 1, sigma = 1, log = FALSE) {
            if (any(mu <= 0) || any(sigma <= 0)) 
                stop("mu and sigma must be positive")
            n <- max(length(x), length(mu), length(sigma))
            x <- rep_len(x, n)
            mu <- rep_len(mu, n)
            sigma <- rep_len(sigma, n)
            z <- dnbinom(x, size = mu/sigma, mu = mu, log = log)
            near <- sigma <= 1e-04
            z[near] <- dpois(x[near], lambda = mu[near], log = log)
            z
        }
        for (env in list(ns, parent.env(asNamespace("GJRM")))) {
            for (nm in c("pNBII", "dNBII")) if (exists(nm, env, inherits = FALSE)) {
                locked <- bindingIsLocked(nm, env)
                if (locked) 
                  unlockBinding(nm, env)
                assign(nm, if (nm == "pNBII") 
                  cdf
                else density, env)
                if (locked) 
                  lockBinding(nm, env)
            }
        }
        stopifnot(abs(get("pNBII", asNamespace("GJRM"))(0, mu = 2, sigma = 0.5) - get("dNBII", asNamespace("GJRM"))(0, 
            mu = 2, sigma = 0.5)) < 1e-12)
        list(Applied = TRUE, PackageVersion = version, Repair = "NBII CDF threshold direction and vectorized density/CDF handling")
    }
    repair <- repair_nbii()
    prep <- function(d) {
        d$ethnicity <- factor(as.character(d$ethnicity), levels = as.character(1:4))
        d$region <- factor(as.character(d$region), levels = as.character(1:4))
        d
    }
    tr <- prep(read.csv(trainPath, check.names = FALSE))
    te <- prep(read.csv(testPath, check.names = FALSE))
    if (spec == "selected") {
        meanrhs <- "bmi + age + education + ethnicity + region + gender + hypertension + hyperlipidemia"
        disprhs <- "income + age + education + gender + hypertension + hyperlipidemia"
        fl <- list(as.formula(paste("dvisit ~", meanrhs)), as.formula(paste("ndvisit ~", meanrhs)), as.formula(paste("~", 
            disprhs)), as.formula(paste("~", disprhs)), ~1)
        margins <- c("NBI", "NBI")
    }
    else {
        fl <- list(dvisit ~ s(bmi) + s(income) + s(age) + education + ethnicity + region + gender + hypertension + 
            hyperlipidemia, ndvisit ~ s(bmi) + income + age + education + ethnicity + region + gender + 
            hypertension + hyperlipidemia, ~bmi + s(income) + ethnicity + region, ~s(age) + ethnicity + 
            region + gender, ~income + region)
        if (spec == "published") 
            margins <- c("NBII", "PIG")
        else margins <- c("NBI", "NBI")
    }
    set.seed(20260927)
    t0 <- proc.time()[3]
    fit <- gjrm(fl, margins = margins, copula = "N", data = tr, model = "B", uni.fit = TRUE)
    elapsed <- unname(proc.time()[3] - t0)
    saveRDS(fit, rdsPath)
    eta <- lapply(1:5, function(eq) as.numeric(predict(fit, eq = eq, newdata = te, type = "link")))
    joint <- vapply(seq_len(nrow(te)), function(i) {
        q <- copula.prob(fit, y1 = te$dvisit[i], y2 = te$ndvisit[i], newdata = te[i, , drop = FALSE], 
            joint = TRUE, intervals = FALSE)
        if (is.list(q)) {
            if (!is.null(q$prob)) 
                q <- q$prob
            else if (!is.null(q$p12)) 
                q <- q$p12
            else q <- q[[1]]
        }
        as.numeric(q)[1]
    }, numeric(1))
    write.csv(data.frame(LogPMF = log(joint), JointPMF = joint, Eta1 = eta[[1]], Eta2 = eta[[2]], Eta3 = eta[[3]], 
        Eta4 = eta[[4]], Eta5 = eta[[5]]), predPath, row.names = FALSE)
    b <- coef(fit)
    edf <- as.numeric(fit$t.edf)
    if (!is.finite(edf) || edf <= 0) 
        edf <- length(b)
    ll <- as.numeric(logLik(fit))
    aic <- -2 * ll + 2 * edf
    bic <- -2 * ll + log(nrow(tr)) * edf
    gradient <- tryCatch(as.numeric(fit$fit$gradient), error = function(e) numeric(0))
    hessian <- tryCatch((fit$fit$hessian + t(fit$fit$hessian))/2, error = function(e) matrix(NA_real_, 
        1, 1))
    maxg <- if (length(gradient)) 
        max(abs(gradient))
    else Inf
    meanScore <- maxg/nrow(tr)
    ev <- tryCatch(eigen(hessian, symmetric = TRUE, only.values = TRUE)$values, error = function(e) NA_real_)
    minev <- suppressWarnings(min(ev, na.rm = TRUE))
    if (!is.finite(minev)) 
        minev <- -Inf
    pd <- is.finite(minev) && minev > 0
    curvatureScore <- if (pd) 
        tryCatch(max(abs(gradient)/sqrt(diag(hessian))), error = function(e) Inf)
    else Inf
    decrement <- if (pd) 
        tryCatch(sqrt(max(0, as.numeric(crossprod(gradient, solve(hessian, gradient))))), error = function(e) Inf)
    else Inf
    trustConverged <- isTRUE(fit$fit$converged)
    smoothingConverged <- isTRUE(fit$conv.sp)
    cr <- paste(capture.output(conv.check(fit)), collapse = "\n")
    converged <- is.finite(ll) && all(is.finite(joint)) && all(joint > 0) && all(joint <= 1) && trustConverged && 
        smoothingConverged && pd && is.finite(curvatureScore) && curvatureScore < 1e-04 && is.finite(decrement) && 
        decrement < 1e-04
    z <- list(Specification = spec, Margins = margins, NTrain = nrow(tr), NTest = nrow(te), LogLikelihood = ll, 
        EDF = edf, AIC = aic, BIC = bic, HoldoutMeanLogScore = mean(log(joint)), Seconds = elapsed, Converged = converged, 
        GJRMVersion = as.character(packageVersion("GJRM")), GamlssDistVersion = as.character(packageVersion("gamlss.dist")), 
        DependencyRepair = repair, Formulas = vapply(fl, function(x) paste(deparse(x), collapse = " "), 
            character(1)), Diagnostics = list(TrustConverged = trustConverged, SmoothingConverged = smoothingConverged, 
            MaxAbsGradient = maxg, MeanScoreInfinityNorm = meanScore, CurvatureScaledScore = curvatureScore, 
            MinHessianEigenvalue = minev, NewtonDecrement = decrement, HessianPositiveDefinite = pd, 
            ConvergenceReport = cr))
    writeLines(toJSON(z, auto_unbox = TRUE, null = "null", digits = 16, pretty = TRUE), jsonPath)
    if (!converged) 
        quit(status = 2L)
}

if (length(args) > 0L && identical(args[[1L]], "--section6")) {
  run_section6(args[-1L])
  quit(status = 0L)
}

if (length(args) != 6L) stop("Usage: specification train.csv test.csv predictions.csv summary.json model.rds")

spec <- args[[1L]]
train_path <- args[[2L]]
test_path <- args[[3L]]
prediction_path <- args[[4L]]
summary_path <- args[[5L]]
model_path <- args[[6L]]

suppressPackageStartupMessages(library(GJRM))
suppressPackageStartupMessages(library(jsonlite))

if (!spec %in% c("selected", "marra")) stop("Unknown specification: ", spec)

prepare_data <- function(d) {
  d$ethnicity <- factor(as.character(d$ethnicity), levels = as.character(1:4))
  d$region <- factor(as.character(d$region), levels = as.character(1:4))
  d
}

tr <- prepare_data(read.csv(train_path, check.names = FALSE))
te <- prepare_data(read.csv(test_path, check.names = FALSE))

if (spec == "selected") {
  mean_rhs <- "bmi + age + education + ethnicity + region + gender + hypertension + hyperlipidemia"
  dispersion_rhs <- "income + age + education + gender + hypertension + hyperlipidemia"
  formulas <- list(
    as.formula(paste("dvisit ~", mean_rhs)),
    as.formula(paste("ndvisit ~", mean_rhs)),
    as.formula(paste("~", dispersion_rhs)),
    as.formula(paste("~", dispersion_rhs)),
    ~1
  )
} else {
  formulas <- list(
    dvisit ~ s(bmi) + s(income) + s(age) + education + ethnicity + region + gender + hypertension + hyperlipidemia,
    ndvisit ~ s(bmi) + income + age + education + ethnicity + region + gender + hypertension + hyperlipidemia,
    ~ bmi + s(income) + ethnicity + region,
    ~ s(age) + ethnicity + region + gender,
    ~ income + region
  )
}

set.seed(20261011)
start_time <- proc.time()[[3L]]
fit <- gjrm(formulas, margins = c("NBI", "NBI"), copula = "N",
            data = tr, model = "B", uni.fit = TRUE)
elapsed_seconds <- unname(proc.time()[[3L]] - start_time)
saveRDS(fit, model_path)

eta <- lapply(seq_len(5L), function(eq) {
  as.numeric(predict(fit, eq = eq, newdata = te, type = "link"))
})

joint <- vapply(seq_len(nrow(te)), function(i) {
  value <- copula.prob(fit, y1 = te$dvisit[[i]], y2 = te$ndvisit[[i]],
                       newdata = te[i, , drop = FALSE], joint = TRUE,
                       intervals = FALSE)
  if (is.list(value)) {
    if (!is.null(value$prob)) value <- value$prob
    else if (!is.null(value$p12)) value <- value$p12
    else value <- value[[1L]]
  }
  as.numeric(value)[[1L]]
}, numeric(1L))

if (any(!is.finite(joint)) || any(joint <= 0) || any(joint > 1)) {
  stop("Invalid GJRM joint probabilities.")
}

prediction_table <- data.frame(
  Observation = seq_len(nrow(te)), LogPMF = log(joint), JointPMF = joint,
  Eta1 = eta[[1L]], Eta2 = eta[[2L]], Eta3 = eta[[3L]],
  Eta4 = eta[[4L]], Eta5 = eta[[5L]]
)
write.csv(prediction_table, prediction_path, row.names = FALSE)

raw_coefficient_count <- length(coef(fit))
reported_edf <- suppressWarnings(as.numeric(fit$t.edf)[[1L]])
gam_names <- paste0("gam", seq_len(5L))
parametric_df <- vapply(gam_names, function(nm) {
  g <- fit[[nm]]
  if (is.null(g) || is.null(g$nsdf)) 0 else as.numeric(g$nsdf)[[1L]]
}, numeric(1L))
smooth_edf <- vapply(seq_len(5L), function(i) {
  e <- fit[[paste0("edf", i)]]
  if (is.null(e)) 0 else sum(as.numeric(e), na.rm = TRUE)
}, numeric(1L))
manual_edf <- sum(parametric_df) + sum(smooth_edf)

edf_tolerance <- 1e-6 * max(1, abs(manual_edf))
reported_edf_consistent <- is.finite(reported_edf) &&
  abs(reported_edf - manual_edf) <= edf_tolerance
effective_df <- manual_edf
edf_source <- if (reported_edf_consistent) {
  "GJRM t.edf, independently reproduced as sum(nsdf)+sum(smooth edf)"
} else {
  "Independent reconstruction sum(nsdf)+sum(smooth edf); GJRM t.edf was inconsistent"
}

log_likelihood <- as.numeric(logLik(fit))
aic <- -2 * log_likelihood + 2 * effective_df
bic <- -2 * log_likelihood + log(nrow(tr)) * effective_df

gradient <- tryCatch(as.numeric(fit$fit$gradient), error = function(e) numeric(0L))
hessian <- tryCatch((fit$fit$hessian + t(fit$fit$hessian)) / 2,
                    error = function(e) matrix(NA_real_, 1L, 1L))
max_abs_gradient <- if (length(gradient)) max(abs(gradient)) else Inf
mean_score_inf_norm <- max_abs_gradient / nrow(tr)
eigenvalues <- tryCatch(eigen(hessian, symmetric = TRUE, only.values = TRUE)$values,
                        error = function(e) NA_real_)
min_hessian_eigenvalue <- suppressWarnings(min(eigenvalues, na.rm = TRUE))
if (!is.finite(min_hessian_eigenvalue)) min_hessian_eigenvalue <- -Inf
hessian_positive_definite <- is.finite(min_hessian_eigenvalue) && min_hessian_eigenvalue > 0
curvature_scaled_score <- if (hessian_positive_definite) {
  tryCatch(max(abs(gradient) / sqrt(diag(hessian))), error = function(e) Inf)
} else Inf
newton_decrement <- if (hessian_positive_definite) {
  tryCatch(sqrt(max(0, as.numeric(crossprod(gradient, solve(hessian, gradient))))),
           error = function(e) Inf)
} else Inf

trust_converged <- isTRUE(fit$fit$converged)
number_smoothing_parameters <- length(fit$sp)
smoothing_converged <- if (number_smoothing_parameters == 0L) TRUE else isTRUE(fit$conv.sp)
convergence_report <- paste(capture.output(conv.check(fit)), collapse = "\n")
strict_converged <- is.finite(log_likelihood) && trust_converged &&
  smoothing_converged && hessian_positive_definite &&
  is.finite(curvature_scaled_score) && curvature_scaled_score < 1e-4 &&
  is.finite(newton_decrement) && newton_decrement < 1e-3

summary_object <- list(
  Specification = spec,
  Margins = c("NBI", "NBI"),
  Copula = "Normal",
  NTrain = nrow(tr),
  NTest = nrow(te),
  LogLikelihood = log_likelihood,
  EDF = effective_df,
  AIC = aic,
  BIC = bic,
  HoldoutMeanLogScore = mean(log(joint)),
  Seconds = elapsed_seconds,
  ReusedFittedObject = FALSE,
  Converged = strict_converged,
  GJRMVersion = as.character(packageVersion("GJRM")),
  GamlssDistVersion = as.character(packageVersion("gamlss.dist")),
  Formulas = vapply(formulas, function(x) paste(deparse(x), collapse = " "), character(1L)),
  EDFAudit = list(
    RawCoefficientCount = raw_coefficient_count,
    ReportedTEDF = reported_edf,
    ParametricDFByEquation = unname(parametric_df),
    SmoothEDFByEquation = unname(smooth_edf),
    ParametricDFTotal = sum(parametric_df),
    SmoothEDFTotal = sum(smooth_edf),
    ReconstructedEDF = manual_edf,
    ReportedEDFConsistent = reported_edf_consistent,
    EDFSource = edf_source,
    NumberSmoothingParameters = number_smoothing_parameters
  ),
  Diagnostics = list(
    TrustRegionConverged = trust_converged,
    SmoothingConverged = smoothing_converged,
    MaxAbsGradient = max_abs_gradient,
    MeanScoreInfinityNorm = mean_score_inf_norm,
    CurvatureScaledScore = curvature_scaled_score,
    MinHessianEigenvalue = min_hessian_eigenvalue,
    NewtonDecrement = newton_decrement,
    NewtonDecrementTolerance = 1e-3,
    HessianPositiveDefinite = hessian_positive_definite,
    AllProbabilitiesFinitePositive = TRUE,
    ConvergenceReport = convergence_report
  )
)

writeLines(toJSON(summary_object, auto_unbox = TRUE, null = "null",
                  digits = 16, pretty = TRUE), summary_path)

if (!strict_converged) quit(status = 2L)
