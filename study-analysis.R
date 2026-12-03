# Shared preparation and model fitting for the trust study notebooks.

required_columns <- function(data, columns) {
  missing <- setdiff(columns, names(data))
  if (length(missing)) {
    stop("Missing required columns: ", paste(missing, collapse = ", "))
  }
}

parse_boolean <- function(x, name) {
  values <- toupper(trimws(as.character(x)))
  values[is.na(x) | values == ""] <- NA_character_
  invalid <- !is.na(values) & !values %in% c("TRUE", "FALSE", "1", "0")
  if (any(invalid)) {
    stop("Unexpected values in ", name, ": ", paste(unique(values[invalid]), collapse = ", "))
  }
  ifelse(is.na(values), NA, values %in% c("TRUE", "1"))
}

read_study_data <- function(path) {
  data <- read.csv(path, check.names = FALSE, colClasses = "character",
                   na.strings = c(""), strip.white = TRUE)
  required_columns(data, c("part_id", "ResponseId", "stim_src_id", "has_bug",
                           "ai_bug_detection_correct", "tp_tn"))
  if (any(is.na(data$part_id) | trimws(data$part_id) == "") ||
      any(is.na(data$ResponseId) | trimws(data$ResponseId) == "")) {
    stop("Each task row needs a participant ID and a survey ResponseId.")
  }
  if (any(toupper(trimws(data$part_id)) == "ABC1")) {
    stop("ABC1 is present. Regenerate the transformed CSV using data_transformation.py.")
  }
  if (any(is.na(data$stim_src_id) | !data$stim_src_id %in% c("1", "11", "4", "15"))) {
    stop("Unexpected or missing stimulus ID.")
  }
  if (anyDuplicated(data[c("ResponseId", "stim_src_id")])) {
    stop("A survey response contains more than one row for the same task.")
  }
  ids_per_response <- split(data$part_id, data$ResponseId)
  if (any(vapply(ids_per_response, function(ids) length(unique(ids)) != 1L, logical(1)))) {
    stop("A survey ResponseId is associated with multiple participant IDs.")
  }
  has_bug <- parse_boolean(data$has_bug, "has_bug")
  correct <- parse_boolean(data$ai_bug_detection_correct, "ai_bug_detection_correct")
  if (any(is.na(has_bug)) || any(has_bug != (data$stim_src_id %in% c("1", "11")))) {
    stop("has_bug must match the study's stimulus IDs.")
  }
  valid_outcomes <- c("TP", "FN", "TN", "FP")
  if (any(!is.na(data$tp_tn) & !data$tp_tn %in% valid_outcomes)) {
    stop("Unexpected TP/TN/FP/FN label.")
  }
  expected_outcome <- ifelse(has_bug, ifelse(correct, "TP", "FN"),
                             ifelse(correct, "TN", "FP"))
  if (any(xor(is.na(expected_outcome), is.na(data$tp_tn))) ||
      any(expected_outcome != data$tp_tn, na.rm = TRUE)) {
    stop("AI correctness, bug presence, and TP/TN/FP/FN labels disagree.")
  }
  data$participant <- factor(data$ResponseId)
  data$stimulus <- factor(data$stim_src_id, levels = c("1", "11", "4", "15"))
  data$bug_presence <- factor(has_bug, levels = c(FALSE, TRUE),
                              labels = c("absent", "present"))
  data$ai_correctness <- factor(correct, levels = c(FALSE, TRUE),
                                labels = c("incorrect", "correct"))
  data
}

agreement_levels <- c("Strongly disagree", "Disagree", "Somewhat disagree",
                      "Neither agree nor disagree", "Somewhat agree", "Agree",
                      "Strongly agree")

ordered_agreement <- function(x, field) {
  x <- trimws(x)
  x[!is.na(x) & x == ""] <- NA_character_
  invalid <- !is.na(x) & !x %in% agreement_levels
  if (any(invalid)) {
    stop("Unexpected ", field, " responses: ", paste(unique(x[invalid]), collapse = ", "))
  }
  ordered(x, levels = agreement_levels)
}

prepare_trust <- function(data) {
  required_columns(data, "trust_ai")
  data$outcome <- ordered_agreement(data$trust_ai, "trust_ai")
  data
}

prepare_bug_belief <- function(data) {
  required_columns(data, "contains_bug")
  x <- trimws(data$contains_bug)
  x[!is.na(x) & x == ""] <- NA_character_
  yes <- c("Yes", "Somewhat agree", "Agree", "Strongly agree")
  no <- c("No", "Somewhat disagree", "Disagree", "Strongly disagree")
  valid <- c(yes, no, "Neither agree nor disagree")
  invalid <- !is.na(x) & !x %in% valid
  if (any(invalid)) {
    stop("Unexpected contains_bug responses: ", paste(unique(x[invalid]), collapse = ", "))
  }
  data$outcome <- ifelse(is.na(x) | x == "Neither agree nor disagree", NA_integer_,
                         as.integer(x %in% yes))
  data
}

prepare_duration <- function(data) {
  required_columns(data, "duration")
  numeric_time <- suppressWarnings(as.numeric(data$duration))
  invalid <- !is.na(data$duration) & trimws(data$duration) != "" &
    (is.na(numeric_time) | !is.finite(numeric_time) | numeric_time <= 0)
  if (any(invalid)) stop("Observed task durations must be positive finite numbers.")
  data$outcome <- log(numeric_time)
  data
}

complete_model_data <- function(data) {
  fields <- c("outcome", "ai_correctness", "bug_presence", "participant", "stimulus")
  keep <- complete.cases(data[fields])
  cat("Task rows:", nrow(data), "\nIncluded:", sum(keep),
      "\nExcluded for missing outcome or predictors:", sum(!keep), "\n")
  model_data <- droplevels(data[keep, ])
  cat("Survey records treated as participants:", nlevels(model_data$participant),
      "\nStimuli:", nlevels(model_data$stimulus), "\n")
  print(table(model_data$ai_correctness, model_data$bug_presence))
  if (nlevels(model_data$participant) < 2 || nlevels(model_data$stimulus) < 2 ||
      nlevels(model_data$ai_correctness) < 2 || nlevels(model_data$bug_presence) < 2) {
    stop("Insufficient participant, stimulus, or predictor variation for the requested models.")
  }
  model_data
}

fit_candidates <- function(data, family) {
  if (!family %in% c("duration", "binary", "ordinal")) stop("Unknown model family.")
  package <- if (family == "ordinal") "ordinal" else "lme4"
  if (!requireNamespace(package, quietly = TRUE)) {
    stop("Package '", package, "' is required. Install it with install.packages('", package, "').")
  }
  data <- complete_model_data(data)
  if (family == "binary" && length(unique(data$outcome)) < 2L) {
    stop("Binary outcome has fewer than two observed levels.")
  }
  if (family == "binary") {
    cat("Binary outcome counts within each predictor cell:\n")
    cell_counts <- table(data$ai_correctness, data$bug_presence,
                         factor(data$outcome, levels = c(0, 1)))
    print(cell_counts)
    if (any(cell_counts == 0)) {
      cat("Warning: at least one predictor cell has no observations for one outcome;",
          "the interaction may exhibit separation.\n")
    }
  }
  if (family == "ordinal") {
    data$outcome <- droplevels(data$outcome)
    if (nlevels(data$outcome) < 3L) stop("Ordinal outcome has fewer than three observed levels.")
  }

  formulas <- list(
    additive = outcome ~ ai_correctness + bug_presence + (1 | participant) + (1 | stimulus),
    interaction = outcome ~ ai_correctness * bug_presence + (1 | participant) + (1 | stimulus)
  )
  fits <- list()
  diagnostics <- vector("list", length(formulas))
  names(diagnostics) <- names(formulas)
  for (name in names(formulas)) {
    formula <- formulas[[name]]
    design_formula <- if (name == "additive") {
      ~ ai_correctness + bug_presence
    } else {
      ~ ai_correctness * bug_presence
    }
    design <- model.matrix(design_formula, data = data)
    if (qr(design)$rank < ncol(design)) {
      diagnostics[[name]] <- data.frame(model = name, status = "rank deficient",
                                        AIC = NA_real_, BIC = NA_real_,
                                        singular = NA, messages = "Fixed effects are not identifiable.")
      next
    }
    warnings <- character()
    result <- tryCatch(
      withCallingHandlers({
        if (family == "duration") {
          lme4::lmer(formula, data = data, REML = FALSE)
        } else if (family == "binary") {
          lme4::glmer(formula, data = data, family = binomial,
                      control = lme4::glmerControl(optimizer = "bobyqa",
                                                   optCtrl = list(maxfun = 200000)))
        } else {
          ordinal::clmm(formula, data = data, Hess = TRUE,
                        control = ordinal::clmm.control(maxIter = 1000))
        }
      }, warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }),
      error = function(e) e
    )
    if (inherits(result, "error")) {
      diagnostics[[name]] <- data.frame(model = name, status = "failed", AIC = NA_real_,
                                        BIC = NA_real_, singular = NA,
                                        messages = conditionMessage(result))
      next
    }
    fits[[name]] <- result
    singular <- if (family == "ordinal") {
      any(vapply(ordinal::VarCorr(result), function(variance) {
        any(sqrt(diag(variance)) < 1e-4)
      }, logical(1)))
    } else {
      lme4::isSingular(result)
    }
    messages <- warnings
    if (family != "ordinal" && length(result@optinfo$conv$lme4$messages)) {
      messages <- c(messages, result@optinfo$conv$lme4$messages)
    }
    if (family == "ordinal" && !is.null(result$optRes$convergence) &&
        result$optRes$convergence != 0) {
      messages <- c(messages, paste("Optimizer convergence code", result$optRes$convergence))
    }
    if (family == "ordinal" && singular) {
      messages <- c(messages, "Near-zero random-effect standard deviation (below 1e-4).")
    }
    diagnostics[[name]] <- data.frame(
      model = name, status = if (length(messages)) "warning" else "fitted",
      AIC = AIC(result), BIC = BIC(result), singular = singular,
      messages = paste(unique(messages), collapse = "; ")
    )
  }
  comparison <- do.call(rbind, diagnostics)
  rownames(comparison) <- NULL
  print(comparison)
  if (!length(fits)) stop("No candidate model could be fitted; see diagnostics above.")
  cat("\nModels are exploratory. Investigate warnings, singular fits and sparse cells",
      "before interpreting AIC or coefficients; do not treat selection as confirmation.\n")
  for (name in names(fits)) {
    cat("\n---", name, "---\n")
    print(summary(fits[[name]]))
  }
  invisible(list(data = data, fits = fits, comparison = comparison))
}
