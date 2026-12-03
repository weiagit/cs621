# Run from this directory with: Rscript test-study-analysis.R
source("study-analysis.R")

expect_error <- function(expr, expected) {
  result <- tryCatch({ force(expr); NULL }, error = function(e) conditionMessage(e))
  if (is.null(result) || !grepl(expected, result, fixed = TRUE)) {
    stop("Expected error containing: ", expected)
  }
}

levels_found <- ordered_agreement(c(agreement_levels, NA), "trust_ai")
stopifnot(is.ordered(levels_found), all(as.character(levels_found)[1:7] == agreement_levels),
          is.na(levels_found[8]))
expect_error(ordered_agreement("Unknown", "trust_ai"), "Unexpected trust_ai")

answers <- c("Yes", "No", "Strongly agree", "Agree", "Somewhat agree",
             "Strongly disagree", "Disagree", "Somewhat disagree",
             "Neither agree nor disagree", NA)
belief <- prepare_bug_belief(data.frame(contains_bug = answers))$outcome
stopifnot(identical(belief, c(1L, 0L, 1L, 1L, 1L, 0L, 0L, 0L, NA_integer_, NA_integer_)))
expect_error(prepare_bug_belief(data.frame(contains_bug = "unknown")),
             "Unexpected contains_bug")

times <- prepare_duration(data.frame(duration = c("1", "10", NA)))$outcome
stopifnot(identical(times, log(c(1, 10, NA_real_))))
for (value in c("0", "-1", "Inf", "invalid")) {
  expect_error(prepare_duration(data.frame(duration = value)), "positive finite")
}

survey <- data.frame(
  part_id = c("same", "same", "same", "same"),
  ResponseId = c("record1", "record1", "record2", "record2"),
  stim_src_id = c("1", "4", "1", "4"),
  has_bug = c("True", "False", "True", "False"),
  ai_bug_detection_correct = c("True", "False", "False", "True"),
  tp_tn = c("TP", "FP", "FN", "TN")
)
path <- tempfile(fileext = ".csv")
write.csv(survey, path, row.names = FALSE)
loaded <- read_study_data(path)
stopifnot(nlevels(loaded$participant) == 2, nrow(loaded) == 4,
          identical(as.character(loaded$bug_presence), c("present", "absent", "present", "absent")))
duplicate <- rbind(survey, survey[1, ])
write.csv(duplicate, path, row.names = FALSE)
expect_error(read_study_data(path), "more than one row")
survey$part_id[1] <- " abc1 "
write.csv(survey, path, row.names = FALSE)
expect_error(read_study_data(path), "ABC1 is present")
survey$part_id[1] <- "same"
survey$tp_tn[1] <- "FN"
write.csv(survey, path, row.names = FALSE)
expect_error(read_study_data(path), "labels disagree")
unlink(path)
cat("Study analysis preparation tests passed.\n")
