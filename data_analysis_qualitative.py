"""Exploratory analysis of the trust-in-software study (one row per answered task).

Run: python data_analysis_qualitative.py ["Qualitative Analysis - combined transformed_dataframe.csv"]
Needs pandas, numpy and scipy, and the bug_id_correct column (add_bug_id_correct.py).
Rows are repeated measures from a few survey records, so tests are exploratory.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_PATH = Path(__file__).resolve().parent / "Qualitative Analysis - combined transformed_dataframe.csv"

part_id_col = "part_id"
response_id_col = "ResponseId"
finished_col = "Finished"
stimulus_col = "stim_src_id"
has_bug_col = "has_bug"
tp_tn_col = "tp_tn"
duration_col = "duration"
trust_ai_col = "trust_ai"
trust_reasoning_col = "trust_ai_reasoning"
contains_bug_col = "contains_bug"
bug_reasoning_col = "contains_bug_reasoning"
bug_id_correct_col = "bug_id_correct"
confidence_col = "post_confidence_1"
trust_themes_col = "trust_ai_themes"  # first "Themes" column
bug_themes_col = "contains_bug_themes"  # second "Themes" column (pandas: "Themes.1")

ai_item_cols = [f"post_ai_{i}" for i in range(1, 11)]
method_item_cols = [f"post_method_{i}" for i in range(1, 11)]
task_item_cols = ["post_task_1", "post_task_2"]
demographic_cols = ["um_year", "prog_exp_1_to_10", "occupation", "gender", "level_of_education", "language_at_home"]
metric_cols = ["method_loc", "file_loc", "cyclomatic_compl", "halstead_volume", "halstead_difficulty", "halstead_estimated_bugs"]

# Derived columns
ai_quality_col = "ai_quality"
ai_claim_col = "ai_claim"
belief_col = "participant_belief"
agrees_ai_col = "agrees_with_ai"
trust_score_col = "trust_ai_score"
confidence_score_col = "confidence_score"

AGREEMENT = ["Strongly disagree", "Disagree", "Somewhat disagree", "Neither agree nor disagree",
    "Somewhat agree", "Agree", "Strongly agree"]
AGREEMENT_SCORE = {label: score for score, label in enumerate(AGREEMENT, start=1)}
CONFIDENCE_LABELS = {"Not at all confident": "1", "Extremely confident": "5"}  # endpoints exported as text
AI_QUALITY = {"TP": "good", "TN": "good", "FP": "bad", "FN": "bad"}
AI_CLAIM = {"TP": "bug", "FP": "bug", "TN": "no bug", "FN": "no bug"}
BELIEVES_BUG = {"Yes", "Somewhat agree", "Agree", "Strongly agree"}
BELIEVES_NO_BUG = {"No", "Somewhat disagree", "Disagree", "Strongly disagree"}


def bug_belief(answer):
    if answer in BELIEVES_BUG:
        return "bug"
    if answer in BELIEVES_NO_BUG:
        return "no bug"
    return np.nan  # neutral or missing


def load_data(path):
    df = pd.read_csv(path, dtype=str)
    if bug_id_correct_col not in df.columns:
        raise SystemExit(f"{bug_id_correct_col} is missing; run add_bug_id_correct.py first.")
    df = df.rename(columns={"Themes": trust_themes_col, "Themes.1": bug_themes_col})
    df = df[df[part_id_col].notna()].copy()  # drops the blank spacer and note rows

    df[has_bug_col] = df[has_bug_col].str.upper().eq("TRUE")
    for col in (duration_col, *metric_cols):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["log_duration"] = np.log(df[duration_col])
    df[bug_id_correct_col] = pd.to_numeric(df[bug_id_correct_col], errors="coerce")
    df[trust_score_col] = df[trust_ai_col].map(AGREEMENT_SCORE)
    df[confidence_score_col] = pd.to_numeric(df[confidence_col].replace(CONFIDENCE_LABELS), errors="coerce")
    df[ai_quality_col] = df[tp_tn_col].map(AI_QUALITY)
    df[ai_claim_col] = df[tp_tn_col].map(AI_CLAIM)
    df[belief_col] = df[contains_bug_col].map(bug_belief)
    known = df[belief_col].notna() & df[ai_claim_col].notna()
    df[agrees_ai_col] = (df[belief_col] == df[ai_claim_col]).astype(float).where(known)
    for col in (trust_reasoning_col, bug_reasoning_col):
        df[f"{col}_words"] = df[col].str.count(r"\S+")

    # bug_id_correct must agree with contains_bug and has_bug
    decided = df[belief_col].notna()
    expected = (df[belief_col] == np.where(df[has_bug_col], "bug", "no bug")).astype(float)
    if not np.allclose(expected[decided], df.loc[decided, bug_id_correct_col]):
        raise SystemExit("bug_id_correct disagrees with contains_bug/has_bug; rerun add_bug_id_correct.py.")
    return df


def summarize(df, col, by):
    print(df.groupby(by)[col].agg(["count", "mean", "median", "std"]).round(3))
    print()


def welch(label, a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        print(f"{label}: too few observations ({len(a)} vs {len(b)})")
        return
    t_statistic, p_value = stats.ttest_ind(a, b, equal_var=False)
    print(f"{label}. t_statistic: {t_statistic:.3f} p_value: {p_value:.4f} (n={len(a)} vs {len(b)})")


def mann_whitney(label, a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 1 or len(b) < 1:
        print(f"{label}: too few observations ({len(a)} vs {len(b)})")
        return
    u_statistic, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
    print(f"{label}. U: {u_statistic:.1f} p_value: {p_value:.4f} (n={len(a)} vs {len(b)})")


def theme_counts(df, themes_col):
    exploded = df.assign(theme=df[themes_col].str.split(",")).explode("theme")
    exploded["theme"] = exploded["theme"].str.strip()
    print(themes_col)
    print(pd.crosstab(exploded["theme"], exploded[ai_quality_col], margins=True))
    print()


def analyze(df):
    good_ai = df[ai_quality_col] == "good"
    bad_ai = df[ai_quality_col] == "bad"

    print("Task rows:", len(df), "| survey records:", df[response_id_col].nunique(), "| participant IDs:", df[part_id_col].nunique())
    finished = df.drop_duplicates(response_id_col)[finished_col].str.upper().eq("TRUE")
    print("Finished survey records:", finished.sum(), "of", len(finished))
    print(f"AI correct on {good_ai.sum()} of {len(df)} tasks")
    print()

    # Participant bug identification
    print("== Participant bug identification (bug_id_correct) ==")
    scored = df[bug_id_correct_col].notna()
    print(f"Overall accuracy: {df[bug_id_correct_col].mean():.3f} ({scored.sum()} scored, {(~scored).sum()} neutral/missing)")
    for by in (stimulus_col, has_bug_col, ai_quality_col, tp_tn_col):
        print(df.groupby(by)[bug_id_correct_col].agg(["count", "sum", "mean"]).round(3))
        print()
    print("Share of answers agreeing with the AI's claim, by AI quality:")
    print(df.groupby(ai_quality_col)[agrees_ai_col].agg(["count", "mean"]).round(3))
    table = pd.crosstab(df.loc[scored, ai_quality_col], df.loc[scored, bug_id_correct_col])
    print(table)
    if table.shape == (2, 2):
        odds_ratio, p_value = stats.fisher_exact(table)
        print(f"Fisher exact, participant correct vs AI correct. odds_ratio: {odds_ratio:.3f} p_value: {p_value:.4f}")
    print()

    # Duration
    print("== Duration (seconds) ==")
    print("Overall mean:", round(df[duration_col].mean(), 1), "median:", round(df[duration_col].median(), 1), "SD:", round(df[duration_col].std(), 1))
    for by in (ai_quality_col, tp_tn_col, has_bug_col, stimulus_col, bug_id_correct_col):
        summarize(df, duration_col, by)
    welch("Duration, good AI vs bad AI", df.loc[good_ai, duration_col], df.loc[bad_ai, duration_col])
    welch("Log duration, good AI vs bad AI", df.loc[good_ai, "log_duration"], df.loc[bad_ai, "log_duration"])
    welch("Log duration, bug vs no bug", df.loc[df[has_bug_col], "log_duration"], df.loc[~df[has_bug_col], "log_duration"])
    welch("Log duration, participant correct vs incorrect",
        df.loc[df[bug_id_correct_col] == 1, "log_duration"], df.loc[df[bug_id_correct_col] == 0, "log_duration"])
    print()

    # Trust in the AI (trust_ai coded 1-7)
    print("== Trust in AI (trust_ai) ==")
    print(df[trust_ai_col].value_counts().reindex(AGREEMENT).fillna(0).astype(int))
    summarize(df, trust_score_col, ai_quality_col)
    summarize(df, trust_score_col, tp_tn_col)
    mann_whitney("Trust, good AI vs bad AI", df.loc[good_ai, trust_score_col], df.loc[bad_ai, trust_score_col])
    print()

    # Self-confidence (post_confidence_1, 1-5)
    print("== Self-confidence ==")
    summarize(df, confidence_score_col, ai_quality_col)
    summarize(df, confidence_score_col, bug_id_correct_col)
    mann_whitney("Confidence, good AI vs bad AI", df.loc[good_ai, confidence_score_col], df.loc[bad_ai, confidence_score_col])
    print()

    # Length of free-text reasoning (words, written answers only)
    print("== Reasoning length (words) ==")
    for col in (trust_reasoning_col, bug_reasoning_col):
        summarize(df, f"{col}_words", ai_quality_col)
    welch("Trust reasoning words, good AI vs bad AI",
        df.loc[good_ai, f"{trust_reasoning_col}_words"], df.loc[bad_ai, f"{trust_reasoning_col}_words"])
    welch("Bug reasoning words, good AI vs bad AI",
        df.loc[good_ai, f"{bug_reasoning_col}_words"], df.loc[bad_ai, f"{bug_reasoning_col}_words"])
    print()

    # Qualitative themes
    print("== Themes (tasks per theme, by AI quality) ==")
    theme_counts(df, trust_themes_col)
    theme_counts(df, bug_themes_col)

    # Post-task items (raw direction; negative items are not reverse-coded)
    print("== Post-task items: mean agreement (1-7) by AI quality ==")
    items = ai_item_cols + method_item_cols + task_item_cols
    scores = df[items].apply(lambda column: column.map(AGREEMENT_SCORE))
    print(scores.groupby(df[ai_quality_col]).mean().T.round(2))
    print()
    for col in items:
        print(col, df[col].value_counts().reindex(AGREEMENT).fillna(0).astype(int).to_dict())
    print()

    # Per-stimulus summary with code metrics
    print("== Per-stimulus summary ==")
    by_stimulus = df.groupby(stimulus_col).agg(
        method=("method_name", "first"),
        defect=("defect_type", "first"),
        n=(duration_col, "count"),
        median_duration=(duration_col, "median"),
        bug_id_accuracy=(bug_id_correct_col, "mean"),
        mean_trust=(trust_score_col, "mean"),
        **{col: (col, "first") for col in metric_cols},
    )
    print(by_stimulus.round(3).T)
    print()

    # Demographics, one row per survey record
    print("== Demographics (per survey record) ==")
    people = df.drop_duplicates(response_id_col)
    for col in demographic_cols:
        print(col, people[col].value_counts(dropna=False).to_dict())
    print("Mean programming experience (1-10):", round(pd.to_numeric(people["prog_exp_1_to_10"]).mean(), 2))


def dataframe_to_csv(filepath: str, df):
    df.to_csv(filepath, index=False)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    df = load_data(path)
    print("Rows loaded:", len(df))
    print()
    analyze(df)