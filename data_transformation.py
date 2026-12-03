"""Transform the Qualtrics trust study export into one row per answered task.

Run: python data_transformation.py INPUT.csv OUTPUT.csv

The output is a new CSV; existing files are never overwritten. Task and
post-task answers are preserved as exported, including their response scales.
Blank task answers are kept when at least one of the five was answered.
Participant ABC1 is excluded.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import pandas as pd


TASK_IDS = (1, 11, 4, 15)
EXCLUDED_PARTICIPANT_IDS = {"ABC1"}
TASK_QUESTIONS = {
    "q1": "method_description",
    "q2": "trust_ai",
    "q3": "trust_ai_reasoning",
    "q4": "contains_bug",
    "q5": "contains_bug_reasoning",
}
POST_TASK_FIELDS = (
    [f"post_ai_{i}" for i in range(1, 11)]
    + [f"post_method_{i}" for i in range(1, 11)]
    + ["post_task_1", "post_task_2", "post_confidence_1"]
)
DEMOGRAPHIC_FIELDS = [
    "race/ethnic",
    "race/ethnic_8_TEXT",
    "gender",
    "gender_5_TEXT",
    "occupation",
    "occupation_7_TEXT",
    "um_year",
    "prog_exp_1_to_10",
    "level_of_education",
    "language_at_home",
    "how_well_speak_engl",
    "how_well_read_engl",
    *[f"list_languages_{i}" for i in range(1, 6)],
]
RESPONSE_FIELDS = ["ResponseId", "Finished", "Progress"]
OUTPUT_COLUMNS = (
    ["part_id", *RESPONSE_FIELDS, "stim_src_id", "has_bug", "tp_tn", "ai_bug_detection_correct", "duration"]
    + list(TASK_QUESTIONS.values())
    + POST_TASK_FIELDS
    + DEMOGRAPHIC_FIELDS
)
ASSIGNMENTS = {
    1: ("1_tp_11_fn", "TP", "FN"),
    11: ("1_tp_11_fn", "FN", "TP"),
    4: ("4_tn_15_fp", "TN", "FP"),
    15: ("4_tn_15_fp", "FP", "TN"),
}
METRICS = {
    "lizard_cyclomatic.csv": ["method_loc", "file_loc", "cyclomatic_compl"],
    "halstead_complexity.csv": [
        "halstead_vocabulary",
        "halstead_length",
        "halstead_volume",
        "halstead_difficulty",
        "halstead_effort",
        "halstead_time_seconds",
        "halstead_estimated_bugs",
    ],
}


def is_blank(value):
    return pd.isna(value) or (isinstance(value, str) and not value.strip())


def read_survey(path):
    """Read either a Qualtrics export with its two metadata rows or a plain CSV."""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        first_row = next(reader, None)
        second_row = next(reader, None)

    if not header:
        raise ValueError(f"Survey CSV is empty: {path}")
    normalized_header = [column.strip() for column in header]
    if len(set(normalized_header)) != len(normalized_header):
        raise ValueError("Survey CSV contains duplicate columns after trimming whitespace")

    skiprows = None
    if second_row and second_row[0]:
        try:
            metadata = json.loads(second_row[0])
        except json.JSONDecodeError:
            metadata = None
        if isinstance(metadata, dict) and "ImportId" in metadata:
            if first_row is None:
                raise ValueError("Qualtrics export is missing its question-label row")
            skiprows = [1, 2]

    return pd.read_csv(path, dtype=str, keep_default_na=False, skiprows=skiprows, encoding="utf-8-sig")


def normalize_headers(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    duplicates = df.columns[df.columns.duplicated()].tolist()
    if duplicates:
        raise ValueError(f"Duplicate columns after trimming whitespace: {duplicates}")
    return df


def require_columns(df, columns, source):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {source}: {', '.join(missing)}")


def assignment_outcome(value, task_id):
    if is_blank(value):
        return pd.NA
    value = str(value).strip()
    _, when_one, when_zero = ASSIGNMENTS[task_id]
    if value in ("1", "1.0", "True"):
        return when_one
    if value in ("0", "0.0", "False"):
        return when_zero
    raise ValueError(f"Invalid value {value!r} in {ASSIGNMENTS[task_id][0]}; expected 0, 1, or blank")


def transform_dataframe(df):
    """Return one row per answered task, retaining partially completed surveys."""
    df = normalize_headers(df)
    required = (
        ["part_id", "1_tp_11_fn", "4_tn_15_fp"]
        + RESPONSE_FIELDS
        + DEMOGRAPHIC_FIELDS
        + [
            f"{task}_{field}"
            for task in TASK_IDS
            for field in [*TASK_QUESTIONS, "timing_Page Submit", *POST_TASK_FIELDS]
        ]
    )
    require_columns(df, required, "survey")

    rows = []
    for _, participant in df.iterrows():
        if is_blank(participant["part_id"]):
            continue
        part_id = str(participant["part_id"]).strip()
        if part_id.upper() in EXCLUDED_PARTICIPANT_IDS:
            continue

        for task in TASK_IDS:
            answers = {name: participant[f"{task}_{field}"] for field, name in TASK_QUESTIONS.items()}
            if all(is_blank(answer) for answer in answers.values()):
                continue

            assignment_field = ASSIGNMENTS[task][0]
            outcome = assignment_outcome(participant[assignment_field], task)
            duration = participant[f"{task}_timing_Page Submit"]
            if is_blank(duration):
                duration = pd.NA
            else:
                try:
                    duration = float(duration)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid task {task} duration: {duration!r}") from error
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError(f"Invalid task {task} duration: {duration!r}")

            rows.append({
                "part_id": part_id,
                **{field: participant[field] for field in RESPONSE_FIELDS},
                "stim_src_id": str(task),
                "has_bug": task in (1, 11),
                "tp_tn": outcome,
                "ai_bug_detection_correct": pd.NA if pd.isna(outcome) else outcome in ("TP", "TN"),
                "duration": duration,
                **answers,
                **{field: participant[f"{task}_{field}"] for field in POST_TASK_FIELDS},
                **{field: participant[field] for field in DEMOGRAPHIC_FIELDS},
            })

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def add_stimuli_info(df, directory=None):
    """Join stimulus metadata and metrics by exact file path, not method name."""
    directory = Path(directory) if directory is not None else Path(__file__).resolve().parent
    mapping = pd.read_csv(directory / "stimulus_to_num.csv", dtype=str)
    require_columns(mapping, ["stim_src_id", "file_path"], "stimulus_to_num.csv")
    mapping["stim_src_id"] = mapping["stim_src_id"].str.strip()
    mapping["file_path"] = mapping["file_path"].str.strip()
    if mapping["stim_src_id"].duplicated().any():
        raise ValueError("stimulus_to_num.csv contains duplicate stimulus IDs")
    result = df.merge(mapping[["stim_src_id", "file_path"]], on="stim_src_id", how="left", validate="many_to_one")
    if result["file_path"].isna().any():
        missing = result.loc[result["file_path"].isna(), "stim_src_id"].unique().tolist()
        raise ValueError(f"No file path for stimulus IDs: {missing}")

    paths = result["file_path"].str.split("/")
    if not paths.map(lambda parts: len(parts) == 4 and parts[1] in ("clean", "defect-seeded")).all():
        raise ValueError("Stimulus file paths must identify a clean or defect-seeded project file")
    result["project_name"] = paths.map(lambda parts: parts[2])
    filenames = paths.map(lambda parts: Path(parts[3]).stem.split("_"))
    if not filenames.map(lambda parts: len(parts) >= 2).all():
        raise ValueError("Stimulus file names must contain a method name")
    if any(path[1] == "defect-seeded" and len(parts) < 3 for path, parts in zip(paths, filenames)):
        raise ValueError("Defect-seeded stimulus file names must contain a defect type")
    result["method_name"] = filenames.map(lambda parts: parts[1])
    result["defect_type"] = [
        parts[2] if path[1] == "defect-seeded" else pd.NA
        for path, parts in zip(paths, filenames)
    ]

    for filename, fields in METRICS.items():
        metrics = pd.read_csv(directory / filename)
        require_columns(metrics, ["file_path", *fields], filename)
        metrics["file_path"] = metrics["file_path"].str.strip()
        if metrics["file_path"].duplicated().any():
            raise ValueError(f"{filename} contains duplicate file paths")
        result = result.merge(metrics[["file_path", *fields]], on="file_path", how="left", validate="many_to_one")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Survey CSV (read only)")
    parser.add_argument("output", type=Path, help="New transformed CSV; must not already exist")
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing stimulus_to_num.csv and the two complexity CSVs",
    )
    args = parser.parse_args()

    transformed = add_stimuli_info(transform_dataframe(read_survey(args.input)), args.metrics_dir)
    with args.output.open("x", encoding="utf-8", newline="") as output:
        transformed.to_csv(output, index=False)
    print(f"Wrote {len(transformed)} task responses from {transformed['ResponseId'].nunique()} survey records to {args.output}")


if __name__ == "__main__":
    main()
