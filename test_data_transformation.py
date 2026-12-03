import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import data_transformation as transform


ROOT = Path(__file__).resolve().parent


def participant():
    row = {
        "part_id": "participant 1",
        "ResponseId": "response 1",
        "Finished": "False",
        "Progress": "50",
        "1_tp_11_fn": "1",
        "4_tn_15_fp": "0",
    }
    row.update({field: "" for field in transform.DEMOGRAPHIC_FIELDS})
    for task in transform.TASK_IDS:
        for field in [*transform.TASK_QUESTIONS, "timing_Page Submit", *transform.POST_TASK_FIELDS]:
            row[f"{task}_{field}"] = ""
    return row


class TransformationTests(unittest.TestCase):
    def test_excludes_abc1_all_tasks_and_preserves_other_participants(self):
        excluded = participant()
        excluded["part_id"] = " abc1 "
        for task in transform.TASK_IDS:
            excluded[f"{task}_q1"] = "answered"
        included = participant()
        included["part_id"] = "ABC10"
        included["1_q1"] = "answered"
        result = transform.transform_dataframe(pd.DataFrame([excluded, included]))
        self.assertEqual(result["part_id"].tolist(), ["ABC10"])
        self.assertEqual(result["stim_src_id"].tolist(), ["1"])

    def test_partial_tasks_assignments_and_demographics(self):
        row = participant()
        row["race/ethnic_8_TEXT"] = "description"
        row["1_q2"] = "Somewhat agree"
        row["1_timing_Page Submit"] = "12.5"
        row["11_q4"] = "Yes"
        row["4_q3"] = "Reason"
        row["15_q1"] = "Description"
        row["15_post_ai_10"] = "Strongly agree"
        row["15_post_method_10"] = "Disagree"
        df = pd.DataFrame([row]).rename(columns={"15_post_ai_10": "\N{NO-BREAK SPACE}15_post_ai_10"})

        result = transform.transform_dataframe(df).set_index("stim_src_id")

        self.assertEqual(list(result.index), ["1", "11", "4", "15"])
        self.assertEqual(result["tp_tn"].tolist(), ["TP", "FN", "FP", "TN"])
        self.assertEqual(result["ai_bug_detection_correct"].tolist(), [True, False, False, True])
        self.assertEqual(result["has_bug"].tolist(), [True, True, False, False])
        self.assertEqual(result.loc["1", "trust_ai"], "Somewhat agree")
        self.assertEqual(result.loc["1", "duration"], 12.5)
        self.assertEqual(result.loc["11", "contains_bug"], "Yes")
        self.assertEqual(result.loc["15", "post_ai_10"], "Strongly agree")
        self.assertEqual(result.loc["15", "post_method_10"], "Disagree")
        self.assertEqual(result.loc["4", "race/ethnic_8_TEXT"], "description")
        self.assertTrue(pd.isna(result.loc["11", "duration"]))
        self.assertEqual(row["15_post_ai_10"], "Strongly agree")

    def test_exclusion_and_missing_assignments(self):
        row = participant()
        row["part_id"] = " lowercase "
        row["1_tp_11_fn"] = ""
        row["1_q1"] = "   "
        row["11_q5"] = "only answer"
        row["15_q4"] = "No"
        row["4_tn_15_fp"] = "1"
        other = participant()
        other["part_id"] = "  "
        other["1_q1"] = "ignored"
        result = transform.transform_dataframe(pd.DataFrame([row, other]))
        self.assertEqual(result["stim_src_id"].tolist(), ["11", "15"])
        self.assertEqual(result["part_id"].tolist(), ["lowercase", "lowercase"])
        self.assertTrue(pd.isna(result.iloc[0]["tp_tn"]))
        self.assertTrue(pd.isna(result.iloc[0]["ai_bug_detection_correct"]))
        self.assertEqual(result.iloc[1]["tp_tn"], "FP")

    def test_assignment_values_and_invalid_input(self):
        for task, expected in [(1, "FN"), (11, "TP"), (4, "TN"), (15, "FP")]:
            value = "0" if task in (1, 11) else "1"
            self.assertEqual(transform.assignment_outcome(value, task), expected)
        with self.assertRaisesRegex(ValueError, "expected 0, 1, or blank"):
            transform.assignment_outcome("2", 1)
        row = participant()
        row["1_q1"] = "answered"
        row["1_timing_Page Submit"] = "invalid"
        with self.assertRaisesRegex(ValueError, "Invalid task 1 duration"):
            transform.transform_dataframe(pd.DataFrame([row]))
        for invalid in ("nan", "-1", "inf"):
            row["1_timing_Page Submit"] = invalid
            with self.assertRaisesRegex(ValueError, "Invalid task 1 duration"):
                transform.transform_dataframe(pd.DataFrame([row]))
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            transform.transform_dataframe(pd.DataFrame([{"part_id": "x"}]))

    def test_empty_result_has_stable_columns(self):
        result = transform.transform_dataframe(pd.DataFrame([participant()]))
        self.assertTrue(result.empty)
        self.assertEqual(result.columns.tolist(), transform.OUTPUT_COLUMNS)
        self.assertTrue(transform.add_stimuli_info(result, ROOT).empty)

    def test_exact_complexity_join(self):
        row = participant()
        row["1_q1"] = "answered"
        row["4_q1"] = "answered"
        result = transform.add_stimuli_info(transform.transform_dataframe(pd.DataFrame([row])), ROOT).set_index("stim_src_id")
        self.assertTrue(pd.isna(result.loc["1", "cyclomatic_compl"]))
        self.assertTrue(pd.isna(result.loc["1", "halstead_volume"]))
        self.assertEqual(result.loc["1", "defect_type"], "UninitializedVariable")
        self.assertEqual(result.loc["4", "cyclomatic_compl"], 14)

    def test_read_plain_and_qualtrics_and_refuse_overwrite(self):
        row = participant()
        row["1_q2"] = "Agree"
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            plain = temp / "plain.csv"
            qualtrics = temp / "qualtrics.csv"
            output = temp / "output.csv"
            pd.DataFrame([row]).to_csv(plain, index=False)
            with qualtrics.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(row.keys())
                writer.writerow(["question"] * len(row))
                writer.writerow(['{"ImportId":"first"}'] * len(row))
                writer.writerow(row.values())
            self.assertEqual(len(transform.read_survey(plain)), 1)
            self.assertEqual(len(transform.read_survey(qualtrics)), 1)
            command = [sys.executable, str(ROOT / "data_transformation.py"), str(qualtrics), str(output)]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(pd.read_csv(output)["trust_ai"].tolist(), ["Agree"])
            before = output.read_bytes()
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(output.read_bytes(), before)
            source_before = qualtrics.read_bytes()
            same_path = subprocess.run(command[:-1] + [str(qualtrics)], capture_output=True, text=True)
            self.assertNotEqual(same_path.returncode, 0)
            self.assertEqual(qualtrics.read_bytes(), source_before)


if __name__ == "__main__":
    unittest.main()
