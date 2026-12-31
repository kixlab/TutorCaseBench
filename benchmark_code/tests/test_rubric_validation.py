"""Offline regression tests for the evaluation pipeline's rubric ID coverage."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluation_pipeline as pipeline


RUBRIC = {"criteria": [
    {"criterion_id": i, "criterion_name": f"criterion-{i}"}
    for i in (1, 3, 8)
]}


def grading(ids, scores=None):
    if scores is None:
        scores = [1] * len(ids)
    return {
        "criteria_scores": [
            {"criterion_id": cid, "score": sc, "evidence": "Synthetic evidence."}
            for cid, sc in zip(ids, scores)
        ],
        "n_criteria": len(ids),
        "total_score": sum(scores),
        "any_satisfied": any(scores),
    }


class RubricValidationTests(unittest.TestCase):
    def validate(self, result):
        pipeline.validate_evaluation_schema(
            result, "0001-01", "001", "immediate", RUBRIC
        )

    def test_every_criterion_is_scored_once(self):
        ids = [c["criterion_id"] for c in RUBRIC["criteria"]]
        # All 27 ordered assignments from known IDs have matching length.
        # Only permutations cover the rubric once. ID labels are not positional.
        for assignment in itertools.product(ids, repeat=len(ids)):
            with self.subTest(ids=assignment):
                result = grading(assignment)
                if len(set(assignment)) == len(ids):
                    self.validate(result)
                else:
                    with self.assertRaisesRegex(ValueError, "criterion_id_duplicate"):
                        self.validate(result)

    def test_unknown_id_and_missing_row_are_rejected(self):
        for assignment in ([1, 3, 99], [1, 3]):
            with self.subTest(ids=assignment):
                with self.assertRaises(ValueError):
                    self.validate(grading(assignment))

    def test_valid_grade_keeps_original_normalization(self):
        result = grading([1, 3, 8], [1, 0, 0])
        self.validate(result)
        self.assertEqual(pipeline._extract_score(result), 1.0)
        self.assertAlmostEqual(pipeline._extract_normalized(result), 1 / 3)

    def test_evaluate_one_rejects_duplicate_before_saving(self):
        bad = grading([1, 1, 1])
        good = grading([1, 3, 8], [1, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            response = root / "0001-01_case_001_immediate_test-model.txt"
            response.write_text("Synthetic tutor response.", encoding="utf-8")
            out = root / "evaluation"
            args = (
                "0001-01", "001", "immediate", str(response),
                {"immediate_rubric": RUBRIC}, "synthetic_rubric.json",
                {"dialogue": []}, {},
            )
            with patch.object(pipeline, "generate_llm_response",
                              return_value=json.dumps(bad)):
                result = pipeline._evaluate_one(*args, result_dir=str(out))
            self.assertIsNone(result)
            self.assertEqual(list(out.glob("*.json")), [])

            # A real, valid grade can still be persisted and aggregated.
            with patch.object(pipeline, "generate_llm_response",
                              return_value=json.dumps(good)):
                result = pipeline._evaluate_one(*args, result_dir=str(out))
            self.assertEqual(result["evaluation"], good)
            files = list(out.glob("*.json"))
            self.assertEqual(len(files), 1)
            saved = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertAlmostEqual(pipeline._extract_normalized(saved["evaluation"]), 1 / 3)


if __name__ == "__main__":
    unittest.main()
