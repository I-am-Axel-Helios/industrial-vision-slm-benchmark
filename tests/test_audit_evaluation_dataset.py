import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import audit_evaluation_dataset as audit


TOPICS = ["edges", "filtering", "industrial_inspection", "morphology", "segmentation"]


def make_records():
    records = []
    number = 1
    for topic in TOPICS:
        for index in range(10):
            records.append({
                "id": f"CV{number:03d}",
                "topic": topic,
                "split": "dev" if index < 2 else "test",
                "question": f"Question technique unique numéro {number} du domaine {topic} ?",
                "reference_answer": f"Réponse {number}",
                "key_points": [f"Point {number}"],
                "source_url": "https://docs.opencv.org/4.13.0/",
            })
            number += 1
    return records


class TestAuditEvaluationDataset(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dataset = Path(temporary.name) / "questions.jsonl"
        self.records = make_records()
        self.write_records(self.records)

        patcher = patch.object(audit, "DATASET", self.dataset)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_records(self, records):
        self.dataset.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )

    def run_audit(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = audit.main()
        return code, output.getvalue()

    def test_valid_dataset_passes_structural_audit(self):
        code, output = self.run_audit()
        self.assertEqual(code, 0, output)
        self.assertIn("[OK] Contrôles structurels et de répartition réussis.", output)
        self.assertIn("4.13.0 : 50 questions", output)

    def test_wrong_question_count_fails(self):
        self.write_records(self.records[:-1])
        code, output = self.run_audit()
        self.assertEqual(code, 1)
        self.assertIn("Le dataset doit contenir 50 questions.", output)

    def test_nonofficial_source_fails(self):
        records = make_records()
        records[0]["source_url"] = "https://example.org/4.13.0/"
        self.write_records(records)
        code, output = self.run_audit()
        self.assertEqual(code, 1)
        self.assertIn("CV001 : source non officielle.", output)

    def test_mixed_documentation_versions_warns(self):
        records = make_records()
        records[0]["source_url"] = "https://docs.opencv.org/4.12.0/"
        self.write_records(records)
        code, output = self.run_audit()
        self.assertEqual(code, 0, output)
        self.assertIn("Plusieurs versions documentaires sont utilisées.", output)

    def test_similar_dev_test_questions_warns(self):
        records = make_records()
        dev = next(r for r in records if r["split"] == "dev")
        test = next(r for r in records if r["split"] == "test")
        test["question"] = dev["question"]
        self.write_records(records)
        code, output = self.run_audit()
        self.assertEqual(code, 0, output)
        self.assertIn(f"{dev['id']} / {test['id']}", output)
        self.assertIn("Des questions proches nécessitent une revue manuelle.", output)


if __name__ == "__main__":
    unittest.main()
