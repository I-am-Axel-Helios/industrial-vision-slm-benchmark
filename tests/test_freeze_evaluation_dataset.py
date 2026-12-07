import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import freeze_evaluation_dataset as freeze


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
                "question": f"Question {number} sur {topic} ?",
                "reference_answer": f"Réponse {number}",
                "key_points": [f"Point {number}"],
                "source_url": "https://docs.opencv.org/4.13.0/",
            })
            number += 1
    return records


class TestFreezeEvaluationDataset(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.dataset = root / "questions.jsonl"
        self.manifest = root / "freeze_manifest.json"
        self.records = make_records()
        self.write_records(self.records)

        for name, value in (("DATASET", self.dataset), ("MANIFEST", self.manifest)):
            patcher = patch.object(freeze, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_records(self, records):
        self.dataset.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )

    def run_mode(self, mode):
        output = io.StringIO()
        with patch.object(sys, "argv", ["freeze_evaluation_dataset.py", mode]):
            with contextlib.redirect_stdout(output):
                result = freeze.main()
        return result, output.getvalue()

    def test_digest_identical_to_historical_algorithm(self):
        records = list(reversed(self.records))
        normalized = "\n".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for r in sorted(records, key=lambda r: r["id"])
        ) + "\n"
        expected = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        self.assertEqual(freeze.content_sha256(records), expected)

    def test_manifest_contract(self):
        manifest = freeze.build_manifest()
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["question_count"], 50)
        self.assertEqual(manifest["dev_count"], 10)
        self.assertEqual(manifest["test_count"], 40)
        self.assertEqual(manifest["refernce_documentation"], "OpenCV 4.13.0")
        self.assertEqual(manifest["dataset"], "data/evaluation/questions.jsonl")
        self.assertEqual(len(manifest["dataset_content_sha256"]), 64)
        self.assertEqual(len(manifest["test_content_sha256"]), 64)

    def test_freeze_then_verify(self):
        code, output = self.run_mode("freeze")
        self.assertEqual(code, 0, output)
        self.assertTrue(self.manifest.is_file())
        self.assertEqual(json.loads(self.manifest.read_text(encoding="utf-8")), freeze.build_manifest())
        code, output = self.run_mode("verify")
        self.assertEqual(code, 0, output)
        self.assertIn("Dataset identique à la version figée.", output)

    def test_freeze_refuses_existing_manifest(self):
        self.manifest.write_text('{"sentinel":true}\n', encoding="utf-8")
        original = self.manifest.read_bytes()
        code, output = self.run_mode("freeze")
        self.assertEqual(code, 1)
        self.assertIn("Le manifeste existe déjà", output)
        self.assertEqual(self.manifest.read_bytes(), original)

    def test_verify_refuses_missing_manifest(self):
        code, output = self.run_mode("verify")
        self.assertEqual(code, 1)
        self.assertIn("Aucun manifeste à vérifier", output)

    def test_verify_detects_dataset_change(self):
        code, output = self.run_mode("freeze")
        self.assertEqual(code, 0, output)
        frozen_bytes = self.manifest.read_bytes()
        changed = make_records()
        changed[0]["question"] = "Question modifiée après gel ?"
        self.write_records(changed)
        code, output = self.run_mode("verify")
        self.assertEqual(code, 1)
        self.assertIn("Le dataset diffère de la version figée.", output)
        self.assertEqual(self.manifest.read_bytes(), frozen_bytes)

    def test_invalid_dataset_returns_failure(self):
        self.write_records(self.records[:-1])
        code, output = self.run_mode("freeze")
        self.assertEqual(code, 1)
        self.assertIn("[ERREUR]", output)
        self.assertFalse(self.manifest.exists())


if __name__ == "__main__":
    unittest.main()
