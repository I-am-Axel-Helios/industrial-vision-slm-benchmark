import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import validate_evaluation_dataset as validator


def valid_record(identifier="CV001", question="Question technique A ?"):
    return {
        "id": identifier,
        "split": "dev",
        "topic": "filtering",
        "question": question,
        "reference_answer": "Réponse technique vérifiée",
        "key_points": ["Explication de référence"],
        "source_url": "https://docs.opencv.org/4.13.0/",
    }


class TestValidatorCLI(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "questions.jsonl"
        patcher = patch.object(validator, "DATASET_PATH", self.dataset)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_lines(self, lines):
        self.dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_validator(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = validator.main()
        return code, output.getvalue()

    def test_valid_dataset_succeeds(self):
        self.write_lines([
            json.dumps(valid_record()),
            json.dumps(valid_record("CV002", "Question technique B ?")),
        ])
        code, output = self.run_validator()
        self.assertEqual(code, 0)
        self.assertIn("[OK] Questions valides : 2", output)
        self.assertIn("[OK] Questions dev : 2", output)

    def test_missing_dataset_returns_failure(self):
        code, output = self.run_validator()
        self.assertEqual(code, 1)
        self.assertIn("[ERREUR] Fichier absent", output)

    def test_malformed_json_reports_line_and_continues(self):
        self.write_lines([
            json.dumps(valid_record()),
            "{invalid json",
            json.dumps(valid_record("CV002", "Question technique B ?")),
            "{also invalid",
        ])
        code, output = self.run_validator()
        self.assertEqual(code, 1)
        self.assertIn("Ligne 2: JSON invalide", output)
        self.assertIn("Ligne 4: JSON invalide", output)

    def test_duplicate_identifier_returns_failure(self):
        self.write_lines([
            json.dumps(valid_record()),
            json.dumps(valid_record("CV001", "Question technique B ?")),
        ])
        code, output = self.run_validator()
        self.assertEqual(code, 1)
        self.assertIn("ID dupliqué : CV001", output)

    def test_duplicate_question_returns_failure(self):
        self.write_lines([
            json.dumps(valid_record()),
            json.dumps(valid_record("CV002", "question TECHNIQUE a ?")),
        ])
        code, output = self.run_validator()
        self.assertEqual(code, 1)
        self.assertIn("Questions identiques détectées.", output)

    def test_invalid_record_reports_correct_line(self):
        invalid = valid_record("CV002", "Question technique B ?")
        invalid["split"] = "invalid"
        self.write_lines([
            json.dumps(valid_record()),
            "",
            json.dumps(invalid),
        ])
        code, output = self.run_validator()
        self.assertEqual(code, 1)
        self.assertIn("Ligne 3: split invalide.", output)


if __name__ == "__main__":
    unittest.main()
