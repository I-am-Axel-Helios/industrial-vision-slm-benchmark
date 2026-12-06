import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.common.io import (
    load_json,
    load_jsonl,
    save_json_atomic,
    save_json_exclusive,
)
from src.common.integrity import (
    sha256_file,
    sha256_text,
    verify_sha256,
    verify_registry,
)


class TestCommonUtilities(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_load_json(self):
        path = self.root / "sample.json"
        path.write_text('{"value": 42}', encoding="utf-8")
        self.assertEqual(load_json(path), {"value": 42})

    def test_load_jsonl(self):
        path = self.root / "sample.jsonl"
        path.write_text(
            '{"id": 1}\n\n{"id": 2}\n',
            encoding="utf-8",
        )
        self.assertEqual(
            load_jsonl(path),
            [{"id": 1}, {"id": 2}],
        )

    def test_sha256_file(self):
        path = self.root / "sample.bin"
        path.write_bytes(b"adapertus")
        expected = hashlib.sha256(b"adapertus").hexdigest()
        self.assertEqual(sha256_file(path), expected)

    def test_sha256_text(self):
        expected = hashlib.sha256(
            "évaluation".encode("utf-8")
        ).hexdigest()
        self.assertEqual(sha256_text("évaluation"), expected)

    def test_sha256_verification(self):
        path = self.root / "sample.txt"
        path.write_text("test", encoding="utf-8")
        expected = sha256_file(path)

        self.assertTrue(verify_sha256(path, expected))
        self.assertTrue(verify_registry({path: expected}))

        with self.assertRaises(ValueError):
            verify_sha256(path, "0" * 64)

    def test_exclusive_save_is_idempotent(self):
        path = self.root / "archive.json"
        data = {"status": "validated"}

        self.assertEqual(
            save_json_exclusive(path, data), "created"
        )
        original = path.read_bytes()

        self.assertEqual(
            save_json_exclusive(path, data), "unchanged"
        )
        self.assertEqual(path.read_bytes(), original)

    def test_exclusive_save_rejects_changes(self):
        path = self.root / "archive.json"
        save_json_exclusive(path, {"value": 1})

        with self.assertRaises(ValueError):
            save_json_exclusive(path, {"value": 2})

        self.assertEqual(load_json(path), {"value": 1})

    def test_atomic_save_requires_authorization(self):
        path = self.root / "report.json"
        save_json_atomic(path, {"value": 1})

        with self.assertRaises(FileExistsError):
            save_json_atomic(path, {"value": 2})

        self.assertEqual(load_json(path), {"value": 1})

        save_json_atomic(path, {"value": 2}, overwrite=True)
        self.assertEqual(load_json(path), {"value": 2})

    def test_exclusive_save_preserves_unicode(self):
        path = self.root / "unicode.json"
        data = {"texte": "Évaluation scientifique"}
        save_json_exclusive(path, data)

        self.assertEqual(load_json(path), data)
        self.assertIn(
            "Évaluation".encode("utf-8"),
            path.read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
