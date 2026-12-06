import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from src.common.io import load_json, save_json_exclusive


class TestExclusiveSaveSafety(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_concurrent_identical_writes(self):
        destination = self.root / "shared.json"
        payload = {"status": "validated", "values": list(range(1000))}

        with ThreadPoolExecutor(max_workers=8) as executor:
            outcomes = list(
                executor.map(
                    lambda _: save_json_exclusive(destination, payload),
                    range(16),
                )
            )

        self.assertEqual(outcomes.count("created"), 1)
        self.assertEqual(outcomes.count("unchanged"), 15)
        self.assertEqual(load_json(destination), payload)
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            ["shared.json"],
        )

    def test_failed_publication_cleans_temporary_file(self):
        destination = self.root / "protected.json"

        with patch(
            "src.common.io.os.link",
            side_effect=OSError("Simulated publication failure"),
        ):
            with self.assertRaisesRegex(
                OSError, "Simulated publication failure"
            ):
                save_json_exclusive(destination, {"value": 1})

        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_archive_is_never_replaced(self):
        destination = self.root / "archive.json"
        self.assertEqual(
            save_json_exclusive(destination, {"version": 1}),
            "created",
        )
        original = destination.read_bytes()

        with self.assertRaises(ValueError):
            save_json_exclusive(destination, {"version": 2})

        self.assertEqual(destination.read_bytes(), original)
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            ["archive.json"],
        )

    def test_existing_identical_archive_is_idempotent(self):
        destination = self.root / "archive.json"
        payload = {"text": "Évaluation scientifique"}

        self.assertEqual(
            save_json_exclusive(destination, payload),
            "created",
        )
        first = destination.read_bytes()

        self.assertEqual(
            save_json_exclusive(destination, payload),
            "unchanged",
        )
        self.assertEqual(destination.read_bytes(), first)
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            ["archive.json"],
        )


if __name__ == "__main__":
    unittest.main()
