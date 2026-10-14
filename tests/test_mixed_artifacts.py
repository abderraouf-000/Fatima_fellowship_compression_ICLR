import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "checkpoint.json"

    def test_roundtrip_and_compare_and_swap(self):
        original = {"batch_ids": ["immutable-0"], "sums": [0.25, 1.5]}
        digest = save_checkpoint(self.path, original)
        self.assertEqual(read_checkpoint(self.path), (original, digest))
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, {"batch_ids": []})
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, original, expected_previous_sha256="wrong")
        advanced = {"batch_ids": ["immutable-0", "immutable-1"], "sums": [0.5, 3.0]}
        new_digest = save_checkpoint(self.path, advanced, expected_previous_sha256=digest)
        self.assertNotEqual(new_digest, digest)
        self.assertEqual(read_checkpoint(self.path)[0], advanced)

    def test_failed_write_preserves_old_checkpoint_and_removes_own_temp(self):
        digest = save_checkpoint(self.path, {"batch": 0})
        with patch("src.mixed_domain_pruning.artifacts.os.replace", side_effect=OSError("simulated disk failure")):
            with self.assertRaises(OSError):
                save_checkpoint(self.path, {"batch": 1}, expected_previous_sha256=digest)
        self.assertEqual(read_checkpoint(self.path), ({"batch": 0}, digest))
        self.assertEqual(list(self.path.parent.glob("checkpoint.json.tmp-*")), [])

    def test_corruption_nonfinite_and_missing_previous_rejected(self):
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, {"batch": 0}, expected_previous_sha256="missing")
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, {"score": float("nan")})
        save_checkpoint(self.path, {"score": 1.0})
        envelope = json.loads(self.path.read_text())
        envelope["payload"]["score"] = 2.0
        self.path.write_text(json.dumps(envelope))
        with self.assertRaises(ValueError):
            read_checkpoint(self.path)
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, {"score": 3.0})


if __name__ == "__main__":
    unittest.main()
