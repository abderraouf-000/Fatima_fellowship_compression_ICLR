import unittest
from src.mixed_domain_pruning.domain_screen import select_examples, require_dispatch_ready


class DomainScreenTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"id": str(i), "prompt": f"Question {i}"} for i in range(100)]
        self.revision = "a" * 40

    def test_order_independence_and_count(self):
        a = select_examples("math", self.revision, "test", self.rows)
        b = select_examples("math", self.revision, "test", reversed(self.rows))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 32)
        self.assertEqual(len({r["id"] for r in a}), 32)

    def test_content_changes_change_digest(self):
        a = select_examples("math", self.revision, "test", self.rows)
        altered = [{**r, "prompt": "changed"} for r in self.rows]
        b = select_examples("math", self.revision, "test", altered)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertNotEqual(a[0]["content_sha256"], b[0]["content_sha256"])

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            select_examples("math", "main", "test", self.rows)
        with self.assertRaises(ValueError):
            select_examples("math", self.revision, "test", self.rows[:10])
        with self.assertRaises(ValueError):
            select_examples("math", self.revision, "test", self.rows + self.rows)

    def test_empty_evidence_cannot_launch(self):
        with self.assertRaisesRegex(ValueError, "Dispatch blocked"):
            require_dispatch_ready({})


if __name__ == "__main__":
    unittest.main()
