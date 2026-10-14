import copy
import json
import unittest
from pathlib import Path

from src.mixed_domain_pruning.calibration import Source, allocate_blocks, build_calibration, pack_source, token_hash


RECIPE = json.loads((Path(__file__).parents[1] / "configs/mixed_domain_lfm.json").read_text())


class FakeTokenizer:
    chat_template = "test-qa-template"
    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "USER:" + messages[0]["content"] + " ANSWER:" + messages[1]["content"] + " ASSISTANT:"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(text.encode())}


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.sources = [Source(**s) for s in RECIPE["calibration"]["sources"]]
        self.tokenizer = FakeTokenizer()

    def test_confirmed_allocation(self):
        self.assertEqual(allocate_blocks(512, self.sources), [154, 179, 179])
        self.assertEqual(512 * 1028, RECIPE["calibration"]["total_tokens"])

    def test_stable_largest_remainder_and_zero_source_count(self):
        self.assertEqual(allocate_blocks(1, self.sources), [0, 1, 0])
        self.assertEqual(pack_source(self.sources[0], iter([]), self.tokenizer, 0, 8)[0], [])

    def test_provenance_deterministic_and_no_row_boundary_padding(self):
        rows = [(13, {"instruction": "Add", "input": "2+2", "output": "4"})]
        blocks, manifest = pack_source(self.sources[0], rows, self.tokenizer, 2, 8)
        self.assertEqual([len(b) for b in blocks], [8, 8])
        self.assertEqual(manifest["rows"][0]["source_row_index"], 13)
        self.assertEqual(manifest["rows"][0]["used_token_count"], 16)
        self.assertGreater(manifest["rows"][0]["full_token_count"], 16)
        self.assertEqual(manifest["token_sha256"], token_hash(blocks[0] + blocks[1]))
        self.assertEqual((blocks, manifest), pack_source(self.sources[0], rows, self.tokenizer, 2, 8))

    def test_underfill_duplicate_row_and_invalid_token_rejected(self):
        row = {"instruction": "x", "output": "y"}
        with self.assertRaises(ValueError):
            pack_source(self.sources[0], [(0, row)], self.tokenizer, 100, 100)
        with self.assertRaises(ValueError):
            pack_source(self.sources[0], [(0, row), (0, row)], self.tokenizer, 100, 100)
        for invalid in [-1, True, 1.5, 2**32]:
            with self.assertRaises(ValueError):
                token_hash([invalid])

    def test_eval_split_or_mutable_revision_rejected(self):
        for changes in ({"split": "test"}, {"revision": "main"}):
            source = {**RECIPE["calibration"]["sources"][0], **changes}
            with self.assertRaises(ValueError):
                Source(**source)

    def test_all_sources_and_recipe_identity(self):
        recipe = copy.deepcopy(RECIPE)
        recipe["calibration"].update(sequences=3, sequence_length=8, total_tokens=24)
        inputs = {
            "alpaca": [(0, {"instruction": "a", "output": "b"})],
            "GSM8K": [(7, {"question": "c", "answer": "d"})],
            "CodeAlpaca": [(9, {"instruction": "e", "output": "f"})],
        }
        blocks, manifest = build_calibration(recipe, self.tokenizer, inputs)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(manifest["total_tokens"], 24)
        self.assertEqual([m["source"]["name"] for m in manifest["source_manifests"]], recipe["calibration"]["source_order"])
        self.assertEqual(manifest["source_manifests"][1]["rows"][0]["source_row_index"], 7)
        altered = copy.deepcopy(recipe)
        altered["model_revision"] = "f" * 40
        self.assertNotEqual(manifest["recipe_sha256"], build_calibration(altered, self.tokenizer, inputs)[1]["recipe_sha256"])
        with self.assertRaises(ValueError):
            build_calibration(recipe, self.tokenizer, {"alpaca": inputs["alpaca"]})
        recipe["calibration"]["total_tokens"] = 99
        with self.assertRaises(ValueError):
            build_calibration(recipe, self.tokenizer, inputs)


if __name__ == "__main__":
    unittest.main()
