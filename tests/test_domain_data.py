import unittest
from scripts.lfm_domain_data import entities, format_row, normalize, shingles


class DomainDataTests(unittest.TestCase):
    def test_ner_boundaries(self):
        row = {"tokens": ["John", "Smith", "at", "Acme", "Corp"], "ner_tags": [1,2,0,3,4]}
        self.assertEqual(entities(row), [{"start":0,"end":2,"type":"PER"}, {"start":3,"end":5,"type":"ORG"}])
        self.assertIn('"start":0', format_row("entity_extraction", row, 0, True)["answer"])

    def test_ner_empty(self):
        self.assertEqual(entities({"ner_tags":[0,0]}), [])

    def test_glaive_only_first_turn(self):
        row = {"system":"Tools", "chat":'USER: weather? ASSISTANT: <functioncall> {"name":"weather","arguments":{}} <|endoftext|>FUNCTION RESPONSE: sunny USER: thank you ASSISTANT: hello'}
        item = format_row("tool_calling", row, 1, True)
        self.assertEqual(item["content"], "weather?")
        self.assertNotIn("sunny", item["answer"])
        self.assertNotIn("thank you", item["prompt"])

    def test_glaive_not_a_call_excluded(self):
        self.assertIsNone(format_row("tool_calling", {"system":"", "chat":"USER: hi ASSISTANT: hello"}, 1, True))

    def test_choice_labels(self):
        h = format_row("commonsense", {"ctx":"Situation", "endings":["one","two","three","four"], "label":"2"}, 4)
        self.assertEqual(h["answer"], "C")
        a = format_row("science", {"question":"Q", "choices":{"label":["1","2"],"text":["a","b"]},"answerKey":"2"}, 4)
        self.assertEqual(a["answer"], "2")

    def test_ifeval_prompt_unchanged(self):
        r = {"key":8,"prompt":"Write exactly three words.","instruction_id_list":["length_constraints:number_words"]}
        self.assertEqual(format_row("instruction_following", r, 0)["prompt"], r["prompt"])

    def test_overlap_normalization(self):
        self.assertEqual(normalize("Hello, WORLD!"), "hello world")
        self.assertEqual(len(shingles(" ".join(str(i) for i in range(14)))), 2)


if __name__ == "__main__":
    unittest.main()
