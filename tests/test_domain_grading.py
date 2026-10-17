import unittest
from scripts.lfm_domain_grading import score,entity_set


def response(text, item="x"):
    return {"item_id":item,"stop_reason":"eos","parsed":{"status":"complete","final_text":text}}


class DomainGradingTests(unittest.TestCase):
    def test_choice_not_last_number(self):
        e={"id":"x","raw":{},"answer":"B"}
        self.assertTrue(score("commonsense",e,response("B"))["passed"])
        self.assertFalse(score("commonsense",e,response("B or C"))["passed"])

    def test_truncation_not_success(self):
        r=response("B");r["stop_reason"]="length"
        self.assertFalse(score("commonsense",{"id":"x","raw":{},"answer":"B"},r)["passed"])

    def test_ner_micro_counts(self):
        e={"id":"x","raw":{"tokens":["John","walked"],"ner_tags":[1,0]}}
        out=score("entity_extraction",e,response('[{"start":0,"end":1,"type":"PER"}]'))
        self.assertEqual((out["tp"],out["fp"],out["fn"]),(1,0,0))
        self.assertFalse(score("entity_extraction",e,response("bad"))["passed"])

    def test_bfcl_good_bad(self):
        e={"id":"x","raw":{"function":[{"name":"math.area","parameters":{"type":"dict","properties":{"base":{"type":"integer"}},"required":["base"]}}],"ground_truth":[{"math.area":{"base":[10]}}]}}
        self.assertTrue(score("tool_calling",e,response('<functioncall> {"name":"math.area","arguments":{"base":10}}'))["passed"])
        self.assertFalse(score("tool_calling",e,response('<functioncall> {"name":"math.area","arguments":{"base":9}}'))["passed"])

    def test_math_equivalence(self):
        e={"id":"x","raw":{},"answer":"\\frac{1}{2}"}
        self.assertTrue(score("math",e,response("\\boxed{0.5}"))["passed"])
        self.assertFalse(score("math",e,response("\\boxed{2}"))["passed"])

    def test_ifeval_keywords(self):
        e={"id":"x","raw":{"key":1,"prompt":"Use apple.","instruction_id_list":["keywords:existence"],"kwargs":[{"keywords":["apple"]}]}}
        self.assertTrue(score("instruction_following",e,response("apple"))["passed"])
        self.assertFalse(score("instruction_following",e,response("orange"))["passed"])

    def test_generated_code_never_runs_locally(self):
        with self.assertRaises(RuntimeError):
            score("coding",{"id":"x","raw":{}},response("raise Exception('must not execute')"))


if __name__=="__main__":unittest.main()
