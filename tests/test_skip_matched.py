import unittest
from scripts.lfm_skip_matched import skip_prompt,parse_skipped

class Tokenizer:
    def apply_chat_template(self,*args,**kw):return 'user Q assistant\n<think>'

class SkipTests(unittest.TestCase):
    def test_only_append(self):
        native,skip=skip_prompt(Tokenizer(),{'prompt':'Q'})
        self.assertEqual(skip,native+'</think>\n')
    def test_complete(self):
        self.assertEqual(parse_skipped('answer<|im_end|>','eos')['final_text'],'answer')
        self.assertEqual(parse_skipped('answer<|im_end|>','eos')['status'],'complete')
    def test_truncated(self):self.assertEqual(parse_skipped('answer','length')['status'],'truncated_final')
    def test_regenerated_reasoning_is_not_success(self):self.assertEqual(parse_skipped('thinking</think>answer','eos')['status'],'ambiguous_reasoning_end')

if __name__=='__main__':unittest.main()
