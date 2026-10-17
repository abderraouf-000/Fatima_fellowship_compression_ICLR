import unittest
from scripts.lfm_skip_extraction import extract

class ExtractionTests(unittest.TestCase):
    def test_single_code_unmodified(self):
        code='def f():\n    return missing_name'
        self.assertEqual(extract('coding','Explanation\n```python\n'+code+'\n```\nEnd'),code)
    def test_multiple_blocks_rejected(self):
        with self.assertRaises(ValueError): extract('coding','```python\nx=1\n```\n```python\nx=2\n```')
    def test_json_wrapper(self):
        self.assertEqual(extract('tool_calling','<functioncall>{"name":"api.f","arguments":{"year":0}}</functioncall>'),'<functioncall>{"name": "api.f", "arguments": {"year": 0}}')
    def test_native_call(self):
        self.assertEqual(extract('tool_calling','<|tool_call_start|>[api.f(year=1940)]<|tool_call_end|>'),'<functioncall>{"name": "api.f", "arguments": {"year": 1940}}')
    def test_nonliteral_rejected(self):
        for body in ('[api.f(year=g())]','[api.f(**d)]','[api.f(year=1),api.g()]','[api.f(year=1,year=2)]'):
            with self.assertRaises((ValueError,SyntaxError)): extract('tool_calling','<|tool_call_start|>'+body+'<|tool_call_end|>')

if __name__=='__main__': unittest.main()
