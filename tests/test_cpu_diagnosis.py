import unittest
from scripts.lfm_cpu_diagnosis import assertions

class DiagnosticTests(unittest.TestCase):
    def test_preserves_assertions(self):
        text='def check(candidate):\n    print\n'+''.join(f'    assert candidate({i}) == {i}\n' for i in range(11))
        rows=assertions(text)
        self.assertEqual(len(rows),11)
        self.assertEqual(rows[5]['assertion'],'assert candidate(5) == 5')
        self.assertEqual(rows[5]['test'],'def check(candidate):\n    assert candidate(5) == 5\n')
    def test_setup_rejected(self):
        with self.assertRaises(ValueError): assertions('def check(candidate):\n    x=2\n    assert candidate(x)==x')
    def test_missing_rejected(self):
        with self.assertRaises(ValueError): assertions('def check(candidate):\n    assert candidate(1)==1')

if __name__=='__main__':unittest.main()
