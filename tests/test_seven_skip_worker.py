import inspect
import unittest
from scripts import lfm_seven_skip_worker as worker
from scripts.lfm_domain_worker import schedule
from scripts.lfm_skip_matched import parse_skipped

class SevenSkipTests(unittest.TestCase):
    def test_no_recalibration(self):
        source=inspect.getsource(worker.run)
        self.assertNotIn('collect_batch(',source)
        self.assertNotIn('build_pruning_masks(',source)
        self.assertIn('verify_scoring(',source)
        self.assertIn('skip_prompt(tokenizer,example)',source)
        self.assertIn('parse_skipped(raw,stop)',source)
    def test_schedule(self):
        conditions=['unpruned','replaceability','reap','least_frequency']
        pairs=list(schedule(conditions))
        self.assertEqual(len(set(pairs)),128)
        self.assertEqual({i for i,c in pairs},set(range(32)))
        self.assertEqual([c for i,c in pairs if i==1],conditions[1:]+conditions[:1])
    def test_truncation_not_success(self):
        self.assertNotEqual(parse_skipped('answer','length')['status'],'complete')

if __name__=='__main__':unittest.main()
