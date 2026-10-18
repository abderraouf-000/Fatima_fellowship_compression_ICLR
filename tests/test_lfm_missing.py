import copy
import unittest
from scripts.lfm_seven_skip_worker import schedule, continuation_schedule

class MissingTests(unittest.TestCase):
    def test_exact_complement_and_preserve_cutoffs(self):
        methods=['unpruned','replaceability','reap','least_frequency']
        full=list(schedule(methods));saved=full[:50]
        row={'saved':[{'question_index':i,'condition':m,'stop_reason':'length'} for i,m in saved],
             'pending':[list(x) for x in full[50:]]}
        manifest={'domains':{'math':row}}
        self.assertEqual(continuation_schedule(methods,manifest,'math'),full[50:])
        bad=copy.deepcopy(manifest);bad['domains']['math']['pending'].append(list(saved[0]))
        with self.assertRaises(ValueError):continuation_schedule(methods,bad,'math')
        bad=copy.deepcopy(manifest);bad['domains']['math']['saved'].append(row['saved'][0])
        with self.assertRaises(ValueError):continuation_schedule(methods,bad,'math')

    def test_partial_question_order(self):
        methods=['unpruned','replaceability','reap','least_frequency']
        full=list(schedule(methods));saved=[x for x in full if x != (12,'reap')]
        manifest={'domains':{'math':{'saved':[{'question_index':i,'condition':m} for i,m in saved], 'pending':[[12,'reap']]}}}
        self.assertEqual(continuation_schedule(methods,manifest,'math'),[(12,'reap')])
