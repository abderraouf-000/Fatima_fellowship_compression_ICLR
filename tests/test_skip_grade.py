import unittest
from scripts.lfm_skip_grade import validate
from src.mixed_domain_pruning.calibration import canonical_hash

def fixture():
    cases=[]
    for d in ('coding','tool_calling'):
        e={'id':d,'raw':{'test':'fixed fixture only'}}
        for c in ('unpruned','replaceability','reap','least_frequency'):
            r={'domain':d,'condition':c,'item_id':d,'example_sha256':canonical_hash(e),'reasoning_end_prefilled':True}
            cases.append({'example':e,'response':r,'response_sha256':canonical_hash(r)})
    j={'kind':'skip_matched_correctness_v1','cases':cases};j['job_sha256']=canonical_hash(j);return j

class SkipGradeTests(unittest.TestCase):
    def test_complete(self):self.assertEqual(len(validate(fixture())),8)
    def test_corrupt(self):
        j=fixture();j['cases'][0]['example']['id']='changed'
        with self.assertRaises(ValueError):validate(j)
    def test_missing(self):
        j=fixture();j['cases'].pop();j['job_sha256']=canonical_hash({k:v for k,v in j.items() if k!='job_sha256'})
        with self.assertRaises(ValueError):validate(j)
    def test_duplicate(self):
        j=fixture();j['cases'][1]=j['cases'][0];j['job_sha256']=canonical_hash({k:v for k,v in j.items() if k!='job_sha256'})
        with self.assertRaises(ValueError):validate(j)

if __name__=='__main__':unittest.main()
