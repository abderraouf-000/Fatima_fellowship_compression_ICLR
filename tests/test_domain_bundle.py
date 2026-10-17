import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.lfm_domain_bundle import build_bundle
from scripts.lfm_bounded_canary import extract_final_answer
from src.mixed_domain_pruning.artifacts import save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash


class Tokenizer:
    chat_template = 'fixture'
    def apply_chat_template(self, messages, **kwargs): return messages[0]['content']+'<think>'
    def __call__(self, text, **kwargs): return {'input_ids':[1,2]}
    def decode(self, ids, **kwargs): return '</think>A<|im_end|>'


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {'conditions':['unpruned','replaceability','reap','least_frequency'],
                       'generation':dict(max_new_tokens=8192,do_sample=True,temperature=.1,top_k=50,top_p=1.,repetition_penalty=1.05)}
        self.prepared = {'domain':'science','chat_template_sha256':canonical_hash('fixture'),
                         'blocks':[], 'evaluation':[{'example':{'id':str(i),'prompt':f'Q{i}','answer':'A','raw':{}},'content_sha256':str(i)} for i in range(32)]}
        ph = canonical_hash(self.prepared)
        ch = canonical_hash(self.config)
        self.launch = {'sandbox_id':'fixture','config':{'domain':'science','protocol_sha256':ch,'source_files':{},'source_commit':'fixture'}}
        self.artifacts = {'status.json':{'domain':'science','prepared_sha256':ph,'protocol_sha256':ch,'status':'generation_complete','completed_blocks':512,'completed_responses':128},
                          'protocol.json':self.config,'data_identity.json':{k:v for k,v in self.prepared.items() if k!='blocks'},
                          'runtime.json':{'source_files':{},'torch':'2.14.1+cu130','transformers':'5.12.1'},
                          'generation.json':dict(self.config['generation'],eos_token_id=9),
                          'model.json':{'config':{}},'statistics.json':{},'masks.json':{}}
        for i in range(32):
            self.artifacts[f'prompt_{i:02d}.json']={'item_id':str(i),'rendered':f'Q{i}<think>','input_ids':[1,2]}
            for condition in self.config['conditions']:
                raw='</think>A<|im_end|>'
                self.artifacts[f'response_{i:02d}_{condition}.json']={'domain':'science','question_index':i,'item_id':str(i),'condition':condition,'seed':1234+i,'prepared_sha256':ph,'evaluation_content_sha256':str(i),'input_token_sha256':token_hash([1,2]),'output_ids':[3,9],'output_tokens':2,'stop_reason':'eos','raw_text':raw,'parsed':extract_final_answer(raw,truncated=False)}

    def build(self):
        for name,value in self.artifacts.items(): save_checkpoint(self.root/name,value)
        # Prepared-data validation has its own real 512x1028 tests. This fixture
        # isolates admission's response/prompt/source binding without model/data.
        with patch('scripts.lfm_domain_bundle.verify_prepared',return_value=True), patch('scripts.lfm_domain_bundle.verify_scoring',return_value=True):
            return build_bundle(self.root,self.prepared,self.config,self.launch,Tokenizer())

    def test_complete(self):
        result=self.build()
        self.assertEqual(len(result['cases']),128)
        digest=result.pop('bundle_sha256')
        self.assertEqual(digest,canonical_hash(result))

    def test_partial_refused(self):
        self.artifacts['status.json']['completed_responses']=127
        with self.assertRaises(ValueError): self.build()

    def test_swapped_question(self):
        self.artifacts['response_00_unpruned.json']['item_id']='1'
        with self.assertRaises(ValueError): self.build()

    def test_changed_raw(self):
        self.artifacts['response_00_unpruned.json']['raw_text']='forged'
        with self.assertRaises(ValueError): self.build()

    def test_changed_test(self):
        self.artifacts['data_identity.json']=copy.deepcopy(self.artifacts['data_identity.json'])
        self.artifacts['data_identity.json']['evaluation'][0]['example']['raw']={'test':'changed'}
        with self.assertRaises(ValueError): self.build()

    def test_missing_response(self):
        del self.artifacts['response_00_unpruned.json']
        with self.assertRaises(ValueError): self.build()

    def test_wrong_source(self):
        self.artifacts['runtime.json']['source_files']={'scripts/changed.py':'wrong'}
        with self.assertRaises(ValueError): self.build()

    def test_bad_parse(self):
        self.artifacts['response_00_unpruned.json']['parsed']['final_text']='B'
        with self.assertRaises(ValueError): self.build()

if __name__=='__main__': unittest.main()
