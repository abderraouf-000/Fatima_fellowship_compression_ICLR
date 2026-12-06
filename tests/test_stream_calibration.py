"""Tiny random-model equivalence of storage-only changes; not pretrained quality."""
import copy
import sys
import types
import unittest
from unittest.mock import patch
import torch

class StreamTests(unittest.TestCase):
 def test_exact_statistics_and_router_logits(self):
  # Dataset loading is deliberately bypassed with identical supplied token batches.
  stub=types.ModuleType('datasets');stub.load_dataset=lambda *a,**k:None;stub.concatenate_datasets=lambda *a,**k:None
  with patch.dict(sys.modules,{'datasets':stub}):
   import src.model_utils as mu
   import src.adapters.model_adapter as ma
   mu.calib_device='cpu';ma.calib_device='cpu'
   from transformers import Qwen3MoeConfig,Qwen3MoeForCausalLM
   from src.adapters.QwenMoEAdapter import QwenMoEAdapter,Qwen3MoeCustomSparseMoeBlock
   import src.adapters.OLMoEAdapter as om
   om.calib_device='cpu'
   from src.calibration import load_calibs as original
   from replication.stream_calibration import load_calibs as streamed
   torch.manual_seed(123)
   config=Qwen3MoeConfig(vocab_size=32,hidden_size=16,intermediate_size=24,moe_intermediate_size=8,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,num_experts=4,num_experts_per_tok=2,head_dim=8,attn_implementation='eager')
   first=Qwen3MoeForCausalLM(config).half();second=copy.deepcopy(first)
   batches=[torch.randint(0,32,(1,n)) for n in (3,5,4)]
   def adapter(model):
    a=QwenMoEAdapter(model);a.calibs=batches
    for i in range(2):
     a.replace_OMoEExperts(i,explainability_calculation_method='subspace_explainability')
     model.model.layers[i].mlp.__class__=Qwen3MoeCustomSparseMoeBlock
    return a
   a,b=adapter(first),adapter(second)
   left=original(a,3,1,target_layers=[0,1]);right=streamed(b,3,1,target_layers=[0,1])
   for i in range(2):
    self.assertTrue(torch.equal(torch.cat(left[0][i]),torch.cat(right[0][i])))
    x=first.model.layers[i].mlp.experts.get_reap_statistics();y=second.model.layers[i].mlp.experts.get_reap_statistics()
    def equal(x,y):
     if isinstance(x,torch.Tensor):self.assertTrue(torch.equal(x,y))
     elif isinstance(x,dict):
      self.assertEqual(x.keys(),y.keys())
      for key in x:equal(x[key],y[key])
     elif isinstance(x,list):
      self.assertEqual(len(x),len(y))
      for a,b in zip(x,y):equal(a,b)
     else:self.assertEqual(x,y)
    equal(x,y)
    self.assertEqual(torch.cat(right[1][i]).numel(),0)
if __name__=='__main__':unittest.main()
