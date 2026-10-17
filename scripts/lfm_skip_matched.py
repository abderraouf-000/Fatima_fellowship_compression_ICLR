"""Eight-output diagnostic. Reuse calibration; only prefill reasoning end."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash,token_hash
from scripts.lfm_domain_bundle import verify_scoring
from scripts.lfm_domain_worker import verify_prepared,Store
from scripts.lfm_bounded_canary import extract_final_answer


def skip_prompt(tokenizer, example):
    native=tokenizer.apply_chat_template([{'role':'user','content':example['prompt']}],tokenize=False,add_generation_prompt=True)
    if not native.endswith('<think>') or '</think>' in native:
        raise ValueError('Expected unmodified native open reasoning prompt')
    return native,native+'</think>\n'


def parse_skipped(raw,stop):
    # The boundary comes from input, never mislabel it as generated text.
    result=extract_final_answer('</think>'+raw,truncated=stop!='eos')
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--deadline-epoch',type=float,required=True)
    args=parser.parse_args()
    if not 0<args.deadline_epoch-time.time()<=9000: raise ValueError('Invalid deadline')
    manifest=read_checkpoint('/reuse/manifest.json')[0]
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    if manifest['protocol_sha256']!=canonical_hash(config):raise ValueError('Protocol mismatch')
    store=Store('/results/run')
    state={'phase':'loading','completed_responses':0,'planned_responses':8,'manifest_sha256':canonical_hash(manifest)}
    def status(**kw):
        state.update(kw,updated_epoch=time.time());store.write('status.json',state);print(json.dumps(state),flush=True)
    status(); store.write('manifest.json',manifest)
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig,StoppingCriteria,StoppingCriteriaList
    from src.mixed_domain_pruning.lfm_scoring import apply_lfm_pruning
    from scripts.lfm_protocol_pilot import fresh_generation_config,isolated_generation_defaults
    if torch.__version__!='2.14.1+cu130' or transformers.__version__!='5.12.1':raise ValueError('Runtime mismatch')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tokenizer=AutoTokenizer.from_pretrained(config['model_id'],revision=config['model_revision'],token=False,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(config['model_id'],revision=config['model_revision'],dtype=torch.bfloat16,device_map='cuda:0',token=False,trust_remote_code=False,attn_implementation='sdpa',experts_implementation='eager').eval()
    if model.config._commit_hash!=config['model_revision']:raise ValueError('Wrong model')
    generation=fresh_generation_config(model.generation_config,GenerationConfig)
    for key in ('max_new_tokens','do_sample','temperature','top_k','top_p','repetition_penalty'):setattr(generation,key,config['generation'][key])
    store.write('generation.json',generation.to_dict())
    for domain in manifest['domains']:
        prepared,ph=read_checkpoint(f'/reuse/{domain}/prepared.json')
        statistics,sh=read_checkpoint(f'/reuse/{domain}/statistics.json')
        masks,mh=read_checkpoint(f'/reuse/{domain}/masks.json')
        oldmodel=read_checkpoint(f'/reuse/{domain}/model.json')[0]
        verify_prepared(prepared,config,domain)
        verify_scoring(oldmodel['config'],statistics,masks,prepared,config)
        if canonical_hash(model.config.to_dict())!=canonical_hash(oldmodel['config']):raise ValueError('Loaded model config differs')
        frozen=manifest['domains'][domain]
        if (ph,sh,mh)!=(frozen['prepared_sha256'],frozen['statistics_sha256'],frozen['masks_sha256']):raise ValueError('Reused artifacts changed')
        example=prepared['evaluation'][0]['example']
        if canonical_hash(example)!=frozen['example_sha256']:raise ValueError('Frozen question changed')
        native,rendered=skip_prompt(tokenizer,example)
        inputs=tokenizer(rendered,add_special_tokens=False,return_tensors='pt').to('cuda')
        store.write(f'prompt_{domain}.json',{'example':example,'native':native,'rendered':rendered,'input_ids':inputs.input_ids[0].tolist(),'reasoning_end_prefilled':True})
        for condition in config['conditions']:
            if args.deadline_epoch-time.time()<960:raise TimeoutError('No time for another bounded response')
            status(phase='generation',domain=domain,condition=condition)
            torch.manual_seed(1234);torch.cuda.manual_seed_all(1234)
            began=time.monotonic()
            class Bound(StoppingCriteria):
                stopped=False
                def __call__(self,input_ids,scores,**kwargs):
                    self.stopped=time.monotonic()-began>=900 or time.time()>=args.deadline_epoch-60
                    return self.stopped
            bound=Bound()
            removed={int(k):tuple(v) for k,v in masks['masks'].get(condition,{}).items()}
            context=nullcontext() if condition=='unpruned' else apply_lfm_pruning(model.model,removed)
            with context,torch.inference_mode(),isolated_generation_defaults(model,generation):
                out=model.generate(**inputs,generation_config=generation,stopping_criteria=StoppingCriteriaList([bound]))
            ids=out[0,inputs.input_ids.shape[1]:].tolist()
            eos=generation.eos_token_id if isinstance(generation.eos_token_id,list) else [generation.eos_token_id]
            stop='eos' if ids and ids[-1] in eos else ('time' if bound.stopped else 'length')
            raw=tokenizer.decode(ids,skip_special_tokens=False)
            response={'domain':domain,'condition':condition,'item_id':example['id'],'output_ids':ids,'raw_text':raw,'parsed':parse_skipped(raw,stop),'stop_reason':stop,'output_tokens':len(ids),'elapsed_seconds':time.monotonic()-began,'seed':1234,'prepared_sha256':ph,'masks_sha256':mh,'example_sha256':canonical_hash(example),'input_token_sha256':token_hash(inputs.input_ids[0].tolist()),'reasoning_end_prefilled':True,'extraction_boundary_source':'input_prefill'}
            store.write(f'response_{domain}_{condition}.json',response)
            state['completed_responses']+=1;status()
    status(phase='generation_complete',correctness='separate_isolated_cpu_pending')


if __name__=='__main__':main()
