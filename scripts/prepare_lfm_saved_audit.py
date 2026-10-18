"""Freeze the maximal matched prefix of one saved snapshot; no answer execution."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import launch_lfm_domains as base
from scripts.lfm_domain_bundle import build_bundle
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint

def main():
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser();p.add_argument('domain');p.add_argument('snapshot');p.add_argument('--cohort',choices=['initial','final'],default='initial');a=p.parse_args()
    phase=base.PREP/'seven_skip_160';directory=Path(a.snapshot)/a.domain
    if a.cohort == 'final':
        recovery=read_checkpoint(Path(a.snapshot)/'recovery.json')[0]
        row=next(x for x in recovery['domains'] if x['domain']==a.domain)
        if row['exit_code'] is None or row.get('recovery_error'):
            raise ValueError('Final grading requires terminal, recovered job')
        responses=sum(name.startswith('response_') for name in row['files'])
        if responses != row['state']['completed_responses']:
            raise ValueError('Final response count does not match status')
    indices=[]
    for i in range(32):
        if all((directory/f'response_{i:02d}_{m}.json').exists() for m in ['unpruned','replaceability','reap','least_frequency']):indices.append(i)
        else:break
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    ledger=read_checkpoint(phase/'ledger.json')[0];prepared=read_checkpoint(base.PREP/'prepared'/f'{a.domain}.json')[0]
    tokenizer=AutoTokenizer.from_pretrained(config['model_id'],revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    launch={'sandbox_id':ledger['reservations'][a.domain]['sandbox_id'],'config':dict(ledger['source'],domain=a.domain,protocol_sha256=read_checkpoint(phase/'manifest.json')[0]['original_protocol_sha256'])}
    bundle=build_bundle(directory,prepared,config,launch,tokenizer,skip_manifest=read_checkpoint(phase/'manifest.json')[0],audit_indices=indices)
    suffix='' if a.cohort == 'initial' else '_final'
    save_checkpoint(phase/f'audit_{a.domain}{suffix}_bundle.json',bundle)
    print(json.dumps({'domain':a.domain,'matched_questions':len(indices),'cases':len(bundle['cases']),'snapshot':str(directory)}))

if __name__=='__main__':main()
