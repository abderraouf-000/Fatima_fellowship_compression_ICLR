"""Admit one terminal continuation domain without rerunning or repairing answers."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_missing import PREP, OLD, base
from scripts.lfm_missing_admission import verify_saved, validate_manifest
from scripts.lfm_domain_bundle import build_bundle
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint


def prepare(domain):
    from transformers import AutoTokenizer
    manifest,mh=read_checkpoint(PREP/'manifest.json')
    ledger,_=read_checkpoint(PREP/'ledger.json')
    if mh != ledger['manifest_sha256']:
        raise ValueError('Manifest/ledger mismatch')
    verify_saved(manifest, domain)
    recovery,_=read_checkpoint(PREP/'latest_status.json')
    row=next(x for x in recovery['domains'] if x['domain']==domain)
    partial = None
    if row.get('recovery_error') or row['exit_code'] not in (0, 1):
        raise ValueError('Domain is not successfully complete; preserve partials')
    if row['sandbox_id'] != ledger['reservations'][domain]['sandbox_id']:
        raise ValueError('Wrong sandbox')
    directory=Path(recovery['directory'])/domain
    for name,digest in row['files'].items():
        if read_checkpoint(directory/name)[1] != digest:
            raise ValueError('Recovery artifact changed')
    if row['exit_code'] == 1:
        state = read_checkpoint(directory/'status.json')[0]
        schedule = list(validate_manifest(manifest, domain))
        names = {n for n in row['files'] if n.startswith('response_')}
        saved = [p for p in schedule if f'response_{p[0]:02d}_{p[1]}.json' in names]
        if len(saved) != len(names) or state['completed_responses'] != len(saved):
            raise ValueError('Terminal response coverage mismatch')
        partial = {'exit_code':1, 'status':state['status'], 'saved_pairs':[list(x) for x in saved],
                   'missing_pairs':[list(x) for x in schedule if x not in saved],
                   'recovery_sha256':read_checkpoint(PREP/'latest_status.json')[1]}
    config=json.loads((ROOT/'configs/lfm_seven_domains_screen.json').read_text())
    phase=read_checkpoint(OLD/'manifest.json')[0]
    prepared=read_checkpoint(base.PREP/'prepared'/f'{domain}.json')[0]
    tokenizer=AutoTokenizer.from_pretrained(config['model_id'], revision=config['model_revision'],local_files_only=True,trust_remote_code=False)
    launch={'sandbox_id':row['sandbox_id'],'config':dict(ledger['source'],domain=domain,protocol_sha256=phase['original_protocol_sha256'])}
    bundle=build_bundle(directory,prepared,config,launch,tokenizer,skip_manifest=phase,continuation=manifest,partial_terminal=partial)
    path=PREP/f'grading_{domain}_bundle.json'
    if path.exists():
        if read_checkpoint(path)[0] != bundle:
            raise ValueError('Previously frozen bundle differs')
    else:
        save_checkpoint(path,bundle)
    print(json.dumps({'domain':domain,'cases':len(bundle['cases']),'bundle_sha256':bundle['bundle_sha256']}))
    return bundle


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain',choices=['coding','math','instruction_following','science'])
    prepare(p.parse_args().domain)
