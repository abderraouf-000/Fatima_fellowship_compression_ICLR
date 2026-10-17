"""Read-only provider check and checksummed recovery for the $160 phase."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_seven_skip import PREP
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

def main():
    import modal
    ledger=read_checkpoint(PREP/'ledger.json')[0];destination=PREP/'recovered'/str(time.time_ns())
    def recover(pair):
        domain,r=pair
        if not r.get('sandbox_id'):return {'domain':domain,'status':r['status'],'error':r.get('error')}
        sandbox=modal.Sandbox.from_id(r['sandbox_id']);exit_code=sandbox.poll()
        volume=modal.Volume.from_name(r['volume'],version=2);files={};status=None;total=0
        try:
            for entry in volume.iterdir('/run',recursive=False):
                name=Path(entry.path).name
                if not name.endswith('.json'):continue
                if entry.size>16*1024**2 or len(files)>180:raise ValueError('Unexpected artifact size/count')
                raw=bytearray()
                for chunk in volume.read_file(entry.path):
                    raw.extend(chunk)
                    if len(raw)>16*1024**2:raise ValueError('Oversized artifact')
                total+=len(raw)
                if total>160*1024**2:raise ValueError('Oversized bundle')
                e=json.loads(raw)
                if e['schema_version']!=1 or canonical_hash(e['payload'])!=e['payload_sha256']:raise ValueError('Checksum failure')
                files[name]=save_checkpoint(destination/domain/name,e['payload'])
                if name=='status.json':status=e['payload']
        except Exception as error:
            return {'domain':domain,'sandbox_id':r['sandbox_id'],'exit_code':exit_code,'state':status,'files':files,'recovery_error':repr(error)}
        return {'domain':domain,'sandbox_id':r['sandbox_id'],'exit_code':exit_code,'state':status,'files':files}
    with ThreadPoolExecutor(max_workers=7) as pool:results=list(pool.map(recover,ledger['reservations'].items()))
    report={'observed_epoch':time.time(),'directory':str(destination),'domains':results}
    save_checkpoint(destination/'recovery.json',report)
    p=PREP/'latest_status.json';previous=read_checkpoint(p)[1] if p.exists() else None
    save_checkpoint(p,report,expected_previous_sha256=previous)
    print(json.dumps({'directory':str(destination),'domains':[{k:v for k,v in r.items() if k!='files'} for r in results]}))

if __name__=='__main__':main()
