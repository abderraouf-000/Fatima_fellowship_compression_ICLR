"""Recover small diagnostic artifacts, without cloud mutation or answer execution."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_domains import PREP
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash

def main():
    import modal
    ledger=read_checkpoint(PREP/'new_study_ledger.json')[0]
    record=ledger['reservations']['skip_matched:coding_tool_v1']
    sandbox=modal.Sandbox.from_id(record['sandbox_id'])
    volume=modal.Volume.from_name('lfm-skip-matched-20261018',version=2)
    destination=PREP/'skip_recovered'/str(time.time_ns());files={}
    for entry in volume.iterdir('/run',recursive=False):
        name=Path(entry.path).name
        if not name.endswith('.json'):continue
        if entry.size>2*1024**2 or len(files)>15:raise ValueError('Unexpected artifact size/count')
        raw=bytearray()
        for chunk in volume.read_file(entry.path):
            raw.extend(chunk)
            if len(raw)>2*1024**2:raise ValueError('Oversized file')
        e=json.loads(raw)
        if canonical_hash(e['payload'])!=e['payload_sha256']:raise ValueError('Corrupt remote artifact')
        files[name]=save_checkpoint(destination/name,e['payload'])
    report={'directory':str(destination),'exit_code':sandbox.poll(),'files':files}
    save_checkpoint(destination/'recovery.json',report)
    p=PREP/'skip_latest_recovery.json';prev=read_checkpoint(p)[1] if p.exists() else None
    save_checkpoint(p,report,expected_previous_sha256=prev)
    print(json.dumps(report))

if __name__=='__main__':main()
