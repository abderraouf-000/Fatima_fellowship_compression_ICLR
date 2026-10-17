"""Read current domain status; never launches, retries or terminates resources."""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_domains import PREP
from src.mixed_domain_pruning.artifacts import read_checkpoint,save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


def main():
    import modal
    ledger=read_checkpoint(PREP/"new_study_ledger.json")[0]
    records=[(k,v) for k,v in ledger["reservations"].items() if k.startswith("generate:")]
    def check(pair):
        key,record=pair
        domain=record["config"]["domain"]
        result={"domain":domain,"sandbox_id":record.get("sandbox_id"),"submitted_status":record["status"]}
        if not result["sandbox_id"]:return result
        try:
            result["exit_code"]=modal.Sandbox.from_id(result["sandbox_id"]).poll()
            volume=modal.Volume.from_name(f"lfm-domain-{domain}-20261018",version=2)
            envelope=json.loads(b"".join(volume.read_file("/run/status.json")))
            if canonical_hash(envelope["payload"])!=envelope["payload_sha256"]:raise ValueError("Invalid remote status checksum")
            result["progress"]=envelope["payload"]
        except Exception as error:
            result["read_error"]=repr(error)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool: results=list(pool.map(check,records))
    snapshot={"checked_epoch":time.time(),"domains":results,"new_study_reserved_usd":sum(float(r["reserved_usd"]) for r in ledger["reservations"].values())}
    path=PREP/"latest_status.json"
    previous=read_checkpoint(path)[1] if path.exists() else None
    save_checkpoint(path,snapshot,expected_previous_sha256=previous)
    print(json.dumps(snapshot,indent=2))


if __name__=="__main__":main()
