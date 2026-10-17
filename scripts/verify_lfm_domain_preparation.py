"""Read-only remote evidence retrieval; local checks before any GPU allocation."""
import concurrent.futures
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_domains import PREP,DATA_VOLUME
from scripts.lfm_domain_worker import verify_prepared
from src.mixed_domain_pruning.artifacts import save_checkpoint,read_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


def main():
    import modal
    config=json.loads((ROOT/"configs/lfm_seven_domains_screen.json").read_text())
    volume=modal.Volume.from_name(DATA_VOLUME,version=2)
    def check(domain):
        raw=b"".join(volume.read_file(f"/prepared/{domain}/prepared.json"))
        if len(raw)>16*1024**2:raise ValueError("Prepared artifact too large")
        envelope=json.loads(raw)
        data=envelope["payload"]
        if canonical_hash(data)!=envelope["payload_sha256"]:raise ValueError("Remote checksum mismatch")
        verify_prepared(data,config,domain)
        rows=data["calibration_rows"]
        if sum(r["used_tokens"] for r in rows)!=526336 or len({r["row_index"] for r in rows})!=len(rows):
            raise ValueError("Calibration provenance count mismatch")
        for key in ("calibration_source","evaluation_source"):
            source=data[key]
            expected=config["dataset_revisions"].get(source["dataset"])
            if source["dataset"]=="eriktks/conll2003":expected="ce85b39f9dd99f552d0739d456814e95fb6a39b0"
            if source["dataset"]=="BFCL_v4_simple_python":expected="6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
            if source["revision"]!=expected:raise ValueError("Unpinned data source")
        path=PREP/"prepared"/(domain+".json")
        if path.exists():
            if read_checkpoint(path)[1]!=envelope["payload_sha256"]:raise ValueError("Local evidence differs")
        else:save_checkpoint(path,data)
        return domain,{"status":"prepared","prepared_sha256":envelope["payload_sha256"],"calibration_tokens":526336,
            "calibration_rows":len(rows),"evaluation_ids":[x["id"] for x in data["evaluation"]],"source_files":{"calibration":data["calibration_source"],"evaluation":data["evaluation_source"]}}
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        results=dict(pool.map(check,[d["id"] for d in config["domains"]]))
    report={"protocol_sha256":canonical_hash(config),"domains":results,"all_seven_verified":True}
    save_checkpoint(PREP/"preparation_verified.json",report)
    print(json.dumps({"all_seven_verified":True,"domains":{k:{"tokens":v["calibration_tokens"],"questions":len(v["evaluation_ids"])} for k,v in results.items()}},indent=2))


if __name__=="__main__":main()
