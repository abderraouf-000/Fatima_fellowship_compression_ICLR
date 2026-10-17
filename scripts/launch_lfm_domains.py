"""Explicit bounded dispatch for the newly authorized seven-domain study.

The old $200 ledger is never modified. New reservations retain every attempt,
including failures; no ambiguous create is retried. Default only prints a quote.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.budget import ResourceQuote

PREP = ROOT.parent / "experiment_preparation/lfm_seven_domains_2026-10-18"
IMAGE = "im-kkPBL08aPkFveTcQeaBiHv"
APP = "lfm-seven-domains-20261018"
DATA_VOLUME = "lfm-seven-domain-data-20261018"
MODAL = "/Users/tausifiqbal/Library/Python/3.13/bin/modal"
CAP = Decimal("1450")


def files():
    return sorted(str(p.relative_to(ROOT)) for base in ("scripts", "src", "tests", "configs")
                  for p in (ROOT / base).rglob("*") if p.is_file() and p.suffix in (".py", ".json"))


def verify_source():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    upstream = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/mixed-domain-experiment"], cwd=ROOT, text=True).split()[0]
    if upstream != commit:
        raise ValueError("Source must be pushed before launch")
    hashes = {}
    for name in files():
        actual = (ROOT / name).read_bytes()
        committed = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT)
        if actual != committed:
            raise ValueError("Uncommitted launch source: " + name)
        hashes[name] = hashlib.sha256(actual).hexdigest()
    return {"source_commit":commit, "source_files":hashes}


def quote(rates, gpu):
    return ResourceQuote(gpu_count=int(gpu), cpu_cores=4, memory_gib=96 if gpu else 16,
        max_runtime_seconds=86400 if gpu else 1800, max_idle_seconds=60,
        max_attempts=1,max_containers=1,gpu_hour_usd=rates["gpu_hour_cost_a100_80gb"],
        cpu_core_hour_usd=rates["cpu_hour_cost_sandbox"],memory_gib_hour_usd=rates["mem_gib_hour_cost_sandbox"],
        storage_gib="0.15",storage_retention_seconds=31*86400,
        storage_gib_hour_usd=Decimal(rates["volume_storage_gib_month_cost"])/Decimal(28*24),
        fixed_cost_usd="2",buffer_fraction="0.5",price_source="modal billing rates --json at dispatch",
        resource_bounds_reference="One existing-image Sandbox; hard CPU/RAM and provider whole lifetime; no retries, child jobs, image build or credit purchase; <=0.15GiB results, <=31day retention; ephemeral model cache.")


def reserve(key, config, amount):
    PREP.mkdir(parents=True,exist_ok=True)
    path=PREP/"new_study_ledger.json"
    if path.exists():
        ledger,digest=read_checkpoint(path)
    else:
        ledger={"cap_usd":str(CAP),"authorization":"User explicitly waived former budget restriction and requested seven parallel LFM domain runs on 2026-10-18; this bounded new ledger does not refund or reset historical reservations.","prior_ledger":"../abderrouf_handoff_2026-10-15/budget.json","reservations":{}}
        digest=None
    if key in ledger["reservations"]:
        raise ValueError("Attempt already reserved: recover, never resubmit")
    used=sum(Decimal(r["reserved_usd"]) for r in ledger["reservations"].values())
    if used+amount>CAP:
        raise ValueError("New-study safety ceiling exceeded")
    ledger["reservations"][key]={"reserved_usd":str(amount),"config":config,"status":"reserved_before_create","reserved_epoch":time.time()}
    save_checkpoint(path,ledger,expected_previous_sha256=digest)


def record(key, **values):
    path=PREP/"new_study_ledger.json"
    ledger,digest=read_checkpoint(path)
    ledger["reservations"][key].update(values)
    save_checkpoint(path,ledger,expected_previous_sha256=digest)


def entry(stage, domain, deadline):
    command = ("scripts/lfm_domain_data.py" if stage=="prepare" else "scripts/lfm_domain_data.py --repair-tool-only") if stage!="generate" else f"scripts/lfm_domain_worker.py --domain {domain} --deadline-epoch {deadline}"
    return ("set -eu\n"
        "if [ -x /.uv/.venv/bin/python ]; then DOMAIN_PY=/.uv/.venv/bin/python; else DOMAIN_PY=$(command -v python); fi\n"
        "if [ -x /.uv/uv ]; then\n"
        ' /.uv/uv pip install --python "$DOMAIN_PY" --no-cache transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\n'
        "else\n"
        ' "$DOMAIN_PY" -m pip install --no-cache-dir transformers==5.12.1 modal==1.5.5 pytest==9.0.2 datasets==4.4.1 accelerate==1.11.0\nfi\n'
        '"$DOMAIN_PY" -B -m unittest tests.test_domain_screen tests.test_domain_data\n'
        f'exec "$DOMAIN_PY" -B /experiment/{command}\n')


def dispatch(stage, domains):
    import modal
    source=verify_source()
    rates=json.loads(subprocess.check_output([MODAL,"billing","rates","--json"],text=True))
    live=json.loads(subprocess.check_output([MODAL,"container","list","--json"],text=True))
    # Preserve live-state evidence without stopping unrelated user jobs.
    save_checkpoint(PREP/f"live_{stage}_{int(time.time())}.json",{"containers":live,"rates":rates})
    config=json.loads((ROOT/"configs/lfm_seven_domains_screen.json").read_text())
    image=modal.Image.from_id(IMAGE)
    for name in files():
        image=image.add_local_file(str(ROOT/name),f"/experiment/{name}",copy=False)
    app=modal.App.lookup(APP,create_if_missing=True)
    if stage=="generate":
        prepared=read_checkpoint(PREP/"preparation_verified.json")[0]
        if prepared["protocol_sha256"]!=canonical_hash(config):
            raise ValueError("Prepared data differs from frozen protocol")
        if not all(prepared["domains"].get(d,{}).get("status")=="prepared" for d in domains):
            raise ValueError("Every requested domain must have verified complete data")
    for domain in domains:
        gpu=stage=="generate"
        q=quote(rates,gpu)
        identity=f"{stage}:{domain}"
        run={"stage":stage,"domain":domain,"protocol_sha256":canonical_hash(config),**source,
             "image_id":IMAGE,"lifetime_seconds":q.max_runtime_seconds,"cpu":[4,4],
             "memory_mib":[65536,98304] if gpu else [8192,16384],"gpu":"A100-80GB" if gpu else None,
             "no_retries":True,"quote_usd":str(q.worst_case_usd())}
        reserve(identity,run,q.worst_case_usd())
        try:
            data=modal.Volume.from_name(DATA_VOLUME,create_if_missing=not gpu,version=2)
            data.hydrate()
            if gpu:
                results=modal.Volume.from_name(f"lfm-domain-{domain}-20261018",create_if_missing=True,version=2)
                results.hydrate()
                volumes={"/data":data.with_mount_options(read_only=True),"/results":results}
            else:
                volumes={"/results":data}
            deadline=time.time()+q.max_runtime_seconds-120
            sandbox=modal.Sandbox.create("/bin/bash","-c",entry(stage,domain,deadline),app=app,
                name=f"lfm-domain-{stage}-{domain}",image=image,gpu="A100-80GB" if gpu else None,
                timeout=q.max_runtime_seconds,cpu=(4,4),memory=tuple(run["memory_mib"]),
                env={"PYTHONPATH":"/experiment","HF_HOME":"/tmp/domain-hf","TOKENIZERS_PARALLELISM":"false","HF_HUB_DISABLE_IMPLICIT_TOKEN":"1","PYTHONDONTWRITEBYTECODE":"1"},
                volumes=volumes,workdir="/experiment",tags={"study":"lfm-seven-20261018","domain":domain,"stage":stage})
            record(identity,status="submitted",sandbox_id=sandbox.object_id,app_id=app.app_id,deadline_epoch=deadline,submitted_epoch=time.time())
            print(json.dumps({"stage":stage,"domain":domain,"sandbox_id":sandbox.object_id,"app_id":app.app_id,"reserved_usd":str(q.worst_case_usd()),"poll":sandbox.poll()}),flush=True)
        except BaseException as error:
            record(identity,status="create_failed_or_ambiguous",error=repr(error))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["prepare","repair_tool","generate"],required=True)
    parser.add_argument("--launch",action="store_true")
    args=parser.parse_args()
    PREP.mkdir(parents=True,exist_ok=True)
    domains=(["all"] if args.stage=="prepare" else ["tool_calling"]) if args.stage!="generate" else [d["id"] for d in json.loads((ROOT/"configs/lfm_seven_domains_screen.json").read_text())["domains"]]
    if not args.launch:
        print(json.dumps({"stage":args.stage,"domains":domains,"launch":False,"new_study_cap_usd":str(CAP)}))
        return
    dispatch(args.stage,domains)


if __name__=="__main__": main()
