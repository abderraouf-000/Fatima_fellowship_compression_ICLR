"""Four-hour skip-thinking domain evaluation; reuses saved calibration. No code execution."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from scripts.lfm_bounded_canary import VolumeV2Committer, extract_final_answer
from scripts.lfm_skip_matched import skip_prompt, parse_skipped
from scripts.lfm_domain_bundle import verify_scoring


def verify_prepared(prepared, config, domain):
    if prepared["domain"] != domain or prepared["protocol_sha256"] != canonical_hash(config):
        raise ValueError("Wrong prepared domain/protocol")
    if prepared["model_revision"] != config["model_revision"]:
        raise ValueError("Wrong tokenizer/model revision")
    blocks = prepared["blocks"]
    if len(blocks) != 512 or any(len(b) != 1028 for b in blocks):
        raise ValueError("Expected complete 512x1028 calibration")
    if [token_hash(b) for b in blocks] != prepared["block_sha256"]:
        raise ValueError("Corrupt calibration tokens")
    if len(prepared["evaluation"]) != 32 or len({x["id"] for x in prepared["evaluation"]}) != 32:
        raise ValueError("Expected 32 distinct frozen examples")
    for item in prepared["evaluation"]:
        content = json.dumps(item["example"],sort_keys=True,ensure_ascii=False,separators=(",",":"))
        if hashlib.sha256(content.encode()).hexdigest() != item["content_sha256"]:
            raise ValueError("Evaluation content hash mismatch")
    return True


def schedule(conditions, count=32):
    for index in range(count):
        offset = index % len(conditions)
        for condition in conditions[offset:] + conditions[:offset]:
            yield index, condition


def continuation_schedule(conditions, manifest, domain):
    """Only the complement of immutable saved answers; never retry a cutoff."""
    row = manifest['domains'][domain]
    full = list(schedule(conditions))
    saved = {(x['question_index'], x['condition']) for x in row['saved']}
    if len(saved) != len(row['saved']) or not saved.issubset(set(full)):
        raise ValueError('Invalid saved identities')
    pending = [pair for pair in full if pair not in saved]
    if [list(pair) for pair in pending] != row['pending']:
        raise ValueError('Continuation is not exact missing complement')
    return pending


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True,exist_ok=False)
        self.digests = {}
        self.committer = VolumeV2Committer("/results", verified_version=2)

    def write(self, name, payload):
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError("Unsafe artifact name")
        if len(json.dumps(payload).encode()) > 16 * 1024**2:
            raise ValueError("Artifact too large")
        if sum(p.stat().st_size for p in self.directory.iterdir() if p.is_file()) > 128 * 1024**2:
            raise ValueError("Reserved result size exceeded")
        self.digests[name] = save_checkpoint(self.directory/name,payload,expected_previous_sha256=self.digests.get(name))
        self.committer.commit()


def run(args):
    config=json.loads((ROOT/"configs/lfm_seven_domains_screen.json").read_text())
    prepared,prepared_digest=read_checkpoint(Path("/reuse")/args.domain/"prepared.json")
    verify_prepared(prepared,config,args.domain)
    continuation = read_checkpoint(args.continuation)[0] if getattr(args,'continuation',None) else None
    lifetime = continuation['domains'][args.domain]['lifetime_seconds'] if continuation else 14400
    if lifetime > 25200 or not 0 < args.deadline_epoch-time.time() <= lifetime:
        raise ValueError("Invalid whole-resource deadline")
    manifest=read_checkpoint("/reuse/phase_manifest.json")[0]
    if continuation and continuation['original_phase_manifest_sha256'] != canonical_hash(manifest):
        raise ValueError('Continuation phase mismatch')
    pairs = continuation_schedule(config['conditions'],continuation,args.domain) if continuation else list(schedule(config['conditions']))
    frozen=manifest["domains"][args.domain]
    if canonical_hash(config)!=manifest["original_protocol_sha256"] or prepared_digest!=frozen["prepared_sha256"]: raise ValueError("Frozen phase identity mismatch")
    store=Store("/results/run")
    store.write("phase_manifest.json",manifest)
    if continuation:
        store.write('continuation_manifest.json',continuation)
    state={"domain":args.domain,"status":"running","phase":"initializing","started_epoch":time.time(),
           "deadline_epoch":args.deadline_epoch,"completed_blocks":0,"completed_responses":0,"planned_responses":len(pairs),
           "prepared_sha256":prepared_digest,"protocol_sha256":canonical_hash(config)}
    def status(phase, **fields):
        state.update(phase=phase,updated_epoch=time.time(),**fields)
        store.write("status.json",state)
        print(json.dumps(state),flush=True)
    def require(seconds=30):
        if args.deadline_epoch-time.time() < seconds+60:
            raise TimeoutError("Persistence reserve reached; no automatic continuation")
    def interrupt(signum, frame):
        raise TimeoutError(f"Provider signal {signum}")
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        status("runtime_validation")
        import torch
        import transformers
        from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig,StoppingCriteria,StoppingCriteriaList
        from src.mixed_domain_pruning.lfm_scoring import LfmScoreCollector,build_pruning_masks,apply_lfm_pruning
        from scripts.lfm_protocol_pilot import fresh_generation_config,isolated_generation_defaults
        if transformers.__version__!="5.12.1" or torch.__version__!="2.14.1+cu130":
            raise ValueError("Runtime differs from verified scoring runtime")
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError("Exactly one GPU required")
        torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        tokenizer=AutoTokenizer.from_pretrained(config["model_id"],revision=config["model_revision"],trust_remote_code=False,token=False)
        if canonical_hash(tokenizer.chat_template)!=prepared["chat_template_sha256"]:
            raise ValueError("Tokenizer template differs from preparation")
        store.write("protocol.json",config)
        store.write("data_identity.json",{k:v for k,v in prepared.items() if k!="blocks"})
        store.write("runtime.json",{"torch":torch.__version__,"transformers":transformers.__version__,"cuda":torch.version.cuda,
            "source_files":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for base in ("scripts","src") for p in (ROOT/base).rglob("*.py")}})
        status("model_loading"); require(120)
        model=AutoModelForCausalLM.from_pretrained(config["model_id"],revision=config["model_revision"],dtype=torch.bfloat16,
            device_map="cuda:0",trust_remote_code=False,token=False,attn_implementation="sdpa",experts_implementation="eager").eval()
        if getattr(model.config,"_commit_hash",None)!=config["model_revision"] or {p.dtype for p in model.parameters()}!={torch.bfloat16} or {p.device.type for p in model.parameters()}!={"cuda"}:
            raise ValueError("Unexpected model identity/dtype/offload")
        store.write("model.json",{"config":model.config.to_dict(),"native_generation":model.generation_config.to_dict()})
        statistics,sh=read_checkpoint(Path("/reuse")/args.domain/"statistics.json")
        masks_record,mh=read_checkpoint(Path("/reuse")/args.domain/"masks.json")
        old_model=read_checkpoint(Path("/reuse")/args.domain/"model.json")[0]
        if (sh,mh)!=(frozen["statistics_sha256"],frozen["masks_sha256"]):raise ValueError("Changed saved calibration/masks")
        verify_scoring(old_model["config"],statistics,masks_record,prepared,config)
        if canonical_hash(model.config.to_dict())!=canonical_hash(old_model["config"]):raise ValueError("Model config changed")
        masks={c:{int(i):tuple(v) for i,v in layers.items()} for c,layers in masks_record["masks"].items()}
        store.write("statistics.json",statistics);store.write("masks.json",masks_record)
        state["completed_blocks"]=512
        status("calibration_reused")
        generation=fresh_generation_config(model.generation_config,GenerationConfig)
        for key in ("max_new_tokens","do_sample","temperature","top_k","top_p","repetition_penalty"):
            setattr(generation,key,config["generation"][key])
        store.write("generation.json",generation.to_dict())
        written_prompts=set()
        for index,condition in pairs:
            require(930)
            example=prepared["evaluation"][index]["example"]
            native,rendered=skip_prompt(tokenizer,example)
            inputs=tokenizer(rendered,add_special_tokens=False,return_tensors="pt").to("cuda")
            if inputs.input_ids.shape[1]+8192>model.config.max_position_embeddings:
                raise ValueError("Prompt plus output exceeds context; no silent truncation")
            prompt_ids=inputs.input_ids[0].tolist()
            if index not in written_prompts:
                store.write(f"prompt_{index:02d}.json",{"item_id":example["id"],"rendered":rendered,"input_ids":prompt_ids})
                written_prompts.add(index)
            status("generation",question_index=index,item_id=example["id"],condition=condition)
            torch.manual_seed(1234+index); torch.cuda.manual_seed_all(1234+index)
            began=time.monotonic()
            class Bound(StoppingCriteria):
                stopped_time=False
                def __call__(self,input_ids,scores,**kwargs):
                    self.stopped_time=time.monotonic()-began>=900 or time.time()>=args.deadline_epoch-60
                    return self.stopped_time
            bound=Bound()
            context=nullcontext() if condition=="unpruned" else apply_lfm_pruning(model.model,masks[condition])
            with context,torch.inference_mode(),isolated_generation_defaults(model,generation):
                result=model.generate(**inputs,generation_config=generation,stopping_criteria=StoppingCriteriaList([bound]))
            ids=result[0,len(prompt_ids):].tolist()
            eos=generation.eos_token_id if isinstance(generation.eos_token_id,list) else [generation.eos_token_id]
            stop="eos" if ids and ids[-1] in eos else ("time" if bound.stopped_time else "length")
            raw=tokenizer.decode(ids,skip_special_tokens=False)
            parsed=parse_skipped(raw,stop)
            record={"domain":args.domain,"question_index":index,"item_id":example["id"],"condition":condition,
                "seed":1234+index,"input_token_sha256":token_hash(prompt_ids),"output_ids":ids,"raw_text":raw,
                "stop_reason":stop,"output_tokens":len(ids),"elapsed_seconds":time.monotonic()-began,
                "reasoning_end_prefilled":True,"extraction_boundary_source":"input_prefill","phase_manifest_sha256":canonical_hash(manifest),"masks_sha256":mh,"parsed":parsed,"prepared_sha256":prepared_digest,"evaluation_content_sha256":prepared["evaluation"][index]["content_sha256"]}
            store.write(f"response_{index:02d}_{condition}.json",record)
            state["completed_responses"]+=1
            status("generation")
            del result,inputs
        status("generation_complete",status="generation_complete",grading_status="separate_cpu_grading_pending")
        return 0
    except BaseException as error:
        status(state["phase"],status="stopped_deadline" if isinstance(error,TimeoutError) else "failed",error=repr(error))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--domain",required=True)
    parser.add_argument("--deadline-epoch",required=True,type=float)
    parser.add_argument("--continuation")
    raise SystemExit(run(parser.parse_args()))
