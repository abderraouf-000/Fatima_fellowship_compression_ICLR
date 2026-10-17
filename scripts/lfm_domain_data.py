"""CPU-only, pinned-data preparation for the seven-domain screen.

Runs on bounded remote CPU, never downloads weights and never executes dataset code.
"""
import concurrent.futures
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.domain_screen import select_examples
from src.mixed_domain_pruning.artifacts import save_checkpoint

GORILLA = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
CONLL = "ce85b39f9dd99f552d0739d456814e95fb6a39b0"
TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]


def download(url, limit=256 * 1024**2):
    with urllib.request.urlopen(url, timeout=90) as response:
        raw = response.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Remote source exceeds bounded download size")
    return raw


def source(dataset, revision, file):
    limit = 1024**3 if dataset == "glaiveai/glaive-function-calling-v2" else 256 * 1024**2
    raw = download(f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{file}", limit=limit)
    evidence = {"dataset": dataset, "revision": revision, "file": file,
                "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    if file.endswith(".parquet"):
        import pyarrow.parquet as pq
        import pyarrow as pa
        rows = pq.read_table(pa.BufferReader(raw)).to_pylist()
    elif file.endswith(".jsonl"):
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing dataset rows")
    return rows, evidence


def entities(row):
    result, start, kind = [], None, None
    for index, value in enumerate(row["ner_tags"] + [0]):
        tag = TAGS[value]
        prefix, next_kind = (tag.split("-", 1) if tag != "O" else ("O", None))
        if start is not None and (prefix != "I" or next_kind != kind):
            result.append({"start": start, "end": index, "type": kind})
            start = kind = None
        if prefix == "B" or (prefix == "I" and start is None):
            start, kind = index, next_kind
    return result


def format_row(domain, row, index, calibration=False):
    identity = str(row.get("task_id", row.get("id", row.get("key", index))))
    if domain == "math":
        content = row["question"] if calibration else row["problem"]
        answer = row["answer"]
        prompt = content + ("" if calibration else "\nGive your final answer in \\boxed{}.")
    elif domain == "coding":
        if calibration:
            content = row["instruction"] + ("\n" + row["input"] if row.get("input") else "")
            prompt, answer = content, row["output"]
        else:
            content = row["prompt"]
            prompt = "Complete the following Python function. Return the full function in one Python code block.\n" + content
            answer = row["canonical_solution"]
    elif domain == "commonsense":
        content = row["ctx"]
        prompt = content + "\nChoose the most plausible continuation:\n" + "\n".join(f"{chr(65+i)}. {x}" for i, x in enumerate(row["endings"])) + "\nReturn the final answer as one letter: A, B, C or D."
        answer = chr(65 + int(row["label"]))
    elif domain == "science":
        if calibration:
            content = row["question"]
            prompt = (row.get("support", "") + "\n" + content).strip()
            answer = row["correct_answer"]
        else:
            content = row["question"]
            prompt = content + "\n" + "\n".join(f"{a}. {b}" for a,b in zip(row["choices"]["label"], row["choices"]["text"])) + "\nReturn only the correct choice label in your final answer."
            answer = str(row["answerKey"])
    elif domain == "instruction_following":
        if calibration:
            content = row["instruction"] + ("\n" + row["input"] if row.get("input") else "")
            prompt, answer = content, row["output"]
        else:
            content = prompt = row["prompt"]
            answer = None
    elif domain == "entity_extraction":
        content = " ".join(row["tokens"])
        prompt = ('Extract named entities from these indexed tokens. Return only a JSON array of objects with integer "start" (inclusive), integer "end" (exclusive), and "type" (PER, ORG, LOC or MISC). Use token indices, not character offsets. Return [] if none.\n' + json.dumps(list(enumerate(row["tokens"])), ensure_ascii=False))
        answer = json.dumps(entities(row), separators=(",", ":"))
    elif domain == "tool_calling":
        if calibration:
            match = re.search(r"USER:\s*(.*?)\s*ASSISTANT:\s*(.*?)(?=<\|endoftext\|>|FUNCTION RESPONSE:|USER:|$)", row["chat"], re.S)
            if not match:
                return None
            content, answer = match.group(1).strip(), match.group(2).strip()
            if "<functioncall>" not in answer:
                return None
            prompt = row["system"] + "\n" + content
        else:
            content = "\n".join(x["content"] for x in row["question"][0])
            prompt = ('Select the single appropriate function and its arguments. Return only <functioncall> followed by a JSON object with "name" and "arguments" fields. Do not execute any function.\nAvailable functions:\n' + json.dumps(row["function"], ensure_ascii=False) + "\n" + content)
            answer = row["ground_truth"]
    else:
        raise ValueError("Unknown domain")
    if not content.strip() or not prompt.strip():
        raise ValueError("Empty task")
    return {"id": identity, "content": content, "prompt": prompt, "answer": answer, "raw": row}


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def shingles(text):
    words = normalize(text).split()
    return {" ".join(words[i:i+13]) for i in range(len(words)-12)}


def prepare(domain, config, output, tokenizer):
    pins = config["dataset_revisions"]
    def read(dataset, file, revision=None):
        return source(dataset, revision or pins[dataset], file)
    if domain == "math":
        calibration, ce = read("openai/gsm8k", "main/train-00000-of-00001.parquet")
        evaluation, ee = read("HuggingFaceH4/MATH-500", "test.jsonl")
    elif domain == "coding":
        calibration, ce = read("sahil2801/CodeAlpaca-20k", "code_alpaca_20k.json")
        evaluation, ee = read("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet")
    elif domain == "commonsense":
        calibration, ce = read("Rowan/hellaswag", "data/train-00000-of-00001.parquet")
        evaluation, ee = read("Rowan/hellaswag", "data/validation-00000-of-00001.parquet")
    elif domain == "science":
        calibration, ce = read("allenai/sciq", "data/train-00000-of-00001.parquet")
        evaluation, ee = read("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet")
    elif domain == "instruction_following":
        calibration, ce = read("tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet")
        evaluation, ee = read("google/IFEval", "ifeval_input_data.jsonl")
    elif domain == "entity_extraction":
        calibration, ce = read("eriktks/conll2003", "conll2003/train/0000.parquet", CONLL)
        evaluation, ee = read("eriktks/conll2003", "conll2003/test/0000.parquet", CONLL)
    elif domain == "tool_calling":
        calibration, ce = read("glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json")
        base = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{GORILLA}/berkeley-function-call-leaderboard/bfcl_eval/data/"
        raw = download(base + "BFCL_v4_simple_python.json")
        gold_raw = download(base + "possible_answer/BFCL_v4_simple_python.json")
        evaluation = [json.loads(x) for x in raw.splitlines() if x.strip()]
        gold = {x["id"]: x["ground_truth"] for x in map(json.loads, gold_raw.splitlines())}
        for row in evaluation:
            row["ground_truth"] = gold[row["id"]]
        ee = {"dataset": "BFCL_v4_simple_python", "revision": GORILLA, "sha256": hashlib.sha256(raw).hexdigest(), "gold_sha256": hashlib.sha256(gold_raw).hexdigest()}
    else:
        raise ValueError("Unknown domain")
    eval_items = [format_row(domain, row, i) for i, row in enumerate(evaluation)]
    evaluation_split = next(d["evaluation_split"] for d in config["domains"] if d["id"] == domain) if domain != "tool_calling" else "simple_python"
    selected = select_examples(domain, ee["revision"], evaluation_split, eval_items)
    eval_keys = {normalize(item["content"]) for item in eval_items}
    eval_grams = set().union(*(shingles(item["content"]) for item in eval_items))
    # Canonical hash ordering avoids dependence on source row iteration order.
    ordered = sorted(enumerate(calibration), key=lambda pair: hashlib.sha256(f"1234|{domain}|{ce['revision']}|{pair[0]}".encode()).hexdigest())
    all_tokens, provenance, seen = [], [], set()
    rejected = {"duplicate": 0, "overlap": 0, "unsupported": 0}
    target = config["calibration"]["tokens_per_domain"]
    for index, row in ordered:
        item = format_row(domain, row, index, calibration=True)
        if item is None:
            rejected["unsupported"] += 1
            continue
        key = normalize(item["content"])
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        if key in eval_keys or shingles(item["content"]) & eval_grams:
            rejected["overlap"] += 1
            continue
        text = tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}, {"role": "assistant", "content": item["answer"]}], tokenize=False, add_generation_prompt=True) + tokenizer.eos_token
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        count = min(len(tokens), target - len(all_tokens))
        all_tokens.extend(tokens[:count])
        provenance.append({"row_index": index, "content_sha256": canonical_hash(item), "full_tokens_sha256": token_hash(tokens), "used_tokens": count, "full_tokens": len(tokens)})
        if len(all_tokens) == target:
            break
    if len(all_tokens) != target:
        raise ValueError(f"{domain}: only {len(all_tokens)} unique eligible formatted tokens; need {target}")
    blocks = [all_tokens[i:i+1028] for i in range(0, target, 1028)]
    payload = {"domain": domain, "model_id": config["model_id"], "model_revision": config["model_revision"],
        "protocol_sha256": canonical_hash(config), "calibration_source": ce, "evaluation_source": ee,
        "calibration_rows": provenance, "rejected_rows": rejected, "blocks": blocks,
        "block_sha256": [token_hash(b) for b in blocks], "evaluation": selected,
        "unique_calibration_tokens": len(all_tokens), "full_evaluation_rows_checked_for_overlap": len(eval_items),
        "overlap_check": "normalized exact question and shared 13-word substrings; no semantic contamination guarantee",
        "chat_template_sha256": canonical_hash(tokenizer.chat_template), "prepared_epoch": time.time()}
    save_checkpoint(output / domain / "prepared.json", payload)
    return {"domain": domain, "status": "prepared", "calibration_rows": len(provenance), "tokens": target, "evaluation_questions": len(selected), "prepared_sha256": canonical_hash(payload)}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair-tool-only", action="store_true")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from scripts.lfm_bounded_canary import VolumeV2Committer
    config = json.loads((ROOT / "configs/lfm_seven_domains_screen.json").read_text())
    output = Path("/results/prepared")
    output.mkdir(parents=True, exist_ok=args.repair_tool_only)
    if args.repair_tool_only and (output / "tool_calling" / "prepared.json").exists():
        raise ValueError("Tool data already prepared; do not replay it")
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"], trust_remote_code=False, token=False)
    # A single tokenizer is safe for independent encode operations; no mutable padding/truncation policy.
    def task(domain):
        try:
            result = prepare(domain, config, output, tokenizer)
        except Exception as e:
            result = {"domain": domain, "status": "failed", "error": repr(e)}
        save_checkpoint(output / domain / ("repair1_status.json" if args.repair_tool_only else "status.json"), result)
        VolumeV2Committer("/results", verified_version=2).commit()
        print(json.dumps(result), flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        results = list(pool.map(task, ["tool_calling"] if args.repair_tool_only else [d["id"] for d in config["domains"]]))
    save_checkpoint(output / ("repair1_summary.json" if args.repair_tool_only else "summary.json"), {"results": results, "protocol_sha256": canonical_hash(config)})
    VolumeV2Committer("/results", verified_version=2).commit()
    return 0 if all(r["status"] == "prepared" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
