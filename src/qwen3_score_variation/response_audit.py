"""A small, logged GSM8K diagnostic using the original 50% pruning masks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any, Callable

import torch

from src.qwen3_score_variation.experiment import (
    MODEL_ID,
    load_model_and_tokenizer,
    update_status,
    utc_now,
    write_json,
)
from src.qwen3_score_variation.scoring import clear_router_masks, set_router_masks


MODEL_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
MODEL_SNAPSHOT = (
    Path("/root/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B/snapshots")
    / MODEL_REVISION
)
METHODS = ("reap", "replaceability_only")
RATIO = 0.50
MAX_SAMPLES = 64


def _first_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_string(item)
            if found:
                return found
    return ""


def response_rows(result: dict[str, Any], sample_ids: list[int]) -> list[dict[str, Any]]:
    """Pair both GSM8K filters by document and preserve the generated text."""
    logged = result.get("samples", {}).get("gsm8k", [])
    by_id: dict[int, dict[str, Any]] = {}
    for sample in logged:
        doc_id = int(sample["doc_id"])
        filter_name = sample["filter"]
        if filter_name not in ("strict-match", "flexible-extract"):
            continue
        response = _first_string(sample["resps"])
        extracted = _first_string(sample["filtered_resps"])
        row = by_id.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "question": sample["doc"]["question"],
                "reference": sample["target"],
                "prompt": _first_string(sample["arguments"]),
                "response": response,
                "doc_hash": sample["doc_hash"],
                "prompt_hash": sample["prompt_hash"],
            },
        )
        if row["response"] != response or row["doc_hash"] != sample["doc_hash"]:
            raise ValueError(f"filters have different responses for document {doc_id}")
        if filter_name in row:
            raise ValueError(f"duplicate {filter_name} record for document {doc_id}")
        row[filter_name] = {
            "extracted": extracted,
            "correct": bool(sample["exact_match"]),
        }
    if set(by_id) != set(sample_ids):
        raise ValueError(f"sample IDs differ: expected {sample_ids}, got {sorted(by_id)}")
    for doc_id, row in by_id.items():
        if "strict-match" not in row or "flexible-extract" not in row:
            raise ValueError(f"missing filter for document {doc_id}")
    return [by_id[doc_id] for doc_id in sample_ids]


def run_response_audit(
    historical_root: str | Path,
    audit_root: str | Path,
    *,
    sample_count: int,
    checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM
    import transformers

    if not 1 <= sample_count <= MAX_SAMPLES:
        raise ValueError(f"sample_count must be between 1 and {MAX_SAMPLES}")
    if importlib.metadata.version("lm-eval") != "0.4.13":
        raise RuntimeError("this audit requires the original lm-eval 0.4.13")
    if transformers.__version__ != "4.57.6":
        raise RuntimeError("this audit requires the original Transformers 4.57.6")

    historical_root = Path(historical_root)
    audit_root = Path(audit_root)
    status_path = audit_root / "status.json"
    selection_path = historical_root / "pruning_sets_ratio_0p5.json"
    selection_bytes = selection_path.read_bytes()
    selected = json.loads(selection_bytes)
    sample_ids = list(range(sample_count))
    for method in METHODS:
        if method not in selected:
            raise ValueError(f"missing saved masks for {method}")

    manifest = {
        "purpose": "diagnose GSM8K strict versus flexible answer extraction",
        "historical_run_repeated": False,
        "model": MODEL_ID,
        "cached_model_revision": MODEL_REVISION,
        "original_model_revision_verified": False,
        "historical_pruning_ratio": RATIO,
        "historical_mask_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "methods": list(METHODS),
        "sample_ids": sample_ids,
        "sampling_rule": "the first N GSM8K test documents in lm-eval 0.4.13",
        "evaluation": {
            "task": "gsm8k",
            "fewshot": 5,
            "batch_size": 2,
            "random_seed": 0,
            "numpy_random_seed": 1234,
            "torch_random_seed": 1234,
            "fewshot_random_seed": 1234,
            "apply_chat_template": False,
            "generated_response_saved": True,
            "termination_reason_available": False,
        },
        "environment": {
            "lm_eval": importlib.metadata.version("lm-eval"),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
    }
    manifest_path = audit_root / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise ValueError("existing response audit has a different configuration")
    else:
        write_json(manifest_path, manifest)
        if checkpoint:
            checkpoint()

    update_status(status_path, state="loading_model", total_methods=len(METHODS))
    if checkpoint:
        checkpoint()
    if not MODEL_SNAPSHOT.is_dir():
        raise FileNotFoundError(f"cached model snapshot missing: {MODEL_SNAPSHOT}")
    model, tokenizer = load_model_and_tokenizer(model_path=MODEL_SNAPSHOT)
    loaded_revision = getattr(model.config, "_commit_hash", None)
    if loaded_revision and loaded_revision != MODEL_REVISION:
        raise RuntimeError(f"loaded model revision {loaded_revision} differs from cache")
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=2, trust_remote_code=False)
    summaries = []
    try:
        for method in METHODS:
            output_path = audit_root / f"{method}.json"
            if output_path.exists():
                completed = json.loads(output_path.read_text())
                rows = completed["rows"]
                if [row["doc_id"] for row in rows] != sample_ids:
                    raise ValueError(f"saved {method} rows do not match sample IDs")
                summaries.append(completed["summary"])
                continue
            set_router_masks(model, selected[method])
            update_status(status_path, state="generating", method=method, completed_methods=len(summaries))
            if checkpoint:
                checkpoint()
            started = time.monotonic()
            result = evaluator.simple_evaluate(
                model=lm,
                tasks=["gsm8k"],
                samples={"gsm8k": sample_ids},
                num_fewshot=None,
                batch_size=2,
                random_seed=0,
                numpy_random_seed=1234,
                torch_random_seed=1234,
                fewshot_random_seed=1234,
                confirm_run_unsafe_code=True,
                log_samples=True,
            )
            rows = response_rows(result, sample_ids)
            summary = {
                "method": method,
                "sample_count": len(rows),
                "strict_correct": sum(row["strict-match"]["correct"] for row in rows),
                "flexible_correct": sum(row["flexible-extract"]["correct"] for row in rows),
                "filter_disagreements": sum(
                    row["strict-match"]["correct"] != row["flexible-extract"]["correct"]
                    for row in rows
                ),
                "elapsed_seconds": time.monotonic() - started,
                "completed_at": utc_now(),
            }
            write_json(output_path, {"summary": summary, "rows": rows, "raw_harness_result": result})
            if checkpoint:
                checkpoint()
            summaries.append(summary)
            update_status(status_path, state="generating", completed_methods=len(summaries))
            if checkpoint:
                checkpoint()
    finally:
        clear_router_masks(model)
    write_json(audit_root / "summary.json", {"manifest": manifest, "methods": summaries})
    update_status(status_path, state="complete", completed_methods=len(summaries), completed_at=utc_now())
    if checkpoint:
        checkpoint()
    return {"path": str(audit_root), "methods": summaries}
