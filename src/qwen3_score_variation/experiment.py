from __future__ import annotations

import csv
import gc
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch

from src.qwen3_score_variation.scoring import (
    Qwen3ScoreCollector,
    clear_router_masks,
    instrument_qwen3_moe,
    pruning_set_overlap,
    pruning_sets,
    score_variation,
    set_router_masks,
)


MODEL_ID = "Qwen/Qwen3-30B-A3B"
CALIBRATION_SIZE = 1256
SEQUENCE_LENGTH = 1028
CALIBRATION_SEED = 1234
RATIOS = (0.25, 0.50)
TASKS = ("gsm8k", "mathqa")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temporary.replace(path)
    return path


def write_torch_checkpoint(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def update_status(path: str | Path, **fields: Any) -> None:
    path = Path(path)
    current: dict[str, Any] = {}
    if path.exists():
        current = json.loads(path.read_text())
    if fields.get("state") not in ("failed", "partial_failure"):
        current.pop("error", None)
    current.update(fields)
    current["updated_at"] = utc_now()
    write_json(path, current)


def validate_model_config(config: Any) -> None:
    expected = {
        "model_type": "qwen3_moe",
        "num_hidden_layers": 48,
        "num_experts": 128,
        "num_experts_per_tok": 8,
    }
    observed = {
        "model_type": config.model_type,
        "num_hidden_layers": config.num_hidden_layers,
        "num_experts": config.num_experts,
        "num_experts_per_tok": config.num_experts_per_tok,
    }
    if observed != expected:
        raise ValueError(f"unexpected model architecture: {observed}; expected {expected}")


def load_model_and_tokenizer(
    model_revision: str | None = None, model_path: str | Path | None = None
) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = str(model_path) if model_path is not None else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(source, revision=model_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        revision=model_revision,
    ).eval()
    validate_model_config(model.config)
    return model, tokenizer


def build_calibration_tokens(
    tokenizer: Any,
    sample_count: int = CALIBRATION_SIZE,
    sequence_length: int = SEQUENCE_LENGTH,
    include_answers: bool = True,
) -> torch.Tensor:
    """Reproduce the repository's GSM8K chat-template calibration stream."""
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split="train").shuffle(
        seed=CALIBRATION_SEED
    )
    required = sample_count * sequence_length
    token_ids: list[int] = []
    for sample in dataset:
        messages = [{"role": "user", "content": sample["question"]}]
        if include_answers:
            messages.append({"role": "assistant", "content": sample["answer"]})
        if tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            text += tokenizer.eos_token or ""
        else:
            answer = sample["answer"] if include_answers else ""
            text = f"Question: {sample['question']}\nAnswer: {answer}"
            text += tokenizer.eos_token or ""
        token_ids.extend(
            tokenizer(text, add_special_tokens=False, return_attention_mask=False)[
                "input_ids"
            ]
        )
        if len(token_ids) >= required:
            break
    if len(token_ids) < required:
        raise RuntimeError(
            f"GSM8K supplied {len(token_ids):,} tokens; {required:,} required"
        )
    return torch.tensor(token_ids[:required], dtype=torch.long).reshape(
        sample_count, sequence_length
    )


def _manifest(model: Any, calibration_count: int, sequence_length: int) -> dict[str, Any]:
    return {
        "format_version": 1,
        "created_at": utc_now(),
        "model": MODEL_ID,
        "architecture": {
            "model_type": model.config.model_type,
            "layers": model.config.num_hidden_layers,
            "experts_per_layer": model.config.num_experts,
            "experts_per_token": model.config.num_experts_per_tok,
            "dtype": str(model.dtype),
        },
        "calibration": {
            "dataset": "openai/gsm8k:main:train",
            "seed": CALIBRATION_SEED,
            "include_questions": True,
            "include_answers": True,
            "chat_template": True,
            "samples": calibration_count,
            "sequence_length": sequence_length,
            "tokens": calibration_count * sequence_length,
        },
        "ratios": list(RATIOS),
        "tasks": list(TASKS),
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }


@torch.inference_mode()
def collect_scores(
    output_dir: str | Path,
    *,
    sample_count: int = CALIBRATION_SIZE,
    sequence_length: int = SEQUENCE_LENGTH,
    batch_size: int = 1,
    force: bool = False,
    checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    status_path = output_dir / "status" / "calibration.json"
    scores_path = output_dir / "scores.json"
    checkpoint_path = output_dir / "calibration_checkpoint.pt"
    if scores_path.exists() and not force:
        update_status(status_path, state="complete", resumed=True)
        return json.loads(scores_path.read_text())

    random.seed(CALIBRATION_SEED)
    torch.manual_seed(CALIBRATION_SEED)
    started = time.monotonic()
    update_status(
        status_path,
        state="loading_model",
        started_at=utc_now(),
        completed_batches=0,
    )
    if checkpoint:
        checkpoint()
    model, tokenizer = load_model_and_tokenizer()
    write_json(output_dir / "manifest.json", _manifest(model, sample_count, sequence_length))
    update_status(status_path, state="building_calibration")
    if checkpoint:
        checkpoint()
    calibration = build_calibration_tokens(tokenizer, sample_count, sequence_length)

    parity_reference = None
    if sample_count <= 2:
        parity_reference = model.model(
            input_ids=calibration[:1].to("cuda"),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    collector = Qwen3ScoreCollector(
        model.config.num_hidden_layers, model.config.num_experts
    )
    resume_sequence = 0
    if checkpoint_path.exists() and not force:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        expected = {
            "model": MODEL_ID,
            "sample_count": sample_count,
            "sequence_length": sequence_length,
        }
        if saved.get("configuration") != expected:
            raise ValueError(
                "calibration checkpoint configuration does not match this run"
            )
        resume_sequence = int(saved["completed_sequences"])
        collector.load_state_dict(saved["collector"], torch.device("cuda"))
        update_status(
            status_path,
            state="resuming",
            completed_sequences=resume_sequence,
            total_sequences=sample_count,
            progress=resume_sequence / sample_count,
            resumed_from_checkpoint=True,
        )
        if checkpoint:
            checkpoint()
    instrumentation = instrument_qwen3_moe(model, collector)
    total_batches = (sample_count + batch_size - 1) // batch_size
    update_status(status_path, state="running", total_batches=total_batches)
    try:
        for start in range(resume_sequence, sample_count, batch_size):
            input_ids = calibration[start : start + batch_size].to("cuda")
            model_output = model.model(
                input_ids=input_ids, use_cache=False, return_dict=True
            )
            if parity_reference is not None and start == 0:
                torch.testing.assert_close(
                    model_output.last_hidden_state,
                    parity_reference,
                    rtol=1e-3,
                    atol=1e-3,
                )
                update_status(status_path, real_model_output_parity=True)
            completed = min(start + batch_size, sample_count)
            elapsed = time.monotonic() - started
            rate = completed / elapsed if elapsed else 0.0
            if completed == sample_count or completed % max(1, 25 * batch_size) == 0:
                update_status(
                    status_path,
                    state="running",
                    completed_sequences=completed,
                    total_sequences=sample_count,
                    progress=completed / sample_count,
                    elapsed_seconds=elapsed,
                    eta_seconds=(sample_count - completed) / rate if rate else None,
                    peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
                )
                write_torch_checkpoint(
                    checkpoint_path,
                    {
                        "configuration": {
                            "model": MODEL_ID,
                            "sample_count": sample_count,
                            "sequence_length": sequence_length,
                        },
                        "completed_sequences": completed,
                        "collector": collector.state_dict(),
                    },
                )
                if checkpoint:
                    checkpoint()
    except Exception as error:
        update_status(status_path, state="failed", error=repr(error))
        if checkpoint:
            checkpoint()
        raise
    finally:
        instrumentation.restore()

    metadata = _manifest(model, sample_count, sequence_length)
    payload = collector.payload(metadata)
    write_json(scores_path, payload)
    variation = score_variation(payload)
    overlap_rows = []
    for ratio in RATIOS:
        selected = pruning_sets(payload, ratio)
        ratio_name = str(ratio).replace(".", "p")
        write_json(output_dir / f"pruning_sets_ratio_{ratio_name}.json", selected)
        overlap_rows.extend(pruning_set_overlap(selected, ratio))
    variation["pruning_set_jaccard"] = overlap_rows
    write_json(output_dir / "score_variation.json", variation)
    update_status(
        status_path,
        state="complete",
        completed_at=utc_now(),
        elapsed_seconds=time.monotonic() - started,
        peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
    )
    if checkpoint:
        checkpoint()
    return payload


def _ratio_name(ratio: float | None) -> str:
    return "unpruned" if ratio is None else str(ratio).replace(".", "p")


def evaluate_configuration(
    output_dir: str | Path,
    strategy: str,
    ratio: float | None,
    *,
    limit: int | None = None,
    force: bool = False,
    checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM

    output_dir = Path(output_dir)
    key = "unpruned" if ratio is None else f"{strategy}_{_ratio_name(ratio)}"
    status_path = output_dir / "status" / f"evaluation_{key}.json"
    evaluation_dir = (
        output_dir / "evaluations" / "unpruned"
        if ratio is None
        else output_dir / "evaluations" / strategy / f"ratio_{_ratio_name(ratio)}"
    )
    expected = [evaluation_dir / f"{task}.json" for task in TASKS]
    if all(path.exists() for path in expected) and not force:
        update_status(status_path, state="complete", resumed=True)
        return {path.stem: json.loads(path.read_text()) for path in expected}

    started = time.monotonic()
    update_status(
        status_path,
        state="loading_model",
        started_at=utc_now(),
        strategy=strategy,
        ratio=ratio,
        limit=limit,
    )
    if checkpoint:
        checkpoint()
    try:
        model, tokenizer = load_model_and_tokenizer()
        if ratio is not None:
            sets_path = output_dir / f"pruning_sets_ratio_{_ratio_name(ratio)}.json"
            if not sets_path.exists():
                raise FileNotFoundError(f"missing calibration artifact {sets_path}")
            selected = json.loads(sets_path.read_text())
            set_router_masks(model, selected[strategy])
        evaluation_batch_size = 1 if limit is not None else 2
        lm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=evaluation_batch_size,
            trust_remote_code=False,
        )
        outputs = {}
        for task_index, task in enumerate(TASKS):
            result_path = evaluation_dir / f"{task}.json"
            if result_path.exists() and not force:
                outputs[task] = json.loads(result_path.read_text())
                continue
            update_status(
                status_path,
                state="running",
                current_task=task,
                completed_tasks=task_index,
                total_tasks=len(TASKS),
            )
            if checkpoint:
                checkpoint()
            task_started = time.monotonic()
            result = evaluator.simple_evaluate(
                model=lm,
                tasks=[task],
                num_fewshot=None,
                batch_size=evaluation_batch_size,
                random_seed=0,
                numpy_random_seed=1234,
                torch_random_seed=1234,
                limit=limit,
                confirm_run_unsafe_code=True,
                log_samples=False,
            )
            write_json(result_path, result)
            if checkpoint:
                checkpoint()
            outputs[task] = result
            elapsed = time.monotonic() - started
            completed_tasks = task_index + 1
            update_status(
                status_path,
                state="running",
                completed_tasks=completed_tasks,
                total_tasks=len(TASKS),
                last_task_seconds=time.monotonic() - task_started,
                elapsed_seconds=elapsed,
                eta_seconds=(elapsed / completed_tasks)
                * (len(TASKS) - completed_tasks),
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
            )
            if checkpoint:
                checkpoint()
        update_status(
            status_path,
            state="complete",
            completed_at=utc_now(),
            elapsed_seconds=time.monotonic() - started,
            peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
        )
        if checkpoint:
            checkpoint()
        return outputs
    except Exception as error:
        update_status(status_path, state="failed", error=repr(error))
        if checkpoint:
            checkpoint()
        raise
    finally:
        if "model" in locals():
            clear_router_masks(model)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _metric_rows(result: dict[str, Any], strategy: str, ratio: float | None) -> list[dict[str, Any]]:
    rows = []
    for task, metrics in result.get("results", {}).items():
        for metric, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append(
                    {
                        "strategy": strategy,
                        "ratio": ratio,
                        "task": task,
                        "metric": metric,
                        "value": value,
                    }
                )
    return rows


def build_summary(output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    rows: list[dict[str, Any]] = []
    for result_path in sorted((output_dir / "evaluations").glob("**/*.json")):
        relative = result_path.relative_to(output_dir / "evaluations")
        if relative.parts[0] == "unpruned":
            strategy, ratio = "unpruned", None
        else:
            strategy = relative.parts[0]
            ratio = float(relative.parts[1].removeprefix("ratio_").replace("p", "."))
        rows.extend(_metric_rows(json.loads(result_path.read_text()), strategy, ratio))

    baseline = {
        (row["task"], row["metric"]): row["value"]
        for row in rows
        if row["strategy"] == "unpruned"
    }
    for row in rows:
        base = baseline.get((row["task"], row["metric"]))
        row["baseline"] = base
        row["absolute_delta"] = row["value"] - base if base is not None else None
        row["relative_delta"] = (
            (row["value"] - base) / abs(base) if base not in (None, 0) else None
        )
    summary = {"created_at": utc_now(), "rows": rows}
    write_json(output_dir / "summary.json", summary)
    csv_path = output_dir / "summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "strategy",
        "ratio",
        "task",
        "metric",
        "value",
        "baseline",
        "absolute_delta",
        "relative_delta",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return summary
