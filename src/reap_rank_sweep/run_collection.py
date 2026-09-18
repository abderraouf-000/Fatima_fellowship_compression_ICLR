from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from .analysis import run_analysis
from .collector import StreamingObservationCollector, instrument_olmoe_model


C4_SHARD = (
    "https://huggingface.co/datasets/allenai/c4/resolve/main/en/"
    "c4-train.00000-of-01024.json.gz"
)


def build_packed_c4(
    tokenizer,
    num_sequences: int,
    sequence_length: int,
    seed: int,
    shuffle_buffer: int = 10_000,
) -> torch.Tensor:
    dataset = load_dataset(
        "json",
        data_files={"train": C4_SHARD},
        split="train",
        streaming=True,
    ).shuffle(seed=seed, buffer_size=shuffle_buffer)
    token_buffer: list[int] = []
    packed: list[torch.Tensor] = []
    eos = tokenizer.eos_token_id
    for row in dataset:
        text = row.get("text", "")
        if not text.strip():
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        token_buffer.extend(ids)
        if eos is not None:
            token_buffer.append(eos)
        while len(token_buffer) >= sequence_length:
            packed.append(torch.tensor(token_buffer[:sequence_length], dtype=torch.long))
            del token_buffer[:sequence_length]
            if len(packed) == num_sequences:
                return torch.stack(packed)
    raise RuntimeError(
        f"C4 stream ended after {len(packed)} packed sequences; wanted {num_sequences}"
    )


def load_or_build_calibration(
    tokenizer,
    cache_path: Path,
    num_sequences: int,
    sequence_length: int,
    seed: int,
) -> torch.Tensor:
    if cache_path.exists():
        calibration = torch.load(cache_path, map_location="cpu", weights_only=True)
        expected = (num_sequences, sequence_length)
        if tuple(calibration.shape) != expected:
            raise ValueError(
                f"cached calibration shape {tuple(calibration.shape)} != {expected}"
            )
        return calibration
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    calibration = build_packed_c4(tokenizer, num_sequences, sequence_length, seed)
    torch.save(calibration, cache_path)
    return calibration


@torch.no_grad()
def collect(
    model_name: str,
    output_dir: str | Path,
    calibration_cache: str | Path,
    num_sequences: int = 1_024,
    sequence_length: int = 2_048,
    batch_size: int = 1,
    seed: int = 42,
    chunk_tokens: int = 32_768,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict:
    def emit(status: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback(status)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for collection")
    torch.manual_seed(seed)
    emit(
        {
            "phase": "preparing_calibration",
            "model": model_name,
            "target_sequences": num_sequences,
            "sequence_length": sequence_length,
            "target_tokens": num_sequences * sequence_length,
            "completed_sequences": 0,
            "completed_tokens": 0,
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    calibration = load_or_build_calibration(
        tokenizer,
        Path(calibration_cache),
        num_sequences,
        sequence_length,
        seed,
    )

    emit(
        {
            "phase": "loading_model",
            "model": model_name,
            "target_sequences": num_sequences,
            "sequence_length": sequence_length,
            "target_tokens": num_sequences * sequence_length,
            "completed_sequences": 0,
            "completed_tokens": 0,
        }
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    model.config.use_cache = False

    output_dir = Path(output_dir)
    collector = StreamingObservationCollector(
        output_dir=output_dir,
        num_layers=model.config.num_hidden_layers,
        num_experts=model.config.num_experts,
        top_k=model.config.num_experts_per_tok,
        chunk_tokens=chunk_tokens,
        metadata={
            "model": model_name,
            "dataset": "allenai/c4",
            "dataset_source": C4_SHARD,
            "seed": seed,
            "num_sequences": num_sequences,
            "sequence_length": sequence_length,
            "target_tokens": num_sequences * sequence_length,
            "batch_size": batch_size,
            "dtype": "bfloat16",
        },
    )
    instrument_olmoe_model(model, collector)

    prefix_sequences = sorted(
        set(x for x in (41, 400, num_sequences) if x <= num_sequences)
    )
    started = time.perf_counter()
    wall_started = time.time()
    completed = 0
    for start in range(0, num_sequences, batch_size):
        end = min(start + batch_size, num_sequences)
        batch = calibration[start:end].to("cuda", non_blocking=True)
        outputs = model.model(
            input_ids=batch,
            use_cache=False,
            output_router_logits=False,
            return_dict=True,
        )
        del outputs, batch
        completed = end
        collector.flush_if_ready()
        if completed in prefix_sequences:
            collector.save_checkpoint(f"c4_{completed * sequence_length}_tokens")
        if completed % max(1, 16 // batch_size) == 0 or completed == num_sequences:
            elapsed = time.perf_counter() - started
            tokens = completed * sequence_length
            rate = tokens / elapsed
            remaining_tokens = num_sequences * sequence_length - tokens
            progress = {
                "phase": "collecting",
                "model": model_name,
                "target_sequences": num_sequences,
                "sequence_length": sequence_length,
                "target_tokens": num_sequences * sequence_length,
                "completed_sequences": completed,
                "completed_tokens": tokens,
                "progress_percent": 100.0 * completed / num_sequences,
                "elapsed_seconds": elapsed,
                "tokens_per_second": rate,
                "eta_seconds": remaining_tokens / rate if rate else None,
                "estimated_completion_unix": time.time() + remaining_tokens / rate if rate else None,
                "started_unix": wall_started,
                "max_gpu_gib": torch.cuda.max_memory_allocated() / (1024**3),
                "chunks_written": len(collector._chunk_manifest),
                "raw_bytes_written": sum(x["bytes"] for x in collector._chunk_manifest),
                "prefix_checkpoints": [
                    x * sequence_length for x in prefix_sequences if x <= completed
                ],
            }
            print(json.dumps(progress), flush=True)
            emit(progress)

    _, summary_path = collector.close()
    emit(
        {
            "phase": "analyzing",
            "model": model_name,
            "target_sequences": num_sequences,
            "sequence_length": sequence_length,
            "target_tokens": num_sequences * sequence_length,
            "completed_sequences": num_sequences,
            "completed_tokens": num_sequences * sequence_length,
            "progress_percent": 100.0,
        }
    )
    analysis_dir = output_dir / "analysis"
    report = run_analysis(summary_path, analysis_dir)
    elapsed = time.perf_counter() - started
    run_metrics = {
        "elapsed_seconds": elapsed,
        "tokens_per_second": num_sequences * sequence_length / elapsed,
        "max_gpu_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "summary_path": str(summary_path),
        "headline": report["headline"],
    }
    (output_dir / "run_metrics.json").write_text(
        json.dumps(run_metrics, indent=2) + "\n"
    )
    emit(
        {
            "phase": "complete",
            "model": model_name,
            "target_sequences": num_sequences,
            "sequence_length": sequence_length,
            "target_tokens": num_sequences * sequence_length,
            "completed_sequences": num_sequences,
            "completed_tokens": num_sequences * sequence_length,
            "progress_percent": 100.0,
            **run_metrics,
            "analysis_summary": report,
        }
    )
    return run_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="allenai/OLMoE-1B-7B-0924-Instruct")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calibration-cache", required=True)
    parser.add_argument("--num-sequences", type=int, default=1_024)
    parser.add_argument("--sequence-length", type=int, default=2_048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-tokens", type=int, default=32_768)
    args = parser.parse_args()
    print(json.dumps(collect(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
