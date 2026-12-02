from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal


app = modal.App("experiment-one")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .uv_sync(".")
    .add_local_dir(
        ".",
        remote_path="/root/experiment",
        ignore=[".git", ".venv", "__pycache__", "*.pyc", "outputs"],
    )
)

hf_cache = modal.Volume.from_name("experiment-one-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("experiment-one-results", create_if_missing=True)


@app.function(image=image, timeout=60 * 20)
def test_suite():
    subprocess.run(
        ["python", "-m", "pytest", "-q", "tests/test_reap_rank_sweep_collector.py", "tests/test_reap_rank_sweep_analysis.py"],
        cwd="/root/experiment",
        check=True,
    )
    return "tests passed"


@app.function(
    image=image,
    gpu="L40S",
    timeout=60 * 60 * 6,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/results": results,
    },
)
def run(
    num_sequences: int = 8,
    sequence_length: int = 2_048,
    batch_size: int = 1,
    model_name: str = "allenai/OLMoE-1B-7B-0924-Instruct",
):
    sys.path.insert(0, "/root/experiment")
    from src.reap_rank_sweep.run_collection import collect

    run_name = model_name.rsplit("/", 1)[-1]
    output_dir = f"/results/{run_name}/c4_seed42_{num_sequences}x{sequence_length}"
    cache_path = f"/results/calibration/c4_seed42_{num_sequences}x{sequence_length}.pt"

    def publish(status):
        status = {**status, "updated_unix": time.time(), "output_dir": output_dir}
        target = Path("/results/status.json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(target)
        results.commit()

    try:
        metrics = collect(
            model_name=model_name,
            output_dir=output_dir,
            calibration_cache=cache_path,
            num_sequences=num_sequences,
            sequence_length=sequence_length,
            batch_size=batch_size,
            progress_callback=publish,
        )
        results.commit()
        hf_cache.commit()
        return metrics
    except Exception as exc:
        publish(
            {
                "phase": "failed",
                "model": model_name,
                "target_sequences": num_sequences,
                "sequence_length": sequence_length,
                "target_tokens": num_sequences * sequence_length,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        raise


@app.local_entrypoint()
def main(
    num_sequences: int = 8,
    sequence_length: int = 2_048,
    batch_size: int = 1,
    model_name: str = "allenai/OLMoE-1B-7B-0924-Instruct",
):
    print(
        run.remote(
            num_sequences=num_sequences,
            sequence_length=sequence_length,
            batch_size=batch_size,
            model_name=model_name,
        )
    )
