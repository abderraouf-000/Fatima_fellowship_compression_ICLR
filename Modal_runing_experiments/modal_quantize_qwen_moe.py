"""Run Qwen3-30B-A3B AWQ quantization and router-only pruning on Modal.

Run from the repository root:

    modal run Modal_runing_experiments/modal_quantize_qwen_moe.py
"""

from pathlib import Path

import modal


app = modal.App("modegpt-qwen3-moe-quantization")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("git")
    .uv_sync(".")
    .uv_pip_install(
        "llmcompressor>=0.10.0",
        "compressed-tensors",
        "torchvision",
        "bitsandbytes",
    )
    .add_local_dir(
        ".",
        remote_path="/root/modegpt",
        ignore=[
            ".git",
            ".venv",
            "__pycache__",
            "*.pyc",
            "*.pt",
            "*.pth",
            "*.safetensors",
            "outputs",
        ],
    )
)

hf_cache = modal.Volume.from_name("pruning-hf-cache", create_if_missing=True)
experiments_volume = modal.Volume.from_name(
    "pruning-experiments", create_if_missing=True
)

HF_HOME = "/root/.cache/huggingface"
PROJECT_ROOT = "/root/modegpt"
OUTPUT_ROOT = "/outputs/qwen3-30b-a3b"
MODEL_ID = "Qwen/Qwen3-30B-A3B"


def _normalize_modal_model_path(model_path: str) -> str:
    """Convert Git Bash's rewritten /outputs path back to the Modal path."""
    normalized = model_path.replace("\\", "/")
    outputs_marker = "/outputs/"
    if outputs_marker in normalized:
        return normalized[normalized.index(outputs_marker) :]
    if normalized.startswith("/") or ":" not in normalized:
        return normalized
    raise ValueError(
        "BitsAndBytes --model-path must be a Hugging Face model ID or a path "
        "on the mounted Modal Volume. A local Windows path is not available "
        "inside the Modal container."
    )


@app.function(
    image=image,
    # Qwen3-30B-A3B is about 60 GB in BF16 before calibration overhead.
    # A single 80 GB A100 is sufficient for the sequential compressor and is
    # substantially cheaper than the previous two-H100 configuration.
    gpu="A100-80GB",
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60 * 12,
    volumes={
        HF_HOME: hf_cache,
        "/outputs": experiments_volume,
    },
)
def quantize_model(
    strategy: str = "reap",
    compression_ratio: float = 0.25,
    calibration_samples: int = 512,
    max_seq_length: int = 2048,
    exclude_hitters: bool = False,
) -> str:
    """Quantize the BF16 model and return the persisted checkpoint path."""
    import sys

    sys.path.insert(0, PROJECT_ROOT)
    from src.quantize_qwen_moe import quantize

    output_dir = Path(OUTPUT_ROOT) / f"w4a16-{strategy}-{compression_ratio:g}"
    scores_path = Path(PROJECT_ROOT) / "src" / "scores.json"

    print(f"Quantizing {MODEL_ID} to {output_dir}")
    quantize(
        model_name=MODEL_ID,
        output_dir=str(output_dir),
        dataset_name="openai/gsm8k",
        dataset_config="main",
        split=f"train[:{calibration_samples}]",
        num_calibration_samples=calibration_samples,
        max_seq_length=max_seq_length,
        trust_remote_code=True,
        scores_path=scores_path,
        pruning_strategy=strategy,
        compression_ratio=compression_ratio,
        exclude_hitters=exclude_hitters,
    )

    experiments_volume.commit()
    print(f"Saved quantized model and router manifest under {output_dir}")
    return str(output_dir)


@app.function(
    image=image,
    # BF16 and BitsAndBytes loading both run on one 80 GB A100.
    gpu="A100-80GB",
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60 * 4,
    volumes={
        HF_HOME: hf_cache,
        "/outputs": experiments_volume,
    },
)




def test_quantized_model(
    backend: str = "awq",
    model_path: str = MODEL_ID,
    strategy: str = "reap",
    compression_ratio: float = 0.25,
    exclude_hitters: bool = False,
    eval_tasks: tuple[str, ...] = ("minerva_math500",),
    mc_tasks: tuple[str, ...] = (
        "arc_easy",
        "arc_challenge",
        "hellaswag",
        "piqa",
        "winogrande",
        "mmlu",
    ),
    eval_limit: int | None = None,
    eval_batch_size: int = 1,
    allow_code_eval: bool = False,
) -> None:
    """Load, prune, generate, and evaluate the selected model."""
    import sys
    import json
    import os
    from argparse import Namespace

    sys.path.insert(0, PROJECT_ROOT)
    if allow_code_eval:
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    if backend == "bitsandbytes":
        from src.quantize_qwen_moe import load_pruned_bitsandbytes_model
    elif backend == "awq":
        from src.quantize_qwen_moe import load_pruned_quantized_model
    elif backend == "bf16":
        from src.quantize_qwen_moe import load_pruned_bf16_model
    else:
        raise ValueError("backend must be 'awq', 'bitsandbytes', or 'bf16'")

    output_dir = (
        Path(OUTPUT_ROOT) / f"w4a16-{strategy}-{compression_ratio:g}"
        if backend == "awq"
        else Path(model_path)
    )
    scores_path = Path(PROJECT_ROOT) / "src" / "scores.json"

    print(f"Loading {backend} model from {output_dir}")
    if backend == "bitsandbytes":
        loader = load_pruned_bitsandbytes_model
    elif backend == "awq":
        loader = load_pruned_quantized_model
    else:
        loader = load_pruned_bf16_model

        
    model, tokenizer = loader(
        path=output_dir, scores_path=scores_path, strategy=strategy,
        compression_ratio=compression_ratio,
        exclude_hitters=exclude_hitters, trust_remote_code=True,
    )
    inputs = tokenizer(
        "Write a quicksort in Python.",
        return_tensors="pt",
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=256)
    print(tokenizer.decode(output[0], skip_special_tokens=True))

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()

    evaluation_dir = Path(OUTPUT_ROOT) / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    from src.mc_eval import evaluate_model

    def print_previous_evaluation_results(metrics_dir: Path) -> None:
        """Print JSON results already present before starting an evaluation."""
        for file in sorted(metrics_dir.iterdir()):
            if file.suffix != ".json":
                continue
            with file.open(encoding="utf-8") as results_file:
                results = json.load(results_file)
            print(f"Previous evaluation results for {file.name}:")
            if "mmlu" in results.get("results", {}):
                print(f"✅ MMLU results: {results['results']['mmlu']}")
            else:
                print(json.dumps(results.get("results", {}), indent=4))

    eval_args = Namespace(
        model=None,
        batch_size=eval_batch_size,
        pruned_layer=0,
        tasks=list(eval_tasks),
        limit=eval_limit,
        exclude_hitters=exclude_hitters,
        compression_ratio=compression_ratio,
        pruning_strategy=strategy,
        calibration_size=0,
        normalize_explainability_scores=False,
        explainability_calculation_method="router_only",
        explainability_type="selected",
        iterative_pruning=False,
        experts_per_iteration=0,
        save_directory=evaluation_dir,
    )
    print_previous_evaluation_results(evaluation_dir)
    print("Running lm_eval evaluation through src.mc_eval...", flush=True)
    task_scores = evaluate_model(
        args=eval_args, model=model, tokenizer=tokenizer
    )
    mc_evaluation_dir = evaluation_dir / "mc"
    mc_evaluation_dir.mkdir(parents=True, exist_ok=True)
    mc_args = Namespace(**vars(eval_args))
    mc_args.tasks = list(mc_tasks)
    mc_args.save_directory = mc_evaluation_dir
    if mc_tasks:
        print_previous_evaluation_results(mc_evaluation_dir)
        print("Running MC evaluation through src.mc_eval...", flush=True)
        mc_scores = evaluate_model(
            args=mc_args, model=model, tokenizer=tokenizer
        )
    else:
        mc_scores = []

    results_path = (
        evaluation_dir
        / f"{backend}-{strategy}-ratio{compression_ratio:g}.json"
    )
    results_path.write_text(
        json.dumps(
            {
                "model": model_path,
                "backend": backend,
                "strategy": strategy,
                "compression_ratio": compression_ratio,
                "exclude_hitters": exclude_hitters,
                "tasks": list(eval_tasks),
                "limit": eval_limit,
                "batch_size": eval_batch_size,
                "scores": task_scores,
                "mc_tasks": list(mc_tasks),
                "mc_scores": mc_scores,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    experiments_volume.commit()
    print(f"Saved evaluation results to {results_path}")


@app.local_entrypoint()
def main(
    backend: str = "awq",
    model_path: str = MODEL_ID,
    strategy: str = "reap",
    compression_ratio: float = 0.25,
    calibration_samples: int = 512,
    max_seq_length: int = 2048,
    exclude_hitters: bool = False,
    eval_tasks: str = "minerva_math500",
    mc_tasks: str = (
        "arc_easy,arc_challenge,hellaswag,piqa,winogrande,mmlu"
    ),
    eval_limit: int | None = None,
    eval_batch_size: int = 1,
    allow_code_eval: bool = False,
):
    # BF16 and BitsAndBytes load the original Hugging Face checkpoint directly.
    # AWQ creates its own checkpoint before the test stage.
    if backend in {"bitsandbytes", "bf16"}:
        model_path = _normalize_modal_model_path(model_path)
    if backend == "awq":
        quantize_model.remote(
            strategy=strategy,
            compression_ratio=compression_ratio,
            calibration_samples=calibration_samples,
            max_seq_length=max_seq_length,
            exclude_hitters=exclude_hitters,
        )
        model_path = str(
            Path(OUTPUT_ROOT) / f"w4a16-{strategy}-{compression_ratio:g}"
        )
    elif backend not in {"bitsandbytes", "bf16"}:
        raise ValueError("backend must be 'awq', 'bitsandbytes', or 'bf16'")
    test_quantized_model.remote(
        backend=backend,
        model_path=model_path,
        strategy=strategy,
        compression_ratio=compression_ratio,
        exclude_hitters=exclude_hitters,
        eval_tasks=tuple(
            task.strip() for task in eval_tasks.split(",") if task.strip()
        ),
        mc_tasks=tuple(
            task.strip() for task in mc_tasks.split(",") if task.strip()
        ),
        eval_limit=eval_limit,
        eval_batch_size=eval_batch_size,
        allow_code_eval=allow_code_eval,
    )
