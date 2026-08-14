import subprocess
import sys

import modal


# ============================================================
# Modal application
# ============================================================

app = modal.App("modegpt-olmoe")


# ============================================================
# Image
# ============================================================

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .uv_sync(".")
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


# ============================================================
# Persistent storage
# ============================================================

hf_cache = modal.Volume.from_name(
    "pruning-hf-cache",
    create_if_missing=True,
)

experiments_volume = modal.Volume.from_name(
    "pruning-experiments",
    create_if_missing=True,
)


# ============================================================
# Paths
# ============================================================

HF_HOME = "/root/.cache/huggingface"
PROJECT_ROOT = "/root/modegpt"
OUTPUT_DIR = "/outputs/OLMoE_saving"


# ============================================================
# Run OLMoE experiment
# ============================================================


@app.function(
    image=image,
    gpu="T4",
    timeout=60 * 60 * 6,  # 6 hours
    volumes={
        HF_HOME: hf_cache,
        "/outputs": experiments_volume,
    },
)
def run_olmoe():
    print("=" * 70)
    print("Starting OLMoE-1B-7B-0924-Instruct experiment")
    print("=" * 70)

    EXPERIMENTS = [
        {
            "Description": "no_pruning",
            "prune_experts": False,
            "strategy": None,
            "save_least_frequent": True,
            "save_most_frequent": True,
            "experiment_name": "no_pruning",
        },
        {
            "Description": "prune_frequent_top8_drop6",
            "prune_experts": True,
            "pruning_strategy": "frequent",
            "save_least_frequent": False,
            "save_most_frequent": False,
            "experiment_name": "prune_frequent_top8_drop6",
        },
        {
            "Description": "prune_least_frequent_drop6",
            "prune_experts": True,
            "pruning_strategy": "least_frequent",
            "save_least_frequent": False,
            "save_most_frequent": False,
            "experiment_name": "prune_least_frequent_drop6",
        },
    ]

    calibration_datasets = ["GSM8K", "gsm8k_prose", "alpaca", "CodeAlpaca"]

    for experiment in EXPERIMENTS:
        for calibration_data in calibration_datasets:
            command = [
                sys.executable,
                "-m",
                "src.run_modegpt",
                "--model",
                "allenai/OLMoE-1B-7B-0924-Instruct",
                "--device",
                "0",
                "--compression_ratio",
                "0.30",
                "--calib_size",
                "16",
                "--calibs_batch_size",
                "1",
                "--output_dir",
                OUTPUT_DIR,
                "--note",
                "OLMoE 7B-1B-instruct",
                "--dataset",
                calibration_data,
                "--include_answers",
                "--include_question",
                "--prune_experts",
                str(experiment["prune_experts"]).lower(),
                "--pruning_strategy",
                experiment["pruning_strategy"]
                if "pruning_strategy" in experiment
                else None,
                "--experiment_name",
                experiment["experiment_name"],
            ]

            print("\nRunning:")
            print(" ".join(command))
            print()

            subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                check=True,
            )

            # Persist Volume writes
            experiments_volume.commit()

            print("\n" + "=" * 70)
            print("Experiment completed successfully.")
            print(f"Results saved under: {OUTPUT_DIR}")
            print("=" * 70)


# ============================================================
# Local entrypoint
# ============================================================


@app.local_entrypoint()
def main():
    run_olmoe.remote()
