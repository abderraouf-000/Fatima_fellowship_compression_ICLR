"""Run Qwen3-30B-A3B calibration and pruning experiments on Modal.

This follows the orchestration pattern in ``RL_exploration_experiments.py``:
one calibration run writes router and expert statistics, then evaluation runs
reuse those artifacts with different pruning strategies.

Run from the repository root:

    modal run Modal_runing_experiments/modal_run_qwen_moe_experiments.py
"""

import subprocess
import sys

import modal


# ============================================================
# Modal application
# ============================================================

app = modal.App("modegpt-qwen3-moe-experiments")


# ============================================================
# Image
# ============================================================

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("git")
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


@app.function(
    image=image,
    timeout=60 * 30,
    volumes={"/outputs": experiments_volume},
)
def visualize_cosine_redundancy():
    """Create cosine-redundancy plots from the saved Qwen experiment."""
    import sys
    from pathlib import Path

    sys.path.insert(0, PROJECT_ROOT)
    from src.visualizers.visualize_utils import plot_cosine_redundancy

    experiment_dir = Path(
        "/outputs/Qwen3-30B-A3B_saving/CodeAlpaca/Qwen_CodeAlpaca_only"
    )
    cosine_statistics_dir = experiment_dir / "tensors" / "cosine_statistics"
    plots_dir = experiment_dir / "plots"

    statistics_paths = sorted(cosine_statistics_dir.glob("layer_*_cosine_statistics.pt"))
    if not statistics_paths:
        raise FileNotFoundError(
            f"No cosine statistics found in {cosine_statistics_dir}"
        )

    for statistics_path in statistics_paths:
        layer_idx = int(statistics_path.stem.split("_")[1])
        plot_cosine_redundancy(
            cosine_statistics_dir=cosine_statistics_dir,
            layer_idx=layer_idx,
            plots_dir=plots_dir,
        )

    experiments_volume.commit()
    print(f"Saved cosine-redundancy plots to {plots_dir}")


# ============================================================
# Paths and model settings
# ============================================================

HF_HOME = "/root/.cache/huggingface"
PROJECT_ROOT = "/root/modegpt"
OUTPUT_DIR = "/outputs/Qwen3-30B-A3B_saving"
MODEL_ID = "Qwen/Qwen3-30B-A3B"

# Qwen3-30B-A3B has 128 routed experts and uses top-8 routing.
NUM_EXPERTS_PER_TOKEN = 8
DEFAULT_SEED = 47


# ============================================================
# Run Qwen3-30B-A3B experiments
# ============================================================

@app.function(
    image=image,
    gpu="A100-80GB",
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60 * 12,
    volumes={
        HF_HOME: hf_cache,
        "/outputs": experiments_volume,
    },
)


def run_qwen3_moe(seed: int = DEFAULT_SEED):


    print("=" * 70)
    print("Starting Qwen3-30B-A3B calibration and pruning experiments")
    print("=" * 70)
    import shutil
    from pathlib import Path

    plots_dir = Path(
        # "/outputs/Qwen3-30B-A3B_saving/alpaca_30__GSM8K_35__CodeAlpaca_35"
        # "/mixed_calibration_Qwen_2"
        "/outputs/Qwen3-30B-A3B_saving/CodeAlpaca/mixed_calibration_Qwen_Code_only/tensors/activations"
        # "/outputs/OLMoE_saving/GSM8K/"
        # "iterative_new_reap_score_add_squarednorm_invertcosine_replacement_aware_high_scale_new_6"
    )

    # plots_dir = Path(
    #     "/outputs/OLMoE_saving/GSM8K/"
    #     "iterative_new_reap_score_add_squarednorm_invertcosine_replacement_aware_high_scale_new_6"
    # )

    if plots_dir.exists():

        print(f"Deleting existing directory: {plots_dir}")
        shutil.rmtree(plots_dir)
        print("✔ Directory deleted");
    
    else:

        print(f"Directory does not exist: {plots_dir}")
    

    # The calibration experiment must run first. Evaluation experiments below
    # intentionally use the same experiment name so they load its artifacts.



    calibration_experiment_name = "mixed_calibration_Qwen_math_only_Tulu_math_2";




    experiments = [
        # {
        #     "Description": "Mixed calibration for Qwen REAP and replaceability statistics",
        #     "prune_experts": False,
        #     "iterative_pruning": False,
        #     "experts_per_iteration": 1,
        #     "pruning_checkpoint_iteration": 15,
        #     "experiment_name": calibration_experiment_name,
        #     "extrinsic_eval": False,
        #     "subspace_explainability_calculation": True,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "reap_score",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "resume_from_latest_iteration": False,
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters": False,
        #     "calibrate": True,
        # },
    ]

    # Evaluate the same calibrated model with each saved pruning signal.
    evaluation_strategies = [
        "replaceablity_only_score",
        # "replaceability_score_norm_unsquared",
        "reap_score",
        # "reap_squared",
        "least_frequency",
    ]


    
    
    experiments.extend(
        {
            "Description": f"Non-iterative pruning evaluation: {strategy}",
            "prune_experts": True,
            "iterative_pruning": False,
            "experts_per_iteration": 1,
            "pruning_checkpoint_iteration": 15,
            "experiment_name": calibration_experiment_name,
            "extrinsic_eval": True,
            "subspace_explainability_calculation": False,
            "layer_idx_to_prune": 0,
            "pruning_strategy": strategy,
            "explainability_calculation_method": "subspace_explainability",
            "explainability_type": "selected",
            "resume_from_latest_iteration": False,
            "normalize_explainability_scores": False,
            "compression_ratio": 0.5,
            "exclude_hitters": False,
            "calibrate": False,
        }
        for strategy in evaluation_strategies

    )


    # calibration_mixtures = ["alpaca:30,GSM8K:35,CodeAlpaca:35"];
    calibration_mixtures = [];
    
    # calibration_mixtures = [
        # "allenai/tulu-3-sft-personas-math:50,CodeA`lpaca:50",
    # ]

    calibration_datasets = ["allenai/tulu-3-sft-personas-math"];

    # calibration_datasets = [];

    task_eval_datasets = ["minerva_math500"]
    # task_eval_datasets = ["mathqa"]
    task_eval_limits = [None]

    calibration_runs = (
        [
            (f"mixture_{index}", mixture)
            for index, mixture in enumerate(calibration_mixtures)
        ]
        if calibration_mixtures
        else [(dataset, "") for dataset in calibration_datasets]
    )

    for experiment in experiments:
        for index, (calibration_data, calibration_mixture) in enumerate(
            calibration_runs
        ):
            command = [
                sys.executable,
                "-m",
                "src.RL_experiment_runner",
                "--model",
                MODEL_ID,
                "--device",
                "0",
                "--calib_size",
                "512",
                "--calibs_batch_size",
                "1",
                "--seed",
                str(experiment.get("seed", seed)),
                "--output_dir",
                OUTPUT_DIR,
                "--note",
                "Qwen3-30B-A3B",
                "--pruning_strategy",
                experiment["pruning_strategy"],
                "--dataset",
                calibration_data,
                "--eval_task",
                task_eval_datasets[index % len(task_eval_datasets)],
                "--compression_ratio",
                str(experiment["compression_ratio"]),
                "--layer_idx_to_prune",
                str(experiment["layer_idx_to_prune"]),
                "--include_answers",
                "--include_question",
                "--experiment_name",
                experiment["experiment_name"],
            ]

            if experiment.get("iterative_pruning"):
                command.extend(
                    [
                        "--iterative_pruning",
                        "--experts_per_iteration",
                        str(experiment["experts_per_iteration"]),
                        "--pruning_checkpoint_iteration",
                        str(experiment["pruning_checkpoint_iteration"]),
                    ]
                )
                if experiment.get("resume_from_latest_iteration"):
                    command.append("--resume_from_latest_iteration")

            eval_limit = task_eval_limits[index % len(task_eval_limits)]
            if eval_limit is not None:
                command.extend(["--eval_size_limit", str(eval_limit)])

            if experiment.get("explainability_calculation_method"):
                command.extend(
                    [
                        "--explainability_calculation_method",
                        experiment["explainability_calculation_method"],
                    ]
                )

            if experiment.get("explainability_type"):
                command.extend(
                    ["--explainability_type", experiment["explainability_type"]]
                )

            if experiment.get("exclude_hitters"):
                command.append("--exclude_hitters")
            if experiment["prune_experts"]:
                command.append("--prune_experts")
            if experiment.get("extrinsic_eval"):
                command.append("--extrinsic_eval")
            if experiment.get("calibrate"):
                command.append("--calibrate")
            if calibration_mixture:
                command.extend(["--calibration_mixture", calibration_mixture])
            if experiment.get("normalize_explainability_scores"):
                command.append("--normalize_explainability_scores")
            if experiment["subspace_explainability_calculation"]:
                command.append("--subspace_explainability_calculation")
            if experiment.get("prune_all_layers"):
                command.append("--prune_all_layers")

            print("\nRunning:")
            print(" ".join(command))
            print()

            subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                check=True,
            )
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
    run_qwen3_moe.remote(seed=DEFAULT_SEED)
