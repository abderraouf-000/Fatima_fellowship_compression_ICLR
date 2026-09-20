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
    gpu="L4",
    secrets=[modal.Secret.from_name("huggingface")],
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

    # import shutil
    # from pathlib import Path

    # # ============================================================
    # # Delete previous plots
    # # ============================================================
    # plots_dir = Path(
    #     "/outputs/OLMoE_saving/GSM8K/"
    #     "MLP_subspace_explainability_metric_validation/plots"
    # )

    # if plots_dir.exists():
    #     print(f"Deleting existing directory: {plots_dir}")
    #     shutil.rmtree(plots_dir)
    #     print("✔ Directory deleted")
    # else:
    #     print(f"Directory does not exist: {plots_dir}")
    # 

    EXPERIMENTS = [
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": False,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": False,
        #     "subspace_explainability_calculation": True,
        #     "explainability_calculation_method": "cosine_similarity",
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_routing_score",
        #     "explainability_type": "all",
        #     "compression_ratio": 0.25,
        #     "exclude_hitters": False,
        #     "calibrate": True,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_routing_score",
        #     "explainability_type": "all",
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        #     },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "explainability_calculation_method": "cosine_similarity",
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_and_norm_multiply",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_multiply",
        #     "explainability_type": "selected",
        #     "explainability_calculation_method": "cosine_similarity",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },

        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "Theoretical_formulation_of_subspace_explainability_reap_score",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "explainability_calculation_method": "subspace_explainability",
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "new_reap_score",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "Theoretical_formulation_of_subspace_explainability_reap_score",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "explainability_calculation_method": "subspace_explainability",
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "reap_score",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },

        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "Theoretical_formulation_of_subspace_explainability_reap_score",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "explainability_calculation_method": "subspace_explainability",
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_multiply",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },


        {
            "Description": "Pruning Validation of explainability assumption",
            "prune_experts": False,
            "experiment_name": "Theoretical_formulation_of_subspace_explainability_reap_score_1",
            "extrinsic_eval": False,
            "subspace_explainability_calculation": True,
            "layer_idx_to_prune": 0,
            "pruning_strategy": "least_frequency",
            "explainability_calculation_method": "subspace_explainability",
            "explainability_type": "selected",
            "normalize_explainability_scores": False,
            "compression_ratio": 0.25,
            "exclude_hitters":False,
            "calibrate": True,
        },

        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_frequency",
        #     "explainability_calculation_method": "cosine_similarity",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "reap_score",
        #     "explainability_calculation_method": "cosine_similarity",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },



        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_and_norm_multiply",
        #     "explainability_calculation_method": "cosine_similarity",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },


        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_5",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_multiply",
        #     "explainability_calculation_method": "cosine_similarity",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },




        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "reap_score",
        #     "explainability_type": "all",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "reap_score",
        #     "explainability_type": "all",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "routing_and_inverse_explainability",
        #     "explainability_type": "unselected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "routing_and_inverse_explainability",
        #     "explainability_type": "unselected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },
        # {
        # "Description": "Pruning Validation of explainability assumption",
        # "prune_experts": True,
        # "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        # "extrinsic_eval": True,
        # "subspace_explainability_calculation": False,
        # "layer_idx_to_prune": 0,
        # "pruning_strategy": "least_frequency",
        # "explainability_type": "all",
        # "compression_ratio": 0.25,
        # "exclude_hitters":False,
        # "calibrate": False,
        # },
        # {
        # "Description": "Pruning Validation of explainability assumption",
        # "prune_experts": True,
        # "experiment_name": "MLP_subspace_explainability_metric_validation_2",
        # "extrinsic_eval": True,
        # "subspace_explainability_calculation": False,
        # "layer_idx_to_prune": 0,
        # "pruning_strategy": "least_frequency",
        # "explainability_type": "all",
        # "compression_ratio": 0.5,
        # "exclude_hitters":False,
        # "calibrate": False,
        # },
    ]

    # calibration_datasets = ["GSM8K", "gsm8k_prose", "alpaca", "CodeAlpaca"];

    calibration_datasets = ["GSM8K"]
    # calibration_datasets = ["GSM8K", "CodeAlpaca"];
    # calibration_datasets = ["GSM8K"]
    # calibration_datasets = ["GSM8K", "alpaca", "CodeAlpaca"];

    # task_eval_datasets = ["mathqa"]
    task_eval_datasets = ["gsm8k"]
    # task_eval_datasets = ["humaneval"]

    task_eval_limits = [0.15]
    # task_eval_limits = [None];

    for experiment in EXPERIMENTS:
        for i, calibration_data in enumerate(calibration_datasets):
            command = [
                sys.executable,
                "-m",
                "src.RL_experiment_runner",
                "--model",
                "allenai/OLMoE-1B-7B-0924-Instruct",
                "--device",
                "0",
                "--calib_size",
                "24",
                "--calibs_batch_size",
                "1",
                "--output_dir",
                OUTPUT_DIR,
                "--note",
                "OLMoE 7B-1B-instruct",
                "--pruning_strategy",
                experiment["pruning_strategy"],
                "--dataset",
                calibration_data,
                "--eval_task",
                task_eval_datasets[i],
                "--compression_ratio",
                str(experiment["compression_ratio"]),
                "--layer_idx_to_prune",
                str(experiment["layer_idx_to_prune"]),
                "--include_answers",
                "--include_question",
                "--experiment_name",
                experiment["experiment_name"],
            ]




            if task_eval_limits[i] is not None:
                command.extend(
                    [
                        "--eval_size_limit",
                        str(task_eval_limits[i]),
                    ]
                )

            if experiment.get("explainability_calculation_method"):
                command.extend(
                    [
                        "--explainability_calculation_method",
                        str(experiment["explainability_calculation_method"]),
                    ]
                )

            if experiment.get("explainability_type"):
                command.extend(
                    [
                        "--explainability_type",
                        str(experiment["explainability_type"]),
                    ]
                )
            if experiment.get("exclude_hitters"):
                command.extend(
                    [
                        "--exclude_hitters",
                    ]
                )

            if experiment["prune_experts"]:
                command.append("--prune_experts")

            if experiment.get("extrinsic_eval"):
                command.append("--extrinsic_eval")

            if experiment.get("calibrate"):
                command.append("--calibrate")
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
    run_olmoe.remote()
