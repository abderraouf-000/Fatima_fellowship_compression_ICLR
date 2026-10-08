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

    import shutil
    from pathlib import Path

    plots_dir = Path(
        "/outputs/OLMoE_saving/GSM8K/"
        "Theoretical_formulation_of_subspace_explainability_reap_score_2"
    )

    if plots_dir.exists():

        print(f"Deleting existing directory: {plots_dir}")
        shutil.rmtree(plots_dir)
        print("✔ Directory deleted");
    
    else:

        print(f"Directory does not exist: {plots_dir}")
    



    EXPERIMENTS = [


        # {
        #     "Description": "Iterative pruning with recalculated REAP scores",
        #     "prune_experts": False,
        #     "iterative_pruning": False,
        #     "experts_per_iteration": 4,
        #     "pruning_checkpoint_iteration": 16,
        #     "experiment_name": "replacement_aware_experimentation_high_scale",
        #     "extrinsic_eval": False,
        #     "subspace_explainability_calculation": True,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "replacement_aware_new_reap_score_add_squarednorm_invertcosine",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "resume_from_latest_iteration": False,
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters": False,
        #     "calibrate": True,
        # },


        # {
        #     "Description": "Iterative pruning with recalculated REAP scores",
        #     "prune_experts": True,
        #     "iterative_pruning": True,
        #     "experts_per_iteration": 16,
        #     "pruning_checkpoint_iteration": 1,
        #     "experiment_name": "iterative_new_reap_score_add_squarednorm_invertcosine_replacement_aware_high_scale_new",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "replacement_aware_new_reap_score_add_squarednorm_invertcosine",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "resume_from_latest_iteration": False,
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters": False,
        #     "calibrate": False,
        # },
        
        # {
        #     "Description": "Iterative pruning with recalculated REAP scores",
        #     "prune_experts": True,
        #     "iterative_pruning": True,
        #     "experts_per_iteration": 1,
        #     "pruning_checkpoint_iteration": 15,
        #     "experiment_name": "iterative_new_reap_score_add_squarednorm_invertcosine_1",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "new_reap_score_add_squarednorm_invertcosine",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.2,
        #     "exclude_hitters": False,
        #     "calibrate": False,
        # },
        
        # {
        #     "Description": "Iterative pruning with recalculated REAP scores",
        #     "prune_experts": True,
        #     "iterative_pruning": True,
        #     "experts_per_iteration": 1,
        #     "pruning_checkpoint_iteration": 15,
        #     "experiment_name": "iterative_new_reap_score_add_squarednorm_invertcosine",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "new_reap_score_add_squarednorm_invertcosine",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.25,
        #     "exclude_hitters": False,
        #     "calibrate": False,
        # },
        
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "Theoretical_formulation_of_subspace_explainability_reap_score_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_frequency",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.03,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },

        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "Theoretical_formulation_of_subspace_explainability_reap_score_2",
        #     "extrinsic_eval": True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "reap_score",
        #     "explainability_calculation_method": "subspace_explainability",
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
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_frequency",
        #     "explainability_calculation_method": "subspace_explainability",
        #     "explainability_type": "selected",
        #     "normalize_explainability_scores": False,
        #     "compression_ratio": 0.5,
        #     "exclude_hitters":False,
        #     "calibrate": False,
        # },



    ]

    # Evaluate the same calibrated model with each pruning signal. The
    # experiment name intentionally matches the calibration run above so all
    # strategies reuse its saved router and REAP statistics.




    evaluation_strategies = [
        # "hope_score",
        "hope_score_add_unnormalized",
        # "hope_score_add_balanced_10pct",
        "least_frequency",
        "hope_score_add",
        "reap_score",
    ];

    EXPERIMENTS.extend(
        {
            "Description": f"Non-iterative pruning evaluation: {strategy}",
            "prune_experts": True,
            "iterative_pruning": False,
            "experts_per_iteration": 16,
            "pruning_checkpoint_iteration": 16,
            "experiment_name": "replacement_aware_experimentation_high_scale",
            "extrinsic_eval": True,
            "subspace_explainability_calculation": False,
            "layer_idx_to_prune": 0,
            "pruning_strategy": strategy,
            "explainability_calculation_method": "subspace_explainability",
            "explainability_type": "selected",
            "normalize_explainability_scores": False,
            "compression_ratio": 0.25,
            "exclude_hitters": False,
            "calibrate": False,}
        for strategy in evaluation_strategies
    )







    # iterative_evaluation_strategies = [
    #     "replacement_aware_new_reap_score_add_squarednorm_invertcosine",
    #     "new_reap_score_add_squarednorm_invertcosine",
    #     "new_reap_score_add_squarednorm_cosine",
    # ]








    # EXPERIMENTS.extend(
    #     {
    #         "Description": f"Iterative pruning evaluation: {strategy}",
    #         "prune_experts": True,
    #         "iterative_pruning": True,
    #         "experts_per_iteration": 4,
    #         "pruning_checkpoint_iteration": 4,
    #         "experiment_name": "iterative_new_reap_score_add_squarednorm_invertcosine_replacement_aware_high_scale_new_7_replacement_aware",
    #         "extrinsic_eval": True,
    #         "subspace_explainability_calculation": False,
    #         "layer_idx_to_prune": 0,
    #         "pruning_strategy": strategy,
    #         "explainability_calculation_method": "subspace_explainability",
    #         "explainability_type": "selected",
    #         "resume_from_latest_iteration": False,
    #         "normalize_explainability_scores": False,
    #         "compression_ratio": 0.25,
    #         "exclude_hitters": False,
    #         "calibrate": False,
    #     }
    #     for strategy in iterative_evaluation_strategies
    # )





    # calibration_datasets = ["GSM8K", "gsm8k_prose", "alpaca", "CodeAlpaca"];

    calibration_datasets = ["GSM8K"]
    # Set this to entries such as "alpaca:20,gsm8k:30,CodeAlpaca:50"
    # to run a mixed calibration. Leave empty to use calibration_datasets.
    calibration_mixtures = ["alpaca:30,GSM8K:35,CodeAlpaca:35",]

    # calibration_datasets = ["GSM8K", "CodeAlpaca"];
    # calibration_datasets = ["GSM8K"]
    # calibration_datasets = ["GSM8K", "alpaca", "CodeAlpaca"];

    # task_eval_datasets = ["aime"]
    # task_eval_datasets = ["mathqa"]
    # task_eval_datasets = ["aime"]
    task_eval_datasets = ["mbpp"]

    task_eval_limits = [None];
    # task_eval_limits = [None];

    calibration_runs = (
        [(f"mixture_{index}", mixture) for index, mixture in enumerate(calibration_mixtures)]
        if calibration_mixtures
        else [(dataset, "") for dataset in calibration_datasets]
    )

    for experiment in EXPERIMENTS:
        for i, (calibration_data, calibration_mixture) in enumerate(calibration_runs):
            command = [
                sys.executable,
                "-m",
                "src.RL_experiment_runner",
                "--model",
                "allenai/OLMoE-1B-7B-0924-Instruct",
                "--device",
                "0",
                "--calib_size",
                "1256",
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
                task_eval_datasets[i % len(task_eval_datasets)],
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
                command.append("--iterative_pruning")
                command.extend(
                    [
                        "--experts_per_iteration",
                        str(experiment["experts_per_iteration"]),
                    ]
                )
                command.extend(
                    [
                        "--pruning_checkpoint_iteration",
                        str(experiment["pruning_checkpoint_iteration"]),
                    ]
                )
                if experiment.get("resume_from_latest_iteration"):
                    command.append("--resume_from_latest_iteration")



            eval_limit = task_eval_limits[i % len(task_eval_limits)]
            if eval_limit is not None:
                command.extend(
                    [
                        "--eval_size_limit",
                        str(eval_limit),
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
    run_olmoe.remote()
