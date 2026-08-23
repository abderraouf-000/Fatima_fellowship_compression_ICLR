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
    gpu="T4",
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

    
    EXPERIMENTS = [

        # {
        #     "Description": "no_pruning",
        #     "prune_experts": False,
        #     "strategy": None,
        #     "save_least_frequent": True,
        #     "save_most_frequent": True,
        #     "experiment_name": "no_pruning",
        # },


        # {
        #     "Description": "Subspace explainability calculation",
        #     "prune_experts": False,
        #     "experiment_name": "subspace_explainability",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": True,
        #     "layer_idx_to_prune": 0,
        # },

        
        
        
        
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": False,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":False,
        #     "subspace_explainability_calculation": True,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_multiply",
        #     "compression_ratio": 0.25,
        #     "calibrate": True,
        # },






        
        
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_multiply",
        #     "compression_ratio": 0.5,
        #     "calibrate": False,
        # },

        
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_add",
        #     "compression_ratio": 0.5,
        #     "calibrate": False,
        # },
        


        {
            "Description": "Pruning Validation of explainability assumption",
            "prune_experts": True,
            "experiment_name": "subspace_explainability_validation",
            "extrinsic_eval":True,
            "subspace_explainability_calculation": False,
            "layer_idx_to_prune": 0,
            "pruning_strategy": "inverse_explainability_only",
            "compression_ratio": 0.5,
            "calibrate": False,
        },

        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": False,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":False,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_only",
        #     "compression_ratio": 0.5,
        #     "calibrate": False,
        # },

        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": False,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":False,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_only",
        #     "compression_ratio": 0.5,
        #     "calibrate": False,
        #     "prune_all_layers": True,
        # },













        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_frequent_routing_score",
        #     "compression_ratio": 0.25,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_only",
        #     "compression_ratio": 0.25,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_and_routing_score_multiply",
        #     "compression_ratio": 0.5,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "least_frequent_routing_score",
        #     "compression_ratio": 0.5,
        # },




        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 0,
        #     "pruning_strategy": "explainability_only",
        #     "compression_ratio": 0.5,
        #     "calibrate": False,
        # },


        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "experiment_name": "subspace_explainability_validation",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 13,
        # },


        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "pruning_strategy": "explainability_and_routing_score",
        #     "experiment_name": "subspace_explainability",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 13,
        #     "compression_ratio": 0.25,
        # },
        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "pruning_strategy": "explainability_only",
        #     "experiment_name": "subspace_explainability",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 13,
        #     "compression_ratio": 0.25,
        # },

        # {
        #     "Description": "Pruning Validation of explainability assumption",
        #     "prune_experts": True,
        #     "pruning_strategy": "REAP",
        #     "experiment_name": "subspace_explainability",
        #     "extrinsic_eval":True,
        #     "subspace_explainability_calculation": False,
        #     "layer_idx_to_prune": 13,
        #     "compression_ratio": 0.5,
        # },
        # {
        #     "Description": "prune_least_frequent_drop6",
        #     "prune_experts": True,
        #     "pruning_strategy": "least_frequent",
        #     "save_least_frequent": False,
        #     "save_most_frequent": False,
        #     "experiment_name": "prune_least_frequent_drop6",
        # },
    ]

    # calibration_datasets = ["GSM8K", "gsm8k_prose", "alpaca", "CodeAlpaca"];

    # calibration_datasets = ["CodeAlpaca"];
    # calibration_datasets = ["GSM8K", "CodeAlpaca"];
    calibration_datasets = ["GSM8K"];
    # calibration_datasets = ["GSM8K", "alpaca", "CodeAlpaca"];

    task_eval_datasets = ["gsm8k"];

    task_eval_limits = [0.1];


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

                "--compression_ratio",
                "0.30",

                "--calib_size",
                "256",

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
            ];


            if task_eval_limits[i] is not None:
                command.extend([
                    "--eval_size_limit",
                    str(task_eval_limits[i]),
                ])

            if experiment["prune_experts"]:
                command.append("--prune_experts")


            if experiment.get("extrinsic_eval"):
                command.append("--extrinsic_eval")

            if experiment.get("calibrate"):
                command.append("--calibrate")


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
