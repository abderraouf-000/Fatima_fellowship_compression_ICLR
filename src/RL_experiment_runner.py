import logging
import os
from pathlib import Path

from src.adapters.OLMoEAdapter import CustomSparseMoEBlock
from src.main_utilities import (
    compute_expert_pruning_sets,
    create_experiment_directories,
)

import torch

from src.mc_eval import evaluate_model
from src.model_utils import start_memory_usage_worker
from src.calibration import load_calibs
import itertools
import transformers.modeling_utils as tm
# from src.compression.compress_mlp import compress_nystrom

# from src.compression.compress_qk import compress_qk
# from src.compression.compress_vo import compress_vo

# from src.compression_utils import (
#     allocate_global_sparsity,
# )
import pickle

# from src.eval import (
#     compute_perplexity,
# )
from argparse import Namespace


from src.model_utils import (
    reload_compressed_model,
)

import os

os.environ["HF_ALLOW_CODE_EVAL"] = "1"
os.environ["confirm_run_unsafe_code"] = "True"

from src.adapters.model_adapter import ModelAdapter
from src.adapters.CompressionConfig import CompressionConfig

import gc


import optuna

from src.visualizers.router_statistics import RouterStatisticsVisualizer


logger = logging.getLogger("MoDeGPT")
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    os.makedirs("logs", exist_ok=True)
    file = logging.FileHandler("logs/run_modegpt.log")
    file.setFormatter(formatter)
    logger.addHandler(file)


# 1. Target the correct function from your stack trace
_orig_load_param = tm._load_parameter_into_model


def _debug_load_param(*args, **kwargs):
    try:
        return _orig_load_param(*args, **kwargs)
    except Exception as e:  # Catch RuntimeError
        print("\n" + "!" * 60)
        print("🚨 CRASH DURING PARAMETER LOADING 🚨")

        # In this transformers function, the parameter name is usually the 2nd argument
        param_name = kwargs.get("param_name", kwargs.get("tensor_name", None))
        if not param_name and len(args) > 1:
            param_name = args[1]

        print(f"Failed on global parameter name: {param_name}")
        print(f"Original Error: {e}")
        print("!" * 60 + "\n")
        raise


# Apply the patch
tm._load_parameter_into_model = _debug_load_param

calibration_datasets = ["GSM8K", "gsm8k_prose", "alpaca", "CodeAlpaca"]




@torch.no_grad()
def main(trial: optuna.Trial = None, config: CompressionConfig | None = None):
    gc.collect()
    torch.cuda.empty_cache()

    adapter = None
    start_memory_usage_worker()

    if not config:
        config = CompressionConfig.from_args()

    print(config.to_dict())

    model, tokenizer = reload_compressed_model(config.model)

    adapter = ModelAdapter.from_model(model=model, tokenizer=tokenizer)

    adapter.config = config
    n_layers = adapter.n_layers


    layers_per_step = 48

    layer_idx_to_prune = 12;




    # Let's prune the last layer:
    # subspace_explainability_dirs = create_experiment_directories(
    # output_root=config.output_dir,
    # dataset=config.dataset,
    # experiment_name="subspace_explainability",
    # )





    # for layer_idx in range(n_layers):
        
    #     moe_block = model.model.layers[layer_idx].mlp

    #     moe_block.__class__ = CustomSparseMoEBlock

    #     adapter.replace_OMoEExperts(layer_idx)

    #     print(
    #         f"Replacing OMoE experts is Done, "
    #         f"layer: {layer_idx}"
    #     )










#     pruning_path = (
#     no_pruning_dirs["pruning_statistics"]
#     / "experts_pruning_sets"
#     / (
#         f"{config.pruning_strategy}_top"
#         f"{adapter.config.router_top_k}_drop"
#         f"{adapter.config.n_prune}.pkl"
#     )
#     )


    pruning_path = Path(f"./src/experts_pruning_sets/{adapter.config.dataset}/most_frequent_top8_drop6.pkl");
    prune_experts = False;


    if pruning_path.exists() and prune_experts:
        with open(pruning_path, "rb") as f:
            frequent_experts_per_calibration = pickle.load(f)['pruning_sets']

        print(f"Frequent experts per calibration: {frequent_experts_per_calibration}")
        experts_to_prune = set(
                    frequent_experts_per_calibration[layer_idx_to_prune]
                )

        adapter.replace_router(
            experts_to_prune,
            layer_idx_to_prune,
        )

        print(
            f"Pruning done for calibration: {adapter.config.dataset}, "
            f"layer: {layer_idx_to_prune}, "
            f"experts: {experts_to_prune}"
        )


    stats_config = {
        "save_activations": False,  # Expert activations & Frobenius distance
        "save_gate_logits": False,  # Gate logits / router probabilities & KL divergence
        "save_correlation": False,  # Correlation matrices & Pearson correlation
        "save_attention": False,  # Attention activations & Frobenius distance
    };



    for start_idx in range(0, n_layers, layers_per_step):
        print(
            f"Processing layers {start_idx} to {min(n_layers, start_idx + layers_per_step)}"
        )

        target_layers = [
            i for i in range(start_idx, min(n_layers, start_idx + layers_per_step))
        ]

        gate_logits_merged = None

        correlation_router_probabilities = None

        experts_activations_merged = None

        attention_activations_merged = None



        args = Namespace(
            model=None,
            batch_size=1,
            tasks=["humaneval"],
            limit=1.0,
        )

        evaluate_model(
            args=args,
            model=model,
            tokenizer=tokenizer,
        )
        
        gate_logits, experts_activations, attention_activations = load_calibs(
            adapter=adapter,
            n_samples=config.calib_size,
            batch_size=config.calibs_batch_size,
            dataset=adapter.config.dataset,
            target_layers=target_layers,
            include_answers=adapter.config.include_answers,
        )





        if stats_config["save_gate_logits"]:
            gate_logits_merged = [torch.cat(layer, dim=0) for layer in gate_logits]

        if stats_config["save_correlation"]:
            correlation_router_probabilities = [
                torch.corrcoef(layer_gate_logit.T)
                for layer_gate_logit in gate_logits_merged
            ]

        if stats_config["save_activations"]:
            experts_activations_merged = [
                torch.cat(layer, dim=0)  # Concatenate along the token dimension
                for layer in experts_activations
            ]

        if stats_config["save_attention"]:
            attention_activations_merged = [
                torch.cat(layer, dim=0)  # Concatenate along the token dimension
                for layer in attention_activations
            ]







if __name__ == "__main__":
    main()
