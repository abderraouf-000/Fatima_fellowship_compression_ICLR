import logging
import os

import torch

from src.model_utils import start_memory_usage_worker
from src.calibration import load_calibs

from src.compression.compress_mlp import compress_nystrom

from src.compression.compress_qk import compress_qk
from src.compression.compress_vo import compress_vo

from src.compression_utils import (
    allocate_global_sparsity,
)
# from src.eval import (
#     compute_perplexity,
# )


from src.model_utils import (
    reload_compressed_model,
    save_compressed_model,
)

from src.adapters.model_adapter import ModelAdapter
from src.adapters.CompressionConfig import CompressionConfig

import gc


import optuna

from src.visualizers.PCA_visualizer import PCAVisualizer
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

import transformers.modeling_utils as tm

import torch.nn as nn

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


    adapter = ModelAdapter.from_model(model=model, tokenizer=tokenizer);


    adapter.config = config;

    # adapter.metrics["args"] = vars(config)

    # baseline_ppl = compute_perplexity(
    #     model,
    #     tokenizer,
    #     dataset=adapter.config.dataset,
    #     adapter=adapter,
    # )

    # logger.info(f"Baseline ppl: {baseline_ppl}");

    # adapter.metrics["baseline-ppl"] = baseline_ppl

    # torch.cuda.empty_cache()

    order = config.order;

    n_layers = adapter.n_layers;

    save_dir = os.path.join(config.output_dir, "model")

    layers_per_step = 48

    rotary_masks = [];


    if not os.path.exists(f"{config.output_dir}"):
        os.makedirs(f"{config.output_dir}", exist_ok=True);
    
    for start_idx in range(0, n_layers, layers_per_step):


        print(f"Processing layers {start_idx} to {min(n_layers, start_idx + layers_per_step)}")

        
        target_layers = [i for i in range(start_idx, min(n_layers, start_idx + layers_per_step))]


        gate_logits, experts_activations = load_calibs(
            adapter=adapter,
            n_samples=config.calib_size,
            batch_size=config.calibs_batch_size,
            dataset=adapter.config.dataset,
            target_layers=target_layers,
            include_answers=adapter.config.include_answers,
        );

        ## save gate_logits
        ## check if directory

            
        gate_logits_merged = [
    torch.cat(layer, dim=0)      # Concatenate along the token dimension
    for layer in gate_logits
            ]


    # Merge expert activations
        experts_activations_merged = [
            torch.cat(layer, dim=0)  # Concatenate along the token dimension
            for layer in experts_activations
        ]


    # =============================================================================
    # Save activations and gate logits
    # =============================================================================

    save_dir = os.path.join(config.output_dir, "mlp_logits_activation");

    layers_to_save = [0, 15]

    os.makedirs(save_dir, exist_ok=True)

    for layer in layers_to_save:
        torch.save(
            experts_activations_merged[layer],
            os.path.join(
                save_dir,
                f"layer_{layer}_experts_activations_{config.dataset}.pt",
            ),
        )

        torch.save(
            gate_logits_merged[layer],
            os.path.join(
                save_dir,
                f"layer_{layer}_gate_logits_{config.dataset}.pt",
            ),
        )

    print(
        f"Saved gate logits and expert activations for layers {layers_to_save} "
        f"to {save_dir}"
    )


    # =============================================================================
    # Dataset statistics
    # =============================================================================

    print(f"Number of layers: {len(gate_logits_merged)}")

    print(
        "Gate logits shapes:",
        [x.shape for x in gate_logits_merged],
    )

    print(
        "Expert activation shapes:",
        [x.shape for x in experts_activations_merged],
    )


    # =============================================================================
    # Visualization
    # =============================================================================

    router_visualizer = RouterStatisticsVisualizer(
        num_experts=adapter.n_experts,
        dataset=adapter.config.dataset,
    )

    for layer in layers_to_save:
        router_visualizer.historgram_visualize(
            gate_logits_merged[layer],
            layer_idx=layer,
        )

    router_visualizer.entropy_plot_per_layer(gate_logits_merged)

    entropy = router_visualizer.calculate_entropy_distribution(
        gate_logits_merged
    )

    print("Entropy per layer:", entropy)

    comparison_datasets = ["gsm8k_prose", "GSM8K"]
    comparison_layer = 15


    # =============================================================================
    # Comparative visualization between datasets
    # =============================================================================
    gate_paths = [
        os.path.join(
            save_dir,
            f"layer_{comparison_layer}_gate_logits_{dataset}.pt",
        )
        for dataset in comparison_datasets
    ]

    activation_paths = [
        os.path.join(
            save_dir,
            f"layer_{comparison_layer}_experts_activations_{dataset}.pt",
        )
        for dataset in comparison_datasets
    ]

# -------------------------------------------------------------------------
# Load and compare
# -------------------------------------------------------------------------

    if all(os.path.exists(path) for path in gate_paths + activation_paths):

        saved_gate_logits = [torch.load(path) for path in gate_paths]
        saved_activations = [torch.load(path) for path in activation_paths]

        # Compare gate logits
        router_visualizer.comparison_histogram(
            saved_gate_logits,
            labels=["Original GSM8K", "Modified GSM8K"],
            layer_idx=comparison_layer,
        )

        # Compare activations
        activation_distance = torch.linalg.norm(
            saved_activations[0] - saved_activations[1],
            ord="fro",
        )

        print(
            f"Layer {comparison_layer} activation Frobenius distance: "
            f"{activation_distance:.4f}"
        )

    else:
        print("Comparison skipped because one or more saved tensors are missing.")

# =============================================================================
# Activation distance
# =============================================================================

# Replace `reference_activations` with the activation tensor you want to compare.
# Example:

# reference_activations = torch.load(...)

# distance = torch.linalg.norm(
#     experts_activations_merged[comparison_layer] - reference_activations,
#     ord="fro",
# )

# print(f"Layer {comparison_layer} Frobenius distance: {distance:.4f}")


    # Load saved calibration router statistics and compare with current statistics
    # layer0_path = (
    #     f"{config.output_dir}/gate_logits/layer_0_gate_logits_gsm8k_prose.pt"
    # )
    # layer15_path = (
    #     f"{config.output_dir}/gate_logits/layer_15_gate_logits_gsm8k_prose.pt"
    # )


    # if os.path.exists(layer0_path) and os.path.exists(layer15_path):

    #     previous_saved_gate_probs_layer0 = torch.load(layer0_path);

    #     previous_saved_gate_probs_layer15 = torch.load(layer15_path)

    #     print([previous_saved_gate_probs_layer0, gate_logits_merged[0]])
        
    #     router_visualizer.comparison_histogram(
    #         [previous_saved_gate_probs_layer0, gate_logits_merged[0]],
    #         labels=["original GSM8K", "Modified GSM8K"], layer_idx = 0
    #     );

    #     router_visualizer.comparison_histogram(
    #         [previous_saved_gate_probs_layer15, gate_logits_merged[15]],
    #         labels=["original GSM8K", "Modified GSM8K"], layer_idx = 15
    #     )

    #     torch.norm(experts_activations_merged[15] - experts_activations_, p='fro')

        ## Calculate frobenius norm of Activation matrices difference
        ## e.g: For layer15

        
        # print(f"MLP covariance len: {len(cov_mlp)}, Queries Covariance {len(cov_q)}, Keys Covariacne {len(cov_k)}, Input Covariance {len(cov_x)}")
        # ## Inspect element shape
        # print(f"MLP covariance shape: {cov_mlp[0].shape}, Queries Covariance {cov_q[0].shape}, Keys Covariacne {cov_k[0].shape}, Input Covariance {cov_x[0].shape}")
        # print(f"MLP covariance Matrix: {cov_mlp[0].mean()}, Queries Covariance {cov_q[0].mean()}, Keys Covariacne {cov_k[0].mean()}, Input Covariance {cov_x[0].mean()}")
        # print(f"MLP Activations shape: {mlp_activations[0].shape}, MLP Activations mean: {mlp_activations[0].mean()}");

        # #### Visulalization of the activations using PCA for the first layer and the last layer:
        # ## float type
        # print(f"MLP Activations dtype: {mlp_activations[0].dtype}, MLP Activations device: {mlp_activations[0].device}");
        # print("Layer 0 tensor norm:", torch.norm(mlp_activations[0]))
        # print("Layer 0 tensor shape:", mlp_activations[0].shape)
        # pca_visualizer = PCAVisualizer(mlp_activations, adapter.config.dataset);
        # pca_visualizer.matplotlib_visualize(0)
        # pca_visualizer.matplotlib_visualize(11)
        # pca_visualizer.matplotlib_visualize(6)

        
    #     layer_keep_ratios = allocate_global_sparsity(
    #         bi_scores,
    #         compression_ratio=config.compression_ratio,
    #         smoothing=adapter.config.sparsity_smoothing,
    #         f_sparsity=adapter.config.max_sparsity,
    #         adapter=adapter,
    #     )

    #     if "mlp" in order:


    #         compress_nystrom(
    #             adapter=adapter,
    #             cov=cov_mlp,
    #             keep_ratios=layer_keep_ratios,
    #             target_layers=target_layers,
    #         )





    #     if "qk" in order:
    #         rms = compress_qk(
    #             adapter=adapter,
    #             cov=(cov_q, cov_k),
    #             keep_ratios=layer_keep_ratios,
    #             target_layers=target_layers,
    #         )
    #         rotary_masks.extend(rms)

    #     if "vo" in order:
    #         compress_vo(
    #             adapter=adapter,
    #             cov=cov_x,
    #             keep_ratios=layer_keep_ratios,
    #             target_layers=target_layers,
    #         )

    #     del cov_mlp, cov_q, cov_k, cov_x
    #     cov_mlp, cov_q, cov_k, cov_x = None, None, None, None
    #     gc.collect()
    #     torch.cuda.empty_cache()

    # adapter.convert_model(saved_layers_dir=adapter.config.temp_storage_dir)
    # adapter.patch_config()

    # save_compressed_model(
    #     adapter,
    #     rotary_masks=rotary_masks,
    #     save_dir=save_dir,
    #     source_model_name=adapter.config.model,
    # )

    # del model
    # del tokenizer
    # del cov_k
    # del cov_q
    # del cov_x
    # del cov_mlp

    # torch.cuda.empty_cache()

    # gc.collect()

    # model, tokenizer = reload_compressed_model(save_dir)

    # adapter.model = model
    # adapter.tokenizer = tokenizer

    # compressed_ppl = compute_perplexity(
    #     model,
    #     tokenizer,
    #     dataset=adapter.config.dataset,
    #     adapter=adapter,
    # )

    # adapter.metrics[f"ppl-{adapter.config.dataset}"] = compressed_ppl
    # adapter.save_metrics()

    # logger.info(f"Compressed (PPL): {compressed_ppl}")

    # return compressed_ppl




if __name__ == "__main__":
    main()
