import logging
import os

from main_utilities import compute_expert_pruning_sets, create_experiment_directories
import torch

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


from src.model_utils import (
    reload_compressed_model,
)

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

    save_dir = os.path.join(config.output_dir, "model")

    layers_per_step = 48

    dataset_experiments_directories = create_experiment_directories(
        output_root=config.output_dir,
        dataset=config.dataset,
        experiment_name=config.experiment_name,
    )

    ## Pruning Testing (Just replacing with another custom router)

    ## Load Frequent Experts per Calibration Dataset

    if config.prune_experts:
        Frequent_experts_per_calibration = pickle.load(
            open(config.experts_pruning_set_path, "rb")
        )
        if (
            Frequent_experts_per_calibration.get(adapter.config.dataset)
            and config.prune_experts
        ):
            for layer_idx in range(0, n_layers):
                adapter.replace_router(
                    set(
                        Frequent_experts_per_calibration[adapter.config.dataset][
                            layer_idx
                        ]
                    ),
                    layer_idx,
                )
                print(
                    f"+  + + ++ + + Pruning Done For :  Calibration : {adapter.config.dataset}, experts: {set(Frequent_experts_per_calibration[adapter.config.dataset][layer_idx])} +++++++++++++++++"
                )
        else:
            print(f"No frequent experts found for {adapter.config.dataset}, skipping.")
    else:
        print(
            f"Experts pruning set file not found at "
            f"{config.experts_pruning_set_path}, skipping."
        )

    stats_config = {
        "save_activations": True,  # Expert activations & Frobenius distance
        "save_gate_logits": True,  # Gate logits / router probabilities & KL divergence
        "save_correlation": False,  # Correlation matrices & Pearson correlation
        "save_attention": False,  # Attention activations & Frobenius distance
    }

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

    # =============================================================================
    # Save activations and gate logits
    # =============================================================================

    layers_to_save = list(range(n_layers))
    layers_to_visualize = [0, 7, 15]

    os.makedirs(save_dir, exist_ok=True)

    # =============================================================================
    # Save gate logits, expert activations, and other enabled stats
    # =============================================================================
    router_visualizer = RouterStatisticsVisualizer(
        num_experts=adapter.n_experts,
        dataset=adapter.config.dataset,
    )

    if gate_logits_merged:
        for layer in layers_to_save:
            if stats_config["save_activations"]:
                activation_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['activations']}/layer_{layer}_experts_activations.pt",
                )
                torch.save(
                    experts_activations_merged[layer],
                    activation_path,
                )

            if stats_config["save_correlation"]:
                correlation_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['correlations']}/layer_{layer}_correlation.pt",
                )
                torch.save(correlation_router_probabilities[layer], correlation_path)

            if stats_config["save_gate_logits"]:
                gate_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['gate_logits']}/layer_{layer}_gate_logits.pt",
                )
                torch.save(
                    gate_logits_merged[layer],
                    gate_path,
                )

            if stats_config["save_attention"]:
                attention_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['attention']}/layer_{layer}_attention_activations.pt",
                )
                torch.save(
                    attention_activations_merged[layer],
                    attention_path,
                )

        print(f"Saved enabled metrics for {len(layers_to_save)} layers to:\n{save_dir}")

        # =============================================================================
        # Visualization
        # =============================================================================

        if stats_config["save_correlation"]:
            router_visualizer.correlation_plot(
                correlation_router_probabilities[0].cpu().numpy(),
                0,
                filename=f"{dataset_experiments_directories['plots']}/layer_0_correlation_plot.png",
            )

            router_visualizer.correlation_plot(
                correlation_router_probabilities[15].cpu().numpy(),
                15,
                filename=f"{dataset_experiments_directories['plots']}/layer_15_correlation_plot.png",
            )

        if stats_config["save_gate_logits"]:
            for layer in layers_to_visualize:
                router_visualizer.historgram_visualize(
                    gate_logits_merged[layer],
                    layer_idx=layer,
                    filename=f"{dataset_experiments_directories['plots']}/layer_{layer}_gate_logits_histogram.png",
                )

            router_visualizer.entropy_plot_per_layer(
                gate_logits_merged,
                filename=f"{dataset_experiments_directories['plots']}/gate_entropy_plot.png",
            )

    dataset_pairs = list(itertools.combinations(config.calibration_datasets, 2))

    print("\nDataset comparisons:")

    for dataset_a, dataset_b in dataset_pairs:
        print(f"  {dataset_a} vs {dataset_b}")

    # =============================================================================
    # Load enabled datasets ONCE
    # =============================================================================

    loaded_activations = {}
    loaded_router_probabilities = {}
    loaded_router_correlations = {}
    loaded_attention_activations = {}

    for dataset in config.calibration_datasets:
        loaded_activations[dataset] = {}
        loaded_router_probabilities[dataset] = {}
        loaded_router_correlations[dataset] = {}
        loaded_attention_activations[dataset] = {}

        for layer in layers_to_save:
            # 1. Load Expert Activations
            if stats_config["save_activations"]:
                activation_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['activations']}/layer_{layer}_experts_activations.pt",
                )
                if os.path.exists(activation_path):
                    loaded_activations[dataset][layer] = torch.load(
                        activation_path, map_location="cpu"
                    )
                else:
                    print(f"Missing activation file: {activation_path}")

            # 2. Load Gate Logits
            if stats_config["save_gate_logits"]:
                router_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['gate_logits']}/layer_{layer}_gate_logits.pt",
                )
                if os.path.exists(router_path):
                    loaded_router_probabilities[dataset][layer] = torch.load(
                        router_path, map_location="cpu"
                    )
                else:
                    print(f"Missing router file: {router_path}")

            # 3. Load Correlation
            if stats_config["save_correlation"]:
                correlation_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['correlations']}/layer_{layer}_correlation.pt",
                )
                if os.path.exists(correlation_path):
                    loaded_router_correlations[dataset][layer] = torch.load(
                        correlation_path, map_location="cpu"
                    )
                else:
                    print(f"Missing correlation file: {correlation_path}")

            # 4. Load Attention Activations
            if stats_config["save_attention"]:
                attention_path = os.path.join(
                    save_dir,
                    f"{dataset_experiments_directories['attention_activations']}/layer_{layer}_attention_activations.pt",
                )
                if os.path.exists(attention_path):
                    loaded_attention_activations[dataset][layer] = torch.load(
                        attention_path, map_location="cpu"
                    )
                else:
                    print(f"Missing attention file: {attention_path}")

    # =============================================================================
    # Pairwise comparison
    # =============================================================================

    all_activation_distances = {}
    all_attention_distances = {}
    all_kl_router_divergences = {}
    all_correlations_pearson = {}

    for dataset_a, dataset_b in dataset_pairs:
        pair_name = f"{dataset_a}_vs_{dataset_b}"

        activation_distances = {}
        attention_activation_distances = {}
        kl_router_divergence = {}
        correlations_pearson = {}

        print("\n" + "=" * 80)
        print(f"Comparing: {dataset_a} vs {dataset_b}")
        print("=" * 80)

        for layer in layers_to_save:
            log_str = f"Layer {layer:2d} | "

            # ---------------------------------------------------------------------
            # 1. Activation Frobenius Distance
            # ---------------------------------------------------------------------
            if stats_config["save_activations"]:
                if (
                    layer in loaded_activations[dataset_a]
                    and layer in loaded_activations[dataset_b]
                ):
                    act_a = loaded_activations[dataset_a][layer]
                    act_b = loaded_activations[dataset_b][layer]

                    if act_a.shape == act_b.shape:
                        distance = torch.linalg.norm(act_a - act_b, ord="fro").item()
                        activation_distances[layer] = distance
                        log_str += f"Activation Frob = {distance:.6f} | "
                    else:
                        print(
                            f"Skipping layer {layer}: activation shape mismatch {act_a.shape} vs {act_b.shape}"
                        )

            # ---------------------------------------------------------------------
            # 2. Router KL Divergence
            # ---------------------------------------------------------------------
            if stats_config["save_gate_logits"]:
                if (
                    layer in loaded_router_probabilities[dataset_a]
                    and layer in loaded_router_probabilities[dataset_b]
                ):
                    prob_a = loaded_router_probabilities[dataset_a][layer]
                    prob_b = loaded_router_probabilities[dataset_b][layer]

                    if prob_a.shape == prob_b.shape:
                        eps = 1e-8
                        p = prob_a.clamp(min=eps)
                        q = prob_b.clamp(min=eps)
                        kl_val = (p * (p.log() - q.log())).sum(dim=-1).mean().item()
                        kl_router_divergence[layer] = kl_val
                        log_str += f"KL = {kl_val:.6f} | "
                    else:
                        print(
                            f"Skipping layer {layer}: router shape mismatch {prob_a.shape} vs {prob_b.shape}"
                        )

            # ---------------------------------------------------------------------
            # 3. Correlation Pearson Metric
            # ---------------------------------------------------------------------

            if stats_config["save_correlation"]:
                if (
                    layer in loaded_router_correlations[dataset_a]
                    and layer in loaded_router_correlations[dataset_b]
                ):
                    corr_a = loaded_router_correlations[dataset_a][layer]
                    corr_b = loaded_router_correlations[dataset_b][layer]

                    if corr_a.shape == corr_b.shape:
                        num_experts = corr_a.shape[0]
                        upper_mask = torch.triu(
                            torch.ones(num_experts, num_experts, dtype=torch.bool),
                            diagonal=1,
                        )
                        corr_a_vals = corr_a[upper_mask]
                        corr_b_vals = corr_b[upper_mask]

                        pearson = torch.corrcoef(
                            torch.stack([corr_a_vals, corr_b_vals])
                        )[0, 1].item()
                        correlations_pearson[layer] = pearson
                        log_str += f"Corr Pearson = {pearson:.6f} | "
                    else:
                        print(
                            f"Skipping layer {layer}: router correlation shape mismatch {corr_a.shape} vs {corr_b.shape}"
                        )

            # ---------------------------------------------------------------------
            # 4. Attention Activations Distance
            # ---------------------------------------------------------------------
            if stats_config["save_attention"]:
                if (
                    layer in loaded_attention_activations[dataset_a]
                    and layer in loaded_attention_activations[dataset_b]
                ):
                    att_a = loaded_attention_activations[dataset_a][layer]
                    att_b = loaded_attention_activations[dataset_b][layer]

                    if att_a.shape == att_b.shape:
                        att_distance = torch.linalg.norm(
                            att_a - att_b, ord="fro"
                        ).item()
                        attention_activation_distances[layer] = att_distance
                        log_str += f"Attention Distance = {att_distance:.6f} | "
                    else:
                        print(
                            f"Skipping layer {layer}: attention shape mismatch {att_a.shape} vs {att_b.shape}"
                        )

                    del att_a, att_b, att_distance
            print(log_str.strip(" | "))

        # Store results for this pair
        if stats_config["save_activations"]:
            all_activation_distances[pair_name] = activation_distances
        if stats_config["save_gate_logits"]:
            all_kl_router_divergences[pair_name] = kl_router_divergence
        if stats_config["save_correlation"]:
            all_correlations_pearson[pair_name] = correlations_pearson
        if stats_config["save_attention"]:
            all_attention_distances[pair_name] = attention_activation_distances

    compute_expert_pruning_sets(
        save_dir=f"{save_dir}/{dataset_experiments_directories['pruning_statistics']}/experts_pruning_sets",
        n_layers=n_layers,
        config=config,
        strategy="least_frequent",
        gate_logits_path=f"{save_dir}/{dataset_experiments_directories['gate_logits']}",
    )

    compute_expert_pruning_sets(
        save_dir=f"{save_dir}/{dataset_experiments_directories['pruning_statistics']}/experts_pruning_sets",
        n_layers=n_layers,
        config=config,
        strategy="most_frequent",
        gate_logits_path=f"{save_dir}/{dataset_experiments_directories['gate_logits']}",
    )

    #### Visualization of all metrics across dataset pairs

    if stats_config["save_activations"]:
        router_visualizer.plot_multiple_calibration_metrics(
            all_activation_distances,
            filename=f"{dataset_experiments_directories['plots']}/all_activation_difference_norms_per_layer.png",
            ylabel="Activation Frobenius Distance",
            title="Pairwise Activation Difference Across Layers",
        )

    if stats_config["save_gate_logits"]:
        router_visualizer.plot_multiple_calibration_metrics(
            all_kl_router_divergences,
            filename=f"{dataset_experiments_directories['plots']}/all_router_kl_divergences_per_layer.png",
            ylabel="KL Divergence",
            title="Pairwise Router KL Divergence Across Layers",
        )

    if stats_config["save_correlation"]:
        router_visualizer.plot_multiple_calibration_metrics(
            all_correlations_pearson,
            filename=f"{dataset_experiments_directories['plots']}/all_router_correlation_pearson_per_layer.png",
            ylabel="Pearson Correlation",
            title="Similarity of Expert Correlation Structures Across Layers",
        )

    if stats_config["save_attention"]:
        print("all_attention_distances", all_attention_distances)

        router_visualizer.plot_multiple_calibration_metrics(
            all_attention_distances,
            filename=f"{dataset_experiments_directories['plots']}/all_attention_difference_norms_per_layer.png",
            ylabel="Activation Frobenius Distance",
            title="Pairwise Attention Activation Difference Across Layers",
        )


if __name__ == "__main__":
    main()
