import logging
import os

import torch

from src.model_utils import start_memory_usage_worker
from src.calibration import load_calibs
import itertools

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

        gate_logits, experts_activations, attention_activations = load_calibs(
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
            torch.cat(layer, dim=0)
            for layer in gate_logits
        ]

        

        correlation_router_probabilities = [
        torch.corrcoef(layer_gate_logit.T)
        for layer_gate_logit in gate_logits_merged
        ]


            
        experts_activations_merged = [
            torch.cat(layer, dim=0)  # Concatenate along the token dimension
            for layer in experts_activations
        ];

        
        attention_activations_merged = [
            torch.cat(layer, dim=0)  # Concatenate along the token dimension
            for layer in attention_activations
        ];



        
        


    # =============================================================================
    # Save activations and gate logits
    # =============================================================================

    save_dir = os.path.join(
        config.output_dir,
        "mlp_logits_activation",
    );



    layers_to_save = list(range(n_layers))
    layers_to_visualize = [0, 7, 15]



    # =============================================================================
    # Configuration
    # =============================================================================

    comparison_datasets = [
        "GSM8K",
        "gsm8k_prose",
        # "alpaca",
        # # "codealpaca_prose",
        # "CodeAlpaca",
        # "another_dataset",
    ]

    os.makedirs(save_dir, exist_ok=True)


    # =============================================================================
    # Save gate logits and expert activations
    # =============================================================================

    for layer in layers_to_save:

        activation_path = os.path.join(
            save_dir,
            f"layer_{layer}_experts_activations_{config.dataset}.pt",
        )

        gate_path = os.path.join(
            save_dir,
            f"layer_{layer}_gate_logits_{config.dataset}.pt",
        )

        correlation_path = os.path.join(
            save_dir,
            f"layer_{layer}_correlation_{config.dataset}.pt",
        )


        attention_path = os.path.join(
            save_dir,
            f"layer_{layer}_attention_activations_{config.dataset}.pt",
        )

        


        torch.save(
            experts_activations_merged[layer],
            activation_path,
        )

        torch.save(
            correlation_router_probabilities[layer],
            correlation_path
        )

        torch.save(
            gate_logits_merged[layer],
            gate_path,
        )

        torch.save(
            attention_activations_merged[layer],
            attention_path,
        )


    print(
        f"Saved gate logits and expert activations for "
        f"{len(layers_to_save)} layers to:\n{save_dir}"
    )


    # =============================================================================
    # Visualization
    # =============================================================================




    
    router_visualizer = RouterStatisticsVisualizer(
        num_experts=adapter.n_experts,
        dataset=adapter.config.dataset,
    )







    router_visualizer.correlation_plot(correlation_router_probabilities[0].cpu().numpy(), 0);
    router_visualizer.correlation_plot(correlation_router_probabilities[15].cpu().numpy(), 15);






    for layer in layers_to_visualize:
        router_visualizer.historgram_visualize(
            gate_logits_merged[layer],
            layer_idx=layer,
        )



    router_visualizer.entropy_plot_per_layer(
        gate_logits_merged
    )

    entropy = router_visualizer.calculate_entropy_distribution(
        gate_logits_merged
    )


    print("Entropy per layer:")
    print(entropy)






    dataset_pairs = list(
        itertools.combinations(comparison_datasets, 2)
    )

    print("\nDataset comparisons:")

    for dataset_a, dataset_b in dataset_pairs:
        print(f"  {dataset_a} vs {dataset_b}")


    # =============================================================================
    # Load all datasets ONCE
    # =============================================================================
    loaded_activations = {}
    loaded_router_probabilities = {}
    loaded_router_correlations = {}
    loaded_attention_activations = {}

    for dataset in comparison_datasets:

        loaded_activations[dataset] = {}
        loaded_router_probabilities[dataset] = {}
        loaded_router_correlations[dataset] = {}
        loaded_attention_activations[dataset] = {}


        for layer in layers_to_save:

            activation_path = os.path.join(
                save_dir,
                f"layer_{layer}_experts_activations_{dataset}.pt",
            )

            correlation_path = os.path.join(
                save_dir,
                f"layer_{layer}_correlation_{dataset}.pt",
            )

            router_path = os.path.join(
                save_dir,
                f"layer_{layer}_gate_logits_{dataset}.pt",
            )

            attention_path = os.path.join(
                save_dir,
                f"layer_{layer}_attention_activations_{dataset}.pt",
            )

            # ---------------------------------------------------------------------
            # Check files
            # ---------------------------------------------------------------------

            if not os.path.exists(activation_path):
                print(f"Missing activation file: {activation_path}")
                continue

            if not os.path.exists(router_path):
                print(f"Missing router file: {router_path}")
                continue

            if not os.path.exists(correlation_path):
                print(f"Missing correlation file: {correlation_path}")
                continue

            if not os.path.exists(attention_path):
                print(f"Missing attention file: {attention_path}")
                continue





            loaded_activations[dataset][layer] = torch.load(
                activation_path,
                map_location="cpu",
            )

            loaded_router_probabilities[dataset][layer] = torch.load(
                router_path,
                map_location="cpu",
            )

            loaded_router_correlations[dataset][layer] = torch.load(
                correlation_path,
                map_location="cpu",
            )
            
            loaded_attention_activations[dataset][layer] = torch.load(
                attention_path,
                map_location="cpu",
            );


    # =============================================================================
    # Pairwise comparison
    # =============================================================================

    all_activation_distances = {}
    all_attention_distances = {}
    all_kl_router_divergences = {}
    all_correlations_pearson = {}


    for dataset_a, dataset_b in dataset_pairs:

        pair_name = f"{dataset_a}_vs_{dataset_b}"

        activation_distances = {};
        attention_activation_distances = {}
        kl_router_divergence = {}
        correlations_pearson = {}

        print("\n" + "=" * 80)
        print(f"Comparing: {dataset_a} vs {dataset_b}")
        print("=" * 80)

        # -------------------------------------------------------------------------
        # Compare every layer
        # -------------------------------------------------------------------------

        for layer in layers_to_save:

            # Check that both datasets contain this layer
            if (
                layer not in loaded_activations[dataset_a]
                or layer not in loaded_activations[dataset_b]
            ):
                print(
                    f"Skipping layer {layer}: "
                    f"missing activation data."
                )
                continue

            if (
                layer not in loaded_router_probabilities[dataset_a]
                or layer not in loaded_router_probabilities[dataset_b]
            ):
                print(
                    f"Skipping layer {layer}: "
                    f"missing router data."
                )
                continue

            if (
                layer not in loaded_router_correlations[dataset_a]
                or layer not in loaded_router_correlations[dataset_b]
            ):
                print(
                    f"Skipping layer {layer}: "
                    f"missing router correlation data."
                )
                continue


            if (
                layer not in loaded_attention_activations[dataset_a]
                or layer not in loaded_attention_activations[dataset_b]
            ):
                print(
                    f"Skipping layer {layer}: "
                    f"missing attention activations data."
                )
                continue

            # ---------------------------------------------------------------------
            # Retrieve tensors
            # ---------------------------------------------------------------------

            activations_a = loaded_activations[dataset_a][layer];


            activations_b = loaded_activations[dataset_b][layer];


            router_probabilities_a = loaded_router_probabilities[
                dataset_a
            ][layer];

            router_probabilities_b = loaded_router_probabilities[
                dataset_b
            ][layer];

            router_correlation_a = loaded_router_correlations[
                dataset_a
            ][layer];

            router_correlation_b = loaded_router_correlations[
                dataset_b
            ][layer]


            attention_activations_a = loaded_attention_activations[
                dataset_a
            ][layer];

            attention_activations_b = loaded_attention_activations[
                dataset_b
            ][layer];

            # ---------------------------------------------------------------------
            # Check activation shapes
            # ---------------------------------------------------------------------

            if activations_a.shape != activations_b.shape:

                print(
                    f"Skipping layer {layer}: activation shape mismatch "
                    f"{activations_a.shape} vs {activations_b.shape}"
                )

                continue

            # ---------------------------------------------------------------------
            # Check router shapes
            # ---------------------------------------------------------------------

            if router_probabilities_a.shape != router_probabilities_b.shape:

                print(
                    f"Skipping layer {layer}: router shape mismatch "
                    f"{router_probabilities_a.shape} vs "
                    f"{router_probabilities_b.shape}"
                )

                continue

            if router_correlation_a.shape != router_correlation_b.shape:

                print(
                    f"Skipping layer {layer}: router correlation shape mismatch "
                    f"{router_correlation_a.shape} vs "
                    f"{router_correlation_b.shape}"
                )

                continue


            if attention_activations_a.shape != attention_activations_b.shape:

                print(
                    f"Skipping layer {layer}: attention activations shape mismatch "
                    f"{attention_activations_a.shape} vs "
                    f"{attention_activations_b.shape}"
                )

                continue

            # ---------------------------------------------------------------------
            # Activation Frobenius distance
            # ---------------------------------------------------------------------

            activation_difference = (
                activations_a - activations_b
            )

            distance = torch.linalg.norm(
                activation_difference,
                ord="fro",
            )

            attention_activation_difference = (
                attention_activations_a - attention_activations_b
            )

            attention_distance = torch.linalg.norm(
                attention_activation_difference,
                ord="fro",
            )

            activation_distances[layer] = distance.item()
            attention_activation_distances[layer] = attention_distance.item()

            # ---------------------------------------------------------------------
            # Router KL divergence
            #
            # KL(P || Q)
            # ---------------------------------------------------------------------

            eps = 1e-8

            p = router_probabilities_a.clamp(min=eps)
            q = router_probabilities_b.clamp(min=eps)

            kl_per_token = (
                p * (p.log() - q.log())
            ).sum(dim=-1)

            kl_divergence = kl_per_token.mean()

            kl_router_divergence[layer] = kl_divergence.item()


            num_experts = router_correlation_a.shape[0]

            upper_triangle_mask = torch.triu(
                torch.ones(
                    num_experts,
                    num_experts,
                    dtype=torch.bool,
                ),
                diagonal=1,
            )

            corr_a_values = router_correlation_a[
                upper_triangle_mask
            ]

            corr_b_values = router_correlation_b[
                upper_triangle_mask
            ]

            pearson = torch.corrcoef(
                torch.stack([
                    corr_a_values,
                    corr_b_values,
                ])
            )[0, 1]

            correlations_pearson[layer] = pearson.item()

            # ---------------------------------------------------------------------
            # Print
            # ---------------------------------------------------------------------

            print(
                f"Layer {layer:2d} | "
                f"Activation Frob = {distance.item():.6f} | "
                f"KL = {kl_divergence.item():.6f} | "
                f"Corr Pearson = {pearson.item():.6f}"
                f"attention Distances = {attention_distance.item():.6f}"
            )

        # -------------------------------------------------------------------------
        # Store results for this pair
        # -------------------------------------------------------------------------

        all_activation_distances[pair_name] = activation_distances
        all_kl_router_divergences[pair_name] = kl_router_divergence
        all_correlations_pearson[pair_name] = correlations_pearson
        all_attention_distances[pair_name] = attention_activation_distances

        # -------------------------------------------------------------------------
        # Plot this pair
        # -------------------------------------------------------------------------

        router_visualizer.plot_per_layer_calibrations_metric(
            activation_distances,
            f"activation_difference_norms_per_layer_{pair_name}.png",
        )

        router_visualizer.plot_per_layer_calibrations_metric(
            kl_router_divergence,
            f"router_kl_divergence_per_layer_{pair_name}.png",
            type="kl_divergence",
        )

        router_visualizer.plot_per_layer_calibrations_metric(
            correlations_pearson,
            f"router_correlation_pearson_per_layer_{pair_name}.png",
            type="pearson",
        )
        
        router_visualizer.plot_per_layer_calibrations_metric(
            attention_activation_distances,
            f"attention_activations_difference_norms_per_layer_{pair_name}.png",
            type = "attention_activation",
        )

    # =============================================================================
    # Plot ALL comparisons together
    # =============================================================================

    router_visualizer.plot_multiple_calibration_metrics(
        all_activation_distances,
        filename="all_activation_difference_norms_per_layer.png",
        ylabel="Activation Frobenius Distance",
        title="Pairwise Activation Difference Across Layers",
    )

    router_visualizer.plot_multiple_calibration_metrics(
        all_kl_router_divergences,
        filename="all_router_kl_divergences_per_layer.png",
        ylabel="KL Divergence",
        title="Pairwise Router KL Divergence Across Layers",
    )

    router_visualizer.plot_multiple_calibration_metrics(
        all_correlations_pearson,
        filename="all_router_correlation_pearson_per_layer.png",
        ylabel="Pearson Correlation",
        title="Similarity of Expert Correlation Structures Across Layers",
    )

    router_visualizer.plot_multiple_calibration_metrics(
        all_attention_distances,
        filename="all_attention_difference_norms_per_layer.png",
        ylabel="Activation Frobenius Distance",
        title="Pairwise Attention Activation Difference Across Layers",
    )
            

    # else:
        

    # for comparison_layer in layers_to_visualize:
    #     if all(os.path.exists(path) for path in gate_paths + activation_paths):
    #         saved_gate_logits = [torch.load(path) for path in gate_paths]
    #         saved_activations = [torch.load(path) for path in activation_paths]

    #         # Compare gate logits
    #         router_visualizer.comparison_histogram(
    #             saved_gate_logits,
    #             labels = comparison_datasets,
    #             layer_idx=comparison_layer,
    #         )

    #     else:
    #         print("Comparison skipped because one or more saved tensors are missing.")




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
