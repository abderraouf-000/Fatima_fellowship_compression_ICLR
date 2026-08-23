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

import matplotlib.pyplot as plt

from src.model_utils import (
    reload_compressed_model,
)

import os

os.environ["HF_ALLOW_CODE_EVAL"] = "1"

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

    adapter.config = config;

    n_layers = adapter.n_layers


    layers_per_step = 48;
    
    layer_idx_to_prune = config.layer_idx_to_prune if config.layer_idx_to_prune is not None else candidate_layer_idx_to_prune[0];

    # Let's prune the last layer:
    subspace_explainability_dirs = create_experiment_directories(
    output_root=config.output_dir,
    dataset=config.dataset,
    experiment_name=config.experiment_name,
    );






    plot_layers = [0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15]


    eval_args = Namespace(
        model=None,
        batch_size=1,
        pruned_layer=layer_idx_to_prune if config.prune_experts else None,
        tasks=[config.eval_task],
        limit=config.eval_size_limit,
        confirm_run_unsafe_code=True,
        compression_ratio=config.compression_ratio,
        pruning_strategy=config.pruning_strategy,
        calibration_size=config.calib_size,
        save_directory=(
            subspace_explainability_dirs["metrics_pruned"]
            if config.prune_experts
            else subspace_explainability_dirs["metrics_original"]
        ),
    )


    ## In the case of subspace explainability calculation, we evaluate before customizing the model.
    if config.extrinsic_eval and config.subspace_explainability_calculation:

        print(
            f"✅ Starting extrinsic evaluation for calibration: {adapter.config.dataset}, ")
        
        evaluate_model(
            args=eval_args,
            model=model,
            tokenizer=tokenizer,
        )

        ## print GPU current usage
        print(f"Current GPU memory usage after Evaluation: {torch.cuda.memory_allocated() / (1024 **3):.2f} GB")

        print(f" ✅ Extrinsic evaluation done for calibration: {adapter.config.dataset}, ")
    else:
        print(
            f"⚠️ Skipping extrinsic evaluation for calibration: {adapter.config.dataset}, "
            f"layer: {layer_idx_to_prune}"
        )

        




    if config.subspace_explainability_calculation:


        for layer_idx in range(n_layers):
            
            moe_block = model.model.layers[layer_idx].mlp

            moe_block.__class__ = CustomSparseMoEBlock

            adapter.replace_OMoEExperts(layer_idx, saving_path = subspace_explainability_dirs);

            print(
                f"Replacing OMoE experts is Done, "
                f"layer: {layer_idx}"
            )



    if config.prune_experts:

        print(
            "\n"
            + "=" * 70
            + "\n"
            + "Starting expert pruning"
            + "\n"
            + "=" * 70
        )

        for pruned_layer_idx in range(n_layers):

            print(
                f"\n{'-' * 70}\n"
                f"Processing layer {pruned_layer_idx}\n"
                f"{'-' * 70}"
            )





            ### LOAD ACTIVATIONS
            
            

            # ========================================================
            # 1. Load saved gate logits
            # ========================================================

            gate_path = (
                subspace_explainability_dirs["gate_logits"]
                / f"layer_{pruned_layer_idx}_gate_logits.pt"
            )

            if not gate_path.exists():
                print(
                    f"⚠️ Gate logits not found for layer "
                    f"{pruned_layer_idx}:\n"
                    f"   {gate_path}"
                )
                continue

            gate_logits = torch.load(
                gate_path,
                map_location="cpu",
            ).float()

            print(
                f"Gate logits shape: {gate_logits.shape}"
            )

            num_experts = gate_logits.shape[-1]

            assert (
                num_experts == adapter.n_experts
            ), (
                f"Number of experts mismatch at layer "
                f"{pruned_layer_idx}: "
                f"gate logits has {num_experts}, "
                f"adapter has {adapter.n_experts}"
            )

            # ========================================================
            # 2. Routing probabilities
            # ========================================================

            routing_probs = torch.softmax(
                gate_logits,
                dim=-1,
            )

            # [num_tokens, num_experts]


            # ========================================================
            # 3. Average routing score
            #
            # This measures the average router probability assigned
            # to each expert across all calibration tokens.
            # ========================================================

            avg_routing_score = routing_probs.mean(
                dim=0
            )

            # [num_experts]


            # ========================================================
            # 4. Actual expert selection frequency
            #
            # OLMoE uses top-8 routing.
            # ========================================================

            num_experts_per_token = 8

            top_k_indices = torch.topk(
                gate_logits,
                k=num_experts_per_token,
                dim=-1,
            ).indices

            # [num_tokens, 8]


            selection_frequency = torch.bincount(
                top_k_indices.reshape(-1),
                minlength=num_experts,
            ).float()

            # [num_experts]


            # ========================================================
            # 5. Normalized versions
            # ========================================================

            if avg_routing_score.max() > 0:

                normalized_routing_score = (
                    avg_routing_score
                    / avg_routing_score.max()
                )

            else:

                normalized_routing_score = (
                    avg_routing_score.clone()
                )


            if selection_frequency.max() > 0:

                normalized_frequency = (
                    selection_frequency
                    / selection_frequency.max()
                )

            else:

                normalized_frequency = (
                    selection_frequency.clone()
                )


            # ========================================================
            # 6. Load expert explainability scores
            # ========================================================

            contribution_path = (
                subspace_explainability_dirs[
                    "final_subspace_explanation_statistics"
                ]
                / f"expert_contribution_scores_"
                f"{pruned_layer_idx}.pt"
            )

            if not contribution_path.exists():

                print(
                    f"⚠️ Explainability scores not found for "
                    f"layer {pruned_layer_idx}:\n"
                    f"   {contribution_path}"
                )

                continue


            contribution_score = torch.load(
                contribution_path,
                map_location="cpu",
            ).float()

            assert (
                contribution_score.shape
                == avg_routing_score.shape
            ), (
                f"Shape mismatch at layer "
                f"{pruned_layer_idx}: "
                f"routing={avg_routing_score.shape}, "
                f"explainability="
                f"{contribution_score.shape}"
            )


            # ========================================================
            # 7. Print statistics
            # ========================================================

            print(
                f"Average routing score:\n"
                f"{avg_routing_score}"
            )

            print(
                f"Selection frequency:\n"
                f"{selection_frequency}"
            )

            print(
                f"Expert contribution score:\n"
                f"{contribution_score}"
            )


            # ========================================================
            # 8. Determine pruning score
            # ========================================================

            if (
                config.pruning_strategy
                == "explainability_and_routing_score_multiply"
            ):

                experts_scores = (
                    normalized_routing_score
                    * contribution_score
                )

                score_description = (
                    "normalized_routing_score × "
                    "explainability"
                )


            elif (
                config.pruning_strategy
                == "explainability_and_routing_score_add"
            ):

                experts_scores = (
                    normalized_routing_score
                    + contribution_score
                )

                score_description = (
                    "normalized_routing_score + "
                    "explainability"
                )

            elif ( config.pruning_strategy == "routing_and_inverse_explainability" ):

                experts_scores = (
                    normalized_routing_score
                    * (1.0 - contribution_score)
                )

                score_description = (
                    "normalized_routing_score × "
                    "(1 - explainability)"
                )
            

            elif ( config.pruning_strategy == "inverse_explainability_only" ):

                experts_scores = (
                    (1.0 - contribution_score)
                )

                score_description = (
                    "(1 - explainability)"
                )



            elif (
                config.pruning_strategy
                == "explainability_only"
            ):

                experts_scores = (
                    contribution_score
                )

                score_description = (
                    "explainability"
                )


            elif (
                config.pruning_strategy
                == "least_frequent_routing_score"
            ):

                # Lower routing frequency = more likely to prune.
                #
                # We therefore use normalized frequency directly
                # as the pruning score.

                experts_scores = (
                    normalized_frequency
                )

                score_description = (
                    "normalized_selection_frequency"
                )



            elif (
                config.pruning_strategy
                == "routing_score"
            ):

                experts_scores = (
                    normalized_routing_score
                )

                score_description = (
                    "normalized_routing_score"
                )







            elif (
                config.pruning_strategy
                == "frequency"
            ):

                experts_scores = (
                    normalized_frequency
                )

                score_description = (
                    "normalized_selection_frequency"
                )







            else:

                print(
                    f"⚠️ Unknown pruning strategy: "
                    f"{config.pruning_strategy}."
                )

                print(
                    "Defaulting to normalized routing score."
                )

                experts_scores = (
                    normalized_routing_score
                )

                score_description = (
                    "normalized_routing_score"
                )


            # ========================================================
            # 9. Number of experts to prune
            # ========================================================

            n_experts_to_prune = int(
                adapter.n_experts
                * config.compression_ratio
            )

            if (
                n_experts_to_prune <= 0
                or n_experts_to_prune
                >= adapter.n_experts - 8
            ):

                print(
                    f"⚠️ compression_ratio="
                    f"{config.compression_ratio}"
                    f" would prune "
                    f"{n_experts_to_prune} experts."
                )

                print(
                    f"Skipping layer {pruned_layer_idx}."
                )

                continue


            # ========================================================
            # 10. Select lowest-scoring experts
            # ========================================================

            _, expert_indices = torch.topk(
                experts_scores,
                k=n_experts_to_prune,
                largest=False,
            )

            experts_to_prune = set(
                expert_indices.tolist()
            )


            # ========================================================
            # 11. Safety check
            #
            # Never prune all of the top-8 frequently selected
            # experts. This is especially useful for your experiment.
            # ========================================================

            most_frequent_experts = torch.topk(
                selection_frequency,
                k=min(8, num_experts),
                largest=True,
            ).indices

            most_frequent_experts = set(
                most_frequent_experts.tolist()
            )

            protected_experts = (
                experts_to_prune
                & most_frequent_experts
            )

            if protected_experts:

                print(
                    f"⚠️ Pruning selected some of the "
                    f"top-8 frequent experts: "
                    f"{protected_experts}"
                )


            # ========================================================
            # 12. Perform pruning
            # ========================================================

            adapter.replace_router(
                experts_to_prune,
                pruned_layer_idx,
            )


            # ========================================================
            # 13. Report
            # ========================================================

            print(
                f"\n✅ Pruning completed"
            )

            print(
                f"   Dataset: "
                f"{adapter.config.dataset}"
            )

            print(
                f"   Layer: "
                f"{pruned_layer_idx}"
            )

            print(
                f"   Strategy: "
                f"{config.pruning_strategy}"
            )

            print(
                f"   Score: "
                f"{score_description}"
            )

            print(
                f"   Number pruned: "
                f"{len(experts_to_prune)}"
            )

            print(
                f"   Experts pruned: "
                f"{sorted(experts_to_prune)}"
            )

            print(
                f"   Top-8 frequent experts: "
                f"{sorted(most_frequent_experts)}"
            )


    else:

        print(
            f"⚠️ Pruning skipped for calibration: "
            f"{adapter.config.dataset}"
        )


        

    # stats_config = {
    #     "save_activations": False,  # Expert activations & Frobenius distance
    #     "save_gate_logits": False,  # Gate logits / router probabilities & KL divergence
    #     "save_correlation": False,  # Correlation matrices & Pearson correlation
    #     "save_attention": False,  # Attention activations & Frobenius distance
    # };







    for start_idx in range(0, n_layers, layers_per_step):






        target_layers = [
            i for i in range(start_idx, min(n_layers, start_idx + layers_per_step))
        ]

        print(
            f"Processing layers {start_idx} to {min(n_layers, start_idx + layers_per_step)}"
        );


        if config.extrinsic_eval and not config.subspace_explainability_calculation:


            evaluate_model(
                args=eval_args,
                model=model,
                tokenizer=tokenizer,
            )



            print(f" ✅ Extrinsic evaluation done for calibration: {adapter.config.dataset}, ")
        else:
            print(
                f"⚠️ Skipping extrinsic evaluation for calibration: {adapter.config.dataset}, "
            )






        ### DO NOT CALIBRATE IF PRUNING IS ENABLED.

        if not config.prune_experts and config.calibrate and config.subspace_explainability_calculation:


            gate_logits, mlp_activations, _ = load_calibs(
                adapter=adapter,
                n_samples=config.calib_size,
                batch_size=config.calibs_batch_size,
                dataset=adapter.config.dataset,
                target_layers=target_layers,
                include_answers=adapter.config.include_answers,
            )

            # ============================================================
            # Merge calibration data
            # ============================================================

            gate_logits_merged = [
                torch.cat(layer, dim=0)
                for layer in gate_logits
            ]

            mlp_activations_merged = [
                torch.cat(layer, dim=0)
                for layer in mlp_activations
            ]

            # ============================================================
            # Save gate logits
            # ============================================================

            for layer_idx in target_layers:

                gate_path = (
                    subspace_explainability_dirs["gate_logits"]
                    / f"layer_{layer_idx}_gate_logits.pt"
                )

                torch.save(
                    gate_logits_merged[layer_idx],
                    gate_path,
                )

                mlp_activations_path = (
                    subspace_explainability_dirs["activations"]
                    / f"layer_{layer_idx}_mlp_activations.pt"
                )

                torch.save(
                    mlp_activations_merged[layer_idx],
                    mlp_activations_path,
                )








      

            for layer_idx in target_layers:

                experts = (
                    model.model.layers[layer_idx]
                    .mlp
                    .experts
                )

                # --------------------------------------------------------
                # MLP activations collected by your existing hook
                # --------------------------------------------------------

                layer_mlp_activations = (
                    mlp_activations_merged[layer_idx]
                )

                print(
                    f"Computing expert contribution scores: "
                    f"dataset={adapter.config.dataset}, "
                    f"layer={layer_idx}, "
                    f"MLP activations shape="
                    f"{layer_mlp_activations.shape}"
                )

                expert_contribution_scores = (
                    experts.compute_expert_contribution_scores(
                        mlp_activations=layer_mlp_activations,
                        rank=8,
                    )
                )

                print(
                    f"✅ Expert contribution scores computed: "
                    f"dataset={adapter.config.dataset}, "
                    f"layer={layer_idx}, "
                    f"shape={expert_contribution_scores.shape}"
                )

                # --------------------------------------------------------
                # Save [num_experts]
                # --------------------------------------------------------

                statistics_path = (
                    subspace_explainability_dirs[
                        "final_subspace_explanation_statistics"
                    ]
                    / f"expert_contribution_scores_{layer_idx}.pt"
                )

                torch.save(
                    expert_contribution_scores,
                    statistics_path,
                )

                print(
                    f"✅ Expert contribution scores saved to: "
                    f"{statistics_path}"
                )

                






    for layer_idx in plot_layers:

        print(
            f"\n{'=' * 70}\n"
            f"Creating plots for layer {layer_idx}\n"
            f"{'=' * 70}"
        )

        # ========================================================
        # 1. Load gate logits
        # ========================================================

        gate_path = (
            subspace_explainability_dirs["gate_logits"]
            / f"layer_{layer_idx}_gate_logits.pt"
        )

        gate_logits = torch.load(
            gate_path,
            map_location="cpu",
        ).float()

        # Expected:
        # [num_tokens, num_experts]

        print(
            f"Gate logits shape: {gate_logits.shape}"
        )

        num_experts = gate_logits.shape[-1]


        # ========================================================
        # 2. Convert logits -> routing probabilities
        # ========================================================

        routing_probs = torch.softmax(
            gate_logits,
            dim=-1,
        )

        # [num_tokens, num_experts]


        # ========================================================
        # 3. Average routing score for each expert
        # ========================================================

        avg_routing_score = routing_probs.mean(
            dim=0
        )


        normalize_scores_plotting = False;
        # ========================================================
        # 4. Normalize routing score
        #
        # Most highly routed expert -> 1
        # ========================================================
        
        if normalize_scores_plotting:

            if avg_routing_score.max() > 0:

                normalized_routing_score = (
                    avg_routing_score
                    / avg_routing_score.max()
                )

            else:

                normalized_routing_score = (
                    avg_routing_score.clone()
                )

        else:

            normalized_routing_score = (
                avg_routing_score.clone()
            )


        # ========================================================
        # 5. Recover top-k expert selections
        # ========================================================

        num_experts_per_token = 8

        top_k_indices = torch.topk(
            gate_logits,
            k=num_experts_per_token,
            dim=-1,
        ).indices

        # [num_tokens, 8]


        # ========================================================
        # 6. Selection frequency
        # ========================================================

        selection_frequency = torch.bincount(
            top_k_indices.reshape(-1),
            minlength=num_experts,
        ).float()


        if normalize_scores_plotting:

            if selection_frequency.max() > 0:

                normalized_frequency = (
                    selection_frequency
                    / selection_frequency.max()
                )

            else:

                normalized_frequency = (
                    selection_frequency.clone()
                )
        else:
            
            normalized_frequency = (
                selection_frequency.clone()
            )



        contribution_path = (
            subspace_explainability_dirs[
                "final_subspace_explanation_statistics"
            ]
            / f"expert_contribution_scores_{layer_idx}.pt"
        )



        expert_contribution_scores = torch.load(
            contribution_path,
            map_location="cpu",
        ).float()

        print(
            f"Expert explainability shape: "
            f"{expert_contribution_scores.shape}"
        )

        assert (
            expert_contribution_scores.ndim == 1
        ), (
            "expert_contribution_scores must have "
            "shape [num_experts]"
        )

        assert (
            len(expert_contribution_scores)
            == num_experts
        ), (
            f"Expert count mismatch: "
            f"gate_logits={num_experts}, "
            f"contribution_scores="
            f"{len(expert_contribution_scores)}"
        )

        num_top_experts = min(
            8,
            num_experts,
        )

        most_frequent_experts = torch.topk(
            selection_frequency,
            k=num_top_experts,
            largest=True,
        ).indices

        print(
            f"Top-{num_top_experts} frequent experts: "
            f"{most_frequent_experts.tolist()}"
        )


        # Boolean mask
        top_expert_mask = torch.zeros(
            num_experts,
            dtype=torch.bool,
        )

        top_expert_mask[
            most_frequent_experts
        ] = True

        other_expert_mask = ~top_expert_mask

        plt.figure(
            figsize=(9, 7)
        )

        plt.scatter(

            normalized_routing_score[
                other_expert_mask
            ].numpy(),



            expert_contribution_scores[
                other_expert_mask
            ].numpy(),

            s=70,
            alpha=0.7,
            color="blue",
            label="Other experts",
        )

        plt.scatter(
            normalized_routing_score[
                top_expert_mask
            ].numpy(),

            expert_contribution_scores[
                top_expert_mask
            ].numpy(),

            s=100,
            alpha=0.9,
            color="red",
            label="Top-8 most frequent",
        )

        for expert_idx in range(num_experts):

            plt.annotate(
                str(expert_idx),

                (
                    normalized_routing_score[
                        expert_idx
                    ].item(),

                    expert_contribution_scores[
                        expert_idx
                    ].item(),
                ),

                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

        plt.xlabel(
            "Normalized average routing score",
            fontsize=12,
        )

        plt.ylabel(
            "Expert explainability",
            fontsize=12,
        )

        plt.title(
            f"Layer {layer_idx}: "
            "Routing score vs explainability",
            fontsize=13,
        )

        # plt.xlim(
        #     0.0,
        #     1.05,
        # )

        plt.grid(
            True,
            alpha=0.25,
        )

        plt.legend()

        plt.tight_layout()

        routing_plot_path = (
            subspace_explainability_dirs["plots"]
            / (
                f"routing_score_vs_explainability_"
                f"layer_{layer_idx}.png"
            )
        )

        plt.savefig(
            routing_plot_path,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"✅ Routing-score plot saved:\n"
            f"   {routing_plot_path}"
        )


        plt.figure(
            figsize=(9, 7)
        )

        plt.scatter(
            normalized_frequency[
                other_expert_mask
            ].numpy(),

            expert_contribution_scores[
                other_expert_mask
            ].numpy(),

            s=70,
            alpha=0.7,
            color="blue",
            label="Other experts",
        )

        plt.scatter(
            normalized_frequency[
                top_expert_mask
            ].numpy(),

            expert_contribution_scores[
                top_expert_mask
            ].numpy(),

            s=100,
            alpha=0.9,
            color="red",
            label="Top-8 most frequent",
        )

        for expert_idx in range(num_experts):

            plt.annotate(
                str(expert_idx),

                (
                    normalized_frequency[
                        expert_idx
                    ].item(),

                    expert_contribution_scores[
                        expert_idx
                    ].item(),
                ),

                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

        plt.xlabel(
            "Normalized selection frequency",
            fontsize=12,
        )

        plt.ylabel(
            "Expert explainability",
            fontsize=12,
        )

        plt.title(
            f"Layer {layer_idx}: "
            "Selection frequency vs explainability",
            fontsize=13,
        )

        # plt.xlim(
        #     0.0,
        #     1.05,
        # )

        plt.grid(
            True,
            alpha=0.25,
        )

        plt.legend()

        plt.tight_layout()

        frequency_plot_path = (
            subspace_explainability_dirs["plots"]
            / (
                f"selection_frequency_vs_explainability_"
                f"layer_{layer_idx}.png"
            )
        )

        plt.savefig(
            frequency_plot_path,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"✅ Frequency plot saved:\n"
            f"   {frequency_plot_path}"
        )


    print(
        "\n"
        + "=" * 70
        + "\n"
        + "✅ Finished generating all routing/explainability plots."
        + "\n"
        + "=" * 70
    )



if __name__ == "__main__":
    main()
