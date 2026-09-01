import logging
import os
from sklearn.decomposition import PCA

from src.adapters.OLMoEAdapter import CustomSparseMoEBlock
from src.main_utilities import (
    create_experiment_directories, pearson_correlation
)

import torch

from src.mc_eval import evaluate_model
from src.model_utils import start_memory_usage_worker
from src.calibration import load_calibs
import transformers.modeling_utils as tm
from argparse import Namespace
import numpy as np
import matplotlib.pyplot as plt

from src.model_utils import (
    reload_compressed_model,
)


os.environ["HF_ALLOW_CODE_EVAL"] = "1"

from src.adapters.model_adapter import ModelAdapter
from src.adapters.CompressionConfig import CompressionConfig

import gc


import optuna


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

# OLMoE routes each token to the top-K experts out of the full expert pool.
NUM_EXPERTS_PER_TOKEN = 8

# Number of decoder layers processed per calibration/statistics batch.
LAYERS_PER_STEP = 48

# Ranks used when computing subspace-explainability scores for each expert.
EXPLAINABILITY_RANKS = [16]

# Layers to generate routing/explainability scatter plots for.
PLOT_LAYERS = list(range(16))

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

    layers_per_step = LAYERS_PER_STEP

    # `candidate_layer_idx_to_prune` was previously undefined here, which
    # raised a NameError whenever config.layer_idx_to_prune was not set.
    # Default to the last layer, matching the original intent below.
    layer_idx_to_prune = (
        config.layer_idx_to_prune
        if config.layer_idx_to_prune is not None
        else n_layers - 1
    )

    # Let's prune the last layer by default:
    subspace_explainability_dirs = create_experiment_directories(
        output_root=config.output_dir,
        dataset=config.dataset,
        experiment_name=config.experiment_name,
    )




    plot_layers = PLOT_LAYERS

    eval_args = Namespace(
        model=None,
        batch_size=1,
        pruned_layer=layer_idx_to_prune if config.prune_experts else None,
        tasks=[config.eval_task],
        limit=config.eval_size_limit,
        exclude_hitters=config.exclude_hitters,
        confirm_run_unsafe_code=True,
        compression_ratio=config.compression_ratio,
        pruning_strategy=config.pruning_strategy,
        calibration_size=config.calib_size,
        normalize_explainability_scores=config.normalize_explainability_scores,
        explainability_type=config.explainability_type,
        save_directory=(
            subspace_explainability_dirs["metrics_pruned"]
            if config.prune_experts
            else subspace_explainability_dirs["metrics_original"]
        ),
    )



    ## In the case of subspace explainability calculation, we evaluate before customizing the model.
    if config.extrinsic_eval and config.subspace_explainability_calculation:

        print(
            f"✅ Starting extrinsic evaluation for calibration: {adapter.config.dataset}, "
        )

        evaluate_model(
            args=eval_args,
            model=model,
            tokenizer=tokenizer,
        )

        ## print GPU current usage
        print(
            f"Current GPU memory usage after Evaluation: {torch.cuda.memory_allocated() / (1024**3):.2f} GB"
        )

        print(
            f" ✅ Extrinsic evaluation done for calibration: {adapter.config.dataset}, "
        )
    else:
        print(
            f"⚠️ Skipping extrinsic evaluation for calibration: {adapter.config.dataset}, "
            f"layer: {layer_idx_to_prune}"
        )

    if config.subspace_explainability_calculation:
        for layer_idx in range(n_layers):
            moe_block = model.model.layers[layer_idx].mlp

            moe_block.__class__ = CustomSparseMoEBlock

            adapter.replace_OMoEExperts(
                layer_idx, saving_path=subspace_explainability_dirs
            )

            print(f"Replacing OMoE experts is Done, layer: {layer_idx}")








    if config.prune_experts:
        print("\n" + "=" * 70 + "\n" + "Starting expert pruning" + "\n" + "=" * 70)

        for pruned_layer_idx in range(n_layers):
            print(f"\n{'-' * 70}\nProcessing layer {pruned_layer_idx}\n{'-' * 70}")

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

            print(f"Gate logits shape: {gate_logits.shape}")

            num_experts = gate_logits.shape[-1]

            assert num_experts == adapter.n_experts, (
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

            avg_routing_score = routing_probs.mean(dim=0)

            # [num_experts]

            # ========================================================
            # 4. Actual expert selection frequency
            #
            # OLMoE uses top-8 routing.
            # ========================================================

            top_k_indices = torch.topk(
                gate_logits,
                k=NUM_EXPERTS_PER_TOKEN,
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
                normalized_routing_score = avg_routing_score / avg_routing_score.max()

            else:
                normalized_routing_score = avg_routing_score.clone()

            if selection_frequency.max() > 0:
                normalized_frequency = selection_frequency / selection_frequency.max()

            else:
                normalized_frequency = selection_frequency.clone()



            ## Loading REAP scores
            reap_statistics_path = (
                subspace_explainability_dirs["reap_statistics"]
                / f"expert_reap_statistics_{pruned_layer_idx}.pt"
            )

            if not reap_statistics_path.exists():
                print(
                    f"⚠️ REAP statistics not found for layer "
                    f"{pruned_layer_idx}:\n"
                    f"   {reap_statistics_path}"
                )

                continue

            reap_scores = torch.load(
                reap_statistics_path,
                map_location="cpu",
            )["scores"].float()



            assert reap_scores.shape == avg_routing_score.shape, (
                f"Shape mismatch at layer "
                f"{pruned_layer_idx}: "
                f"routing={avg_routing_score.shape}, "
                f"REAP={reap_scores.shape}"
            )





            # ========================================================
            # 6. Load expert explainability scores
            # ========================================================

            unselected_contribution_path = (
                subspace_explainability_dirs["final_subspace_explanation_statistics"]
                / f"expert_explainability_unselected_"
                f"{pruned_layer_idx}_rank16.pt"
            )

            if not unselected_contribution_path.exists():



                print(
                    f"⚠️ Explainability scores not found for "
                    f"layer {pruned_layer_idx}:\n"
                    f"   {unselected_contribution_path}"
                )

                continue

            all_contribution_path = (
                subspace_explainability_dirs["final_subspace_explanation_statistics"]
                / f"expert_explainability_all_"
                f"{pruned_layer_idx}_rank16.pt"
            )


            if not all_contribution_path.exists():


                print(
                    f"⚠️ Explainability scores not found for "
                    f"layer {pruned_layer_idx}:\n"
                    f"   {all_contribution_path}"
                )

                continue



            selected_contribution_path = (
                subspace_explainability_dirs["final_subspace_explanation_statistics"]
                / f"expert_explainability_selected_"
                f"{pruned_layer_idx}_rank16.pt"
            )

            if not selected_contribution_path.exists():



                print(
                    f"⚠️ Explainability scores not found for "
                    f"layer {pruned_layer_idx}:\n"
                    f"   {selected_contribution_path}"
                )

                continue
                

            weighted_selected_contribution_path = (
                subspace_explainability_dirs["final_subspace_explanation_statistics"]
                / f"expert_explainability_weighted_selected_"
                f"{pruned_layer_idx}_rank16.pt"
            )

            if not weighted_selected_contribution_path.exists():

                print(
                    f"⚠️ Explainability scores not found for "
                    f"layer {pruned_layer_idx}:\n"
                    f"   {weighted_selected_contribution_path}"
                )

                continue
        




            selected_contribution_score = torch.load(
                selected_contribution_path,
                map_location="cpu",
            ).float()

            weighted_selected_explainability = torch.load(
                weighted_selected_contribution_path,
                map_location="cpu",
            ).float()

            
            unselected_contribution_score = torch.load(
                unselected_contribution_path,
                map_location="cpu",
            ).float()


            all_contribution_score = torch.load(
                all_contribution_path,
                map_location="cpu",
            ).float()


            if config.explainability_type == "selected":
                contribution_score = selected_contribution_score.clone()

            
            elif config.explainability_type == "weighted_selected":
                contribution_score = weighted_selected_explainability.clone()


            elif config.explainability_type == "selected_and_unselected":
                contribution_score = (
                    selected_contribution_score + (1 - unselected_contribution_score)
                ).clone()


            elif config.explainability_type == "unselected":
                contribution_score = unselected_contribution_score.clone()


            elif config.explainability_type == "all":
                contribution_score = all_contribution_score.clone()


            else:
                raise ValueError(
                    f"Unknown explainability_type: {config.explainability_type!r}. "
                    "Expected one of 'selected', 'unselected', 'all'."
                )


            assert contribution_score.shape == avg_routing_score.shape, (
                f"Shape mismatch at layer "
                f"{pruned_layer_idx}: "
                f"routing={avg_routing_score.shape}, "
                f"explainability="
                f"{contribution_score.shape}"
            )

            config.normalize_explainability_scores = True

            if config.normalize_explainability_scores:
                if contribution_score.max() > 0:
                    contribution_score_normalized = contribution_score / contribution_score.max()


            # ========================================================
            # 7. Print statistics
            # ========================================================

            print(f"Average routing score:\n{avg_routing_score}")

            print(f"Selection frequency:\n{selection_frequency}")

            print(f"Expert contribution score:\n{contribution_score}")

            # ========================================================
            # 8. Determine pruning score
            # ========================================================

            if config.pruning_strategy == "explainability_and_routing_score_multiply":
                experts_scores = normalized_routing_score * contribution_score

                score_description = "normalized_routing_score × explainability"

            elif config.pruning_strategy == "weighted_selected":
                experts_scores = contribution_score;
                score_description = "Weighted_explainability"


            
            elif config.pruning_strategy == "explainability_and_routing_score_add":
                experts_scores = normalized_routing_score + contribution_score

                score_description = "normalized_routing_score + explainability"

            elif config.pruning_strategy == "routing_and_inverse_explainability":
                experts_scores = normalized_routing_score * (1.0 - contribution_score)

                score_description = "normalized_routing_score × (1 - explainability)"

            elif config.pruning_strategy == "inverse_explainability_only":
                experts_scores = 1.0 - contribution_score
                score_description = "(1 - explainability)"


            elif config.pruning_strategy == "explainability_only":
                experts_scores = contribution_score
                score_description = "explainability"


            elif config.pruning_strategy == "least_frequency":
                experts_scores = normalized_frequency
                score_description = "normalized_selection_frequency"

            elif config.pruning_strategy == "most_frequency":
                experts_scores = -normalized_frequency
                score_description = "negative_normalized_selection_frequency"

            elif config.pruning_strategy == "reap_score":
                experts_scores = reap_scores
                score_description = "reap_score"

            elif config.pruning_strategy == "most_frequent_routing_score":
                experts_scores = -normalized_routing_score
                score_description = "normalized_selection_frequency"

            elif config.pruning_strategy == "least_routing_score":
                experts_scores = normalized_routing_score
                score_description = "normalized_routing_score"

            else:
                print(f"⚠️ Unknown pruning strategy: {config.pruning_strategy}.")

                print("Defaulting to normalized routing score.")

                experts_scores = normalized_routing_score

                score_description = "normalized_routing_score"

            # ========================================================
            # 9. Number of experts to prune
            # ========================================================

            n_experts_to_prune = int(adapter.n_experts * config.compression_ratio);



            if n_experts_to_prune <= 0 or n_experts_to_prune >= adapter.n_experts - 8:
                print(
                    f"⚠️ compression_ratio="
                    f"{config.compression_ratio}"
                    f" would prune "
                    f"{n_experts_to_prune} experts."
                )

                print(f"Skipping layer {pruned_layer_idx}.")

                continue


            # ========================================================
            # 10. Select lowest-scoring experts
            # ========================================================

            _, sorted_expert_indices = torch.sort(experts_scores, descending=False)

            # ========================================================
            # 11. Safety check: protect top-8 frequent experts
            # ========================================================

            most_frequent_experts = torch.topk(
                selection_frequency,
                k=min(8, num_experts),
                largest=True,
            ).indices

            most_frequent_experts = set(most_frequent_experts.tolist())

            if config.exclude_hitters:
                protected_experts = most_frequent_experts
            else:
                protected_experts = set()

            # ========================================================
            # 12. Prune lowest-scoring non-protected experts
            # ========================================================

            experts_to_prune = set()

            for expert_idx in sorted_expert_indices.tolist():

                if expert_idx in protected_experts:
                    continue

                experts_to_prune.add(expert_idx)

                if len(experts_to_prune) == n_experts_to_prune:
                    break

            print(f"Experts to prune: {sorted(experts_to_prune)}")
            print(f"Protected experts: {sorted(protected_experts)}")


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

    else:
        print(f"⚠️ Pruning skipped for calibration: {adapter.config.dataset}")




    for start_idx in range(0, n_layers, layers_per_step):

        target_layers = [
            i for i in range(start_idx, min(n_layers, start_idx + layers_per_step))
        ]

        if config.extrinsic_eval and not config.subspace_explainability_calculation:
            
            evaluate_model(
                args=eval_args,
                model=model,
                tokenizer=tokenizer,
            )


            print(
                f" ✅ Extrinsic evaluation done for calibration: {adapter.config.dataset}, "
            )
        else:
            print(
                f"⚠️ Skipping extrinsic evaluation for calibration: {adapter.config.dataset}, "
            )

        ### DO NOT CALIBRATE IF PRUNING IS ENABLED.









        if config.calibrate and not config.subspace_explainability_calculation and config.prune_experts:

            print(
                f"✅ Starting calibration for: {adapter.config.dataset}, "
                f"layers {start_idx} to {min(n_layers, start_idx + layers_per_step)}"
            );

            _, mlp_activations, _ = load_calibs(
                adapter=adapter,
                n_samples=config.calib_size,
                batch_size=config.calibs_batch_size,
                dataset=adapter.config.dataset,
                target_layers=target_layers,
                include_answers=adapter.config.include_answers,
            )

            print(
                f" ✅ Calibration done for: {adapter.config.dataset}, "
                f"layers {start_idx} to {min(n_layers, start_idx + layers_per_step)}"
            )
            # ============================================================
            # Merge calibration data
            # ============================================================


            mlp_activations_merged = [
                torch.cat(layer, dim=0) for layer in mlp_activations
            ]

            # ============================================================
            # Save gate logits
            # ============================================================

            for layer_idx in target_layers:

                mlp_activations_path = (
                    subspace_explainability_dirs["activations"]
                    / f"layer_{layer_idx}_mlp_activations_{config.pruning_strategy + str(config.compression_ratio) + str(config.explainability_type) if config.prune_experts else ''}.pt"
                )

                torch.save(
                    mlp_activations_merged[layer_idx],
                    mlp_activations_path,
                )








        elif (
            not config.prune_experts
            and config.calibrate
            and config.subspace_explainability_calculation
        ):


            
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

            gate_logits_merged = [torch.cat(layer, dim=0) for layer in gate_logits]

            mlp_activations_merged = [
                torch.cat(layer, dim=0) for layer in mlp_activations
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

                experts = model.model.layers[layer_idx].mlp.experts

                # ========================================================
                # Compute subspace explainability
                # ========================================================
                layer_mlp_activations = mlp_activations_merged[layer_idx]

                print(
                    f"Computing expert contribution scores: "
                    f"dataset={adapter.config.dataset}, "
                    f"layer={layer_idx}, "
                    f"MLP activations shape="
                    f"{layer_mlp_activations.shape}"
                )


                statistics_dir = subspace_explainability_dirs[
                    "final_subspace_explanation_statistics"
                ];

                experts_activations_dir = subspace_explainability_dirs["experts_activations"]

                # Track the last rank's paths for the summary log below.
                selected_statistics_path = unselected_statistics_path = all_statistics_path = None

                for rank in EXPLAINABILITY_RANKS:

                    (
                        selected_explainability,
                        weighted_selected_explainability,
                        unselected_explainability,
                        all_explainability,
                    ) = experts.compute_expert_contribution_scores(
                        mlp_activations=layer_mlp_activations,
                        rank=rank,
                    )

                    selected_statistics_path = (
                        statistics_dir
                        / f"expert_explainability_selected_{layer_idx}_rank{rank}.pt"
                    )

                    unselected_statistics_path = (
                        statistics_dir
                        / f"expert_explainability_unselected_{layer_idx}_rank{rank}.pt"
                    )

                    all_statistics_path = (
                        statistics_dir
                        / f"expert_explainability_all_{layer_idx}_rank{rank}.pt"
                    )

                    weighted_selected_statistics_path = (
                        statistics_dir
                        / f"expert_explainability_weighted_selected_{layer_idx}_rank{rank}.pt"
                    )



                    torch.save(
                        selected_explainability,
                        selected_statistics_path,
                    )

                    torch.save(
                        unselected_explainability,
                        unselected_statistics_path,
                    )
                    torch.save(
                        weighted_selected_explainability,
                        weighted_selected_statistics_path,
                    )

                    torch.save(
                        all_explainability,
                        all_statistics_path,
                    )


                # ========================================================
                # Compute and save REAP statistics
                # ========================================================

                reap_statistics_dir = subspace_explainability_dirs["reap_statistics"]

                reap_statistics = experts.get_reap_statistics()

                print(f"reap_statistics['norms'].shape: {reap_statistics['norms'][0].shape}")
                print(f"reap_statistics['norms'] length: {len(reap_statistics['norms'])}")

                reap_statistics_path = (
                    reap_statistics_dir
                    / f"expert_reap_statistics_{layer_idx}.pt"
                )

                torch.save(
                    reap_statistics,
                    reap_statistics_path,
                )

                # ========================================================
                # Logging
                # ========================================================

                reap_scores = reap_statistics["scores"]
                reap_token_count = reap_statistics["token_count"]

                active_experts = (
                    reap_token_count > 0
                ).sum().item()

                print(
                    f"✅ Expert statistics saved:\n"
                    f"   Selected explainability:   {selected_statistics_path}\n"
                    f"   Unselected explainability: {unselected_statistics_path}\n"
                    f"   All explainability:        {all_statistics_path}\n"
                    f"   REAP statistics:           {reap_statistics_path}\n"
                    f"\n"
                    f"   REAP active experts: {active_experts}/{experts.num_experts}\n"
                    f"   REAP min: {reap_scores.min().item():.6e}\n"
                    f"   REAP max: {reap_scores.max().item():.6e}\n"
                    f"   REAP mean: {reap_scores.mean().item():.6e}"
                )
                # Optional sanity check
                print(
                    f"   REAP range: "
                    f"[{reap_scores.min().item():.6e}, "
                    f"{reap_scores.max().item():.6e}]"
                    
                )






    visualize_plots = False;

    if visualize_plots == True:
        # ================================================================
        # Store Pearson correlations across layers
        # ================================================================

        layer_correlation_results = {
            "frequency": {
                "reap": [],
                "selected": [],
                "unselected": [],
                "weighted_selected": [],
                "all": [],
            },
            "routing": {
                "reap": [],
                "selected": [],
                "unselected": [],
                "weighted_selected": [],
                "all": [],
            },
        }

        for layer_idx in plot_layers:

            # ============================================================
            # 1. Load REAP statistics
            # ============================================================

            reap_path = (
                subspace_explainability_dirs["reap_statistics"]
                / f"expert_reap_statistics_{layer_idx}.pt"
            )

            reap_statistics = torch.load(
                reap_path,
                map_location="cpu",
            )

            reap_scores = reap_statistics["scores"].float()

            # ============================================================
            # 2. Mean output norm for each expert
            # ============================================================

            # norms = list of tensors, one tensor per expert
            reap_norms = reap_statistics["norms"]

            expert_norms = torch.tensor([
                norms.float().mean().item()
                if norms.numel() > 0
                else 0.0
                for norms in reap_norms
            ])

            # Normalize norm for visualization
            if expert_norms.max() > 0:
                normalized_norm = (
                    expert_norms / expert_norms.max()
                )
            else:
                normalized_norm = expert_norms.clone()

            # ============================================================
            # 3. Load gate logits
            # ============================================================

            gate_path = (
                subspace_explainability_dirs["gate_logits"]
                / f"layer_{layer_idx}_gate_logits.pt"
            )

            gate_logits = torch.load(
                gate_path,
                map_location="cpu",
            ).float()

            print(
                f"Layer {layer_idx}: "
                f"Gate logits shape = {gate_logits.shape}"
            )

            num_experts = gate_logits.shape[-1]

            # ============================================================
            # 4. Average routing score
            # ============================================================

            routing_probs = torch.softmax(
                gate_logits,
                dim=-1,
            )

            # Average probability assigned to each expert
            avg_routing_score = routing_probs.mean(dim=0)

            # Normalize for visualization
            if avg_routing_score.max() > 0:
                normalized_routing_score = (
                    avg_routing_score / avg_routing_score.max()
                )
            else:
                normalized_routing_score = avg_routing_score.clone()

            # ============================================================
            # 5. Recover expert selection frequency
            # ============================================================

            top_k_indices = torch.topk(
                gate_logits,
                k=NUM_EXPERTS_PER_TOKEN,
                dim=-1,
            ).indices

            # Number of times each expert was actually selected
            selection_frequency = torch.bincount(
                top_k_indices.reshape(-1),
                minlength=num_experts,
            ).float()

            # Normalize:
            # most frequently selected expert -> 1
            if selection_frequency.max() > 0:
                normalized_frequency = (
                    selection_frequency / selection_frequency.max()
                )
            else:
                normalized_frequency = selection_frequency.clone()

            # ============================================================
            # 6. Identify Top-8 most frequently selected experts
            # ============================================================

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
                f"Layer {layer_idx} | "
                f"Top-{num_top_experts} frequent experts: "
                f"{most_frequent_experts.tolist()}"
            )

            top_expert_mask = torch.zeros(
                num_experts,
                dtype=torch.bool,
            )

            top_expert_mask[most_frequent_experts] = True

            other_expert_mask = ~top_expert_mask

            # ============================================================
            # 7. Three plots
            # ============================================================

            plots = [
                {
                    "x": normalized_frequency,
                    "xlabel": "Normalized Selection Frequency",
                    "filename": (
                        f"reap_vs_normalized_frequency_layer_{layer_idx}.png"
                    ),
                    "title": (
                        f"Layer {layer_idx}: "
                        f"Selection Frequency vs REAP Saliency"
                    ),
                },
                {
                    "x": normalized_routing_score,
                    "xlabel": "Normalized Average Routing Score",
                    "filename": (
                        f"reap_vs_routing_score_layer_{layer_idx}.png"
                    ),
                    "title": (
                        f"Layer {layer_idx}: "
                        f"Routing Score vs REAP Saliency"
                    ),
                },
                {
                    "x": normalized_norm,
                    "xlabel": "Normalized Mean Expert Output Norm",
                    "filename": (
                        f"reap_vs_normalized_norm_layer_{layer_idx}.png"
                    ),
                    "title": (
                        f"Layer {layer_idx}: "
                        f"Expert Norm vs REAP Saliency"
                    ),
                },
            ]

            for plot_config in plots:

                x = plot_config["x"]

                plt.figure(figsize=(9, 7))

                # ========================================================
                # Other experts
                # ========================================================

                plt.scatter(
                    x[other_expert_mask].numpy(),
                    reap_scores[other_expert_mask].numpy(),
                    s=70,
                    alpha=0.7,
                    color="blue",
                    label="Other experts",
                )

                # ========================================================
                # Top-8 most frequently selected experts
                # ========================================================

                plt.scatter(
                    x[top_expert_mask].numpy(),
                    reap_scores[top_expert_mask].numpy(),
                    s=110,
                    alpha=0.9,
                    color="red",
                    label=f"Top-{num_top_experts} most frequent",
                )

                # ========================================================
                # Expert labels
                # ========================================================

                for expert_idx in range(num_experts):

                    plt.annotate(
                        str(expert_idx),
                        (
                            x[expert_idx].item(),
                            reap_scores[expert_idx].item(),
                        ),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=8,
                    )

                # ========================================================
                # Formatting
                # ========================================================

                plt.xlabel(
                    plot_config["xlabel"],
                    fontsize=12,
                )

                plt.ylabel(
                    "REAP Saliency",
                    fontsize=12,
                )

                plt.title(
                    plot_config["title"],
                    fontsize=13,
                )

                plt.grid(
                    True,
                    alpha=0.25,
                )

                plt.legend()

                plt.tight_layout()

                # ========================================================
                # Save
                # ========================================================

                plot_path = (
                    subspace_explainability_dirs["plots"]
                    / plot_config["filename"]
                )

                plt.savefig(
                    plot_path,
                    dpi=300,
                    bbox_inches="tight",
                )

                plt.close()

                print(
                    f"Saved: {plot_path}"
                )



                # ============================================================
                # 8. Fourth plot:
                #    Combined conventional importance vs REAP
                # ============================================================

                # Average the three normalized conventional signals
                conventional_importance = (
                    normalized_frequency
                    + normalized_routing_score
                    + normalized_norm
                ) / 3.0

                plt.figure(figsize=(9, 7))

                # ========================================================
                # Other experts
                # ========================================================

                plt.scatter(
                    conventional_importance[other_expert_mask].numpy(),
                    reap_scores[other_expert_mask].numpy(),
                    s=70,
                    alpha=0.7,
                    color="blue",
                    label="Other experts",
                )

                # ========================================================
                # Top-8 most frequently selected experts
                # ========================================================

                plt.scatter(
                    conventional_importance[top_expert_mask].numpy(),
                    reap_scores[top_expert_mask].numpy(),
                    s=110,
                    alpha=0.9,
                    color="red",
                    label=f"Top-{num_top_experts} most frequent",
                )

                # ========================================================
                # Expert labels
                # ========================================================

                for expert_idx in range(num_experts):

                    plt.annotate(
                        str(expert_idx),
                        (
                            conventional_importance[expert_idx].item(),
                            reap_scores[expert_idx].item(),
                        ),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=8,
                    )

                # ========================================================
                # Formatting
                # ========================================================

                plt.xlabel(
                    "Combined Conventional Importance\n"
                    "(Frequency + Routing + Norm)",
                    fontsize=12,
                )

                plt.ylabel(
                    "REAP Saliency",
                    fontsize=12,
                )

                plt.title(
                    f"Layer {layer_idx}: "
                    f"Conventional Importance vs REAP Saliency",
                    fontsize=13,
                )

                plt.grid(
                    True,
                    alpha=0.25,
                )

                plt.legend()

                plt.tight_layout()

                # ========================================================
                # Save
                # ========================================================

                plot_path = (
                    subspace_explainability_dirs["plots"]
                    / f"reap_vs_combined_conventional_importance_layer_{layer_idx}.png"
                )

                plt.savefig(
                    plot_path,
                    dpi=300,
                    bbox_inches="tight",
                )

                plt.close()

                print(
                    f"Saved: {plot_path}"
                )

























                statistics_dir = subspace_explainability_dirs[
                    "final_subspace_explanation_statistics"
                ]





                for rank in EXPLAINABILITY_RANKS:
                    print(
                        f"Loading explainability scores for layer {layer_idx}, "
                        f"rank {rank}"
                    )

                    selected_path = (
                        statistics_dir
                        / f"expert_explainability_selected_{layer_idx}_rank{rank}.pt"
                    )

                    weighted_selected_path = (
                        statistics_dir
                        / f"expert_explainability_weighted_selected_{layer_idx}_rank{rank}.pt"
                    )

                    unselected_path = (
                        statistics_dir
                        / f"expert_explainability_unselected_{layer_idx}_rank{rank}.pt"
                    )

                    all_path = (
                        statistics_dir
                        / f"expert_explainability_all_{layer_idx}_rank{rank}.pt"
                    )

                    missing = [
                        p for p in (selected_path, weighted_selected_path, unselected_path, all_path) if not p.exists()
                    ]

                    if missing:
                        print(
                            f"⚠️ Explainability scores not found for layer "
                            f"{layer_idx}, rank {rank}:\n"
                            + "\n".join(f"   {p}" for p in missing)
                        )
                        continue

                    selected_explainability = torch.load(
                        selected_path,
                        map_location="cpu",
                    ).float()

                    weighted_selected_explainability = torch.load(
                        weighted_selected_path,
                        map_location="cpu",
                    ).float()

                    unselected_explainability = torch.load(
                        unselected_path,
                        map_location="cpu",
                    ).float()

                    all_explainability = torch.load(
                        all_path,
                        map_location="cpu",
                    ).float()

                    print(f"Weighted selected explainability shape: {weighted_selected_explainability.shape}")
                    print(f"Unselected explainability shape: {unselected_explainability.shape}")
                    print(f"All-token explainability shape: {all_explainability.shape}")

                    # ========================================================
                    # 8. Validate shapes
                    # ========================================================
                    for name, scores in [
                        ("selected", selected_explainability),
                        ("weighted_selected", weighted_selected_explainability),
                        ("unselected", unselected_explainability),
                        ("all", all_explainability),
                    ]:
                        assert scores.ndim == 1, (
                            f"{name}_explainability must have shape "
                            f"[num_experts], got {scores.shape}"
                        )

                        assert len(scores) == num_experts, (
                            f"Expert count mismatch for {name}: "
                            f"gate_logits={num_experts}, "
                            f"{name}_explainability={len(scores)}"
                        )

                    print(f"Selected explainability shape: {selected_explainability.shape}")
                    print(f"Weighted selected explainability shape: {weighted_selected_explainability.shape}")
                    print(f"Unselected explainability shape: {unselected_explainability.shape}")
                    print(f"All-token explainability shape: {all_explainability.shape}")

                    # ========================================================
                    # 8. Validate shapes
                    # ========================================================
                    for name, scores in [
                        ("selected", selected_explainability),
                        ("weighted_selected", weighted_selected_explainability),
                        ("unselected", unselected_explainability),
                        ("all", all_explainability),
                    ]:
                        assert scores.ndim == 1, (
                            f"{name}_explainability must have shape "
                            f"[num_experts], got {scores.shape}"
                        )

                        assert len(scores) == num_experts, (
                            f"Expert count mismatch for {name}: "
                            f"gate_logits={num_experts}, "
                            f"{name}_explainability={len(scores)}"
                        )


















                    # ========================================================
                    # 9. Plot routing score vs each explainability type
                    # ========================================================
                    explainability_plots = {
                        "selected": (
                            selected_explainability,
                            "Selected-token explainability",
                            "routing_score_vs_selected_explainability",
                        ),
                        "unselected": (
                            unselected_explainability,
                            "Unselected-token explainability",
                            "routing_score_vs_unselected_explainability",
                        ),
                        "all": (
                            all_explainability,
                            "All-token explainability",
                            "routing_score_vs_all_explainability",
                        ),
                        "weighted_selected": (
                            weighted_selected_explainability,
                            "Weighted selected-token explainability",
                            "routing_score_vs_weighted_selected_explainability",
                        ),
                    }

                    for explainability_type, (
                        explainability_scores,
                        y_label,
                        filename_prefix,
                    ) in explainability_plots.items():

                        plt.figure(figsize=(9, 7))

                        # ----------------------------------------------------
                        # Other experts
                        # ----------------------------------------------------
                        plt.scatter(
                            normalized_routing_score[other_expert_mask].numpy(),
                            explainability_scores[other_expert_mask].numpy(),
                            s=70,
                            alpha=0.7,
                            color="blue",
                            label="Other experts",
                        )

                        # ----------------------------------------------------
                        # Top-8 most frequent experts
                        # ----------------------------------------------------
                        plt.scatter(
                            normalized_routing_score[top_expert_mask].numpy(),
                            explainability_scores[top_expert_mask].numpy(),
                            s=100,
                            alpha=0.9,
                            color="red",
                            label="Top-8 most frequent",
                        )

                        # ----------------------------------------------------
                        # Expert labels
                        # ----------------------------------------------------
                        for expert_idx in range(num_experts):

                            x = normalized_routing_score[expert_idx].item()
                            y = explainability_scores[expert_idx].item()

                            # Skip annotation if score is NaN
                            if not torch.isfinite(explainability_scores[expert_idx]):
                                continue

                            plt.annotate(
                                str(expert_idx),
                                (x, y),
                                xytext=(5, 5),
                                textcoords="offset points",
                                fontsize=8,
                            );

                        # ----------------------------------------------------
                        # Labels / title
                        # ----------------------------------------------------
                        plt.xlabel("Average routing score", fontsize=12)
                        plt.ylabel(y_label, fontsize=12)
                        plt.title(
                            f"Layer {layer_idx} (rank {rank}): "
                            f"Routing score vs {explainability_type} explainability",
                            fontsize=13,
                        )
                        plt.grid(True, alpha=0.25)
                        plt.legend()
                        plt.tight_layout()

                        # ----------------------------------------------------
                        # Save
                        # ----------------------------------------------------
                        plot_path = (
                            subspace_explainability_dirs["plots"]
                            / f"{filename_prefix}_layer_{layer_idx}_rank{rank}.png"
                        )

                        plt.savefig(
                            plot_path,
                            dpi=200,
                            bbox_inches="tight",
                        )

                        plt.close()

                        print(
                            f"✅ {explainability_type.capitalize()} "
                            f"explainability plot saved:\n"
                            f"   {plot_path}"
                        )


















                print(f"✅ Finished layer {layer_idx}")


                layers = list(range(len(layer_correlation_results["frequency"]["reap"])))

                # ================================================================
                # 1. Frequency correlation comparison
                # ================================================================

                plt.figure(figsize=(12, 7))

                plt.plot(
                    layers,
                    layer_correlation_results["frequency"]["reap"],
                    marker="o",
                    linewidth=2.5,
                    markersize=7,
                    label="REAP",
                )

                plt.plot(
                    layers,
                    layer_correlation_results["frequency"]["selected"],
                    marker="s",
                    linewidth=2,
                    markersize=6,
                    label="Selected explainability (rank 16)",
                )

                plt.plot(
                    layers,
                    layer_correlation_results["frequency"]["unselected"],
                    marker="^",
                    linewidth=2,
                    markersize=6,
                    label="Unselected explainability (rank 16)",
                )

                plt.plot(
                    layers,
                    layer_correlation_results["frequency"]["all"],
                    marker="D",
                    linewidth=2,
                    markersize=6,
                    label="All-token explainability (rank 16)",
                )

                plt.axhline(
                    0,
                    linestyle="--",
                    linewidth=1,
                    alpha=0.6,
                )

                plt.xlabel(
                    "Layer",
                    fontsize=13,
                )

                plt.ylabel(
                    "Pearson correlation",
                    fontsize=13,
                )

                plt.title(
                    "Frequency Correlation Across Layers: REAP vs Explainability",
                    fontsize=15,
                    fontweight="bold",
                )

                plt.xticks(layers)

                plt.grid(
                    True,
                    alpha=0.25,
                )

                plt.legend(
                    fontsize=10,
                )

                plt.tight_layout()

                plot_path = (
                    subspace_explainability_dirs["plots"]
                    / "frequency_correlation_REAP_vs_explainability_across_layers_rank16.png"
                )

                plt.savefig(
                    plot_path,
                    dpi=250,
                    bbox_inches="tight",
                )

                plt.close()

                print(
                    f"✅ Saved frequency correlation comparison:\n"
                    f"   {plot_path}"
                )


                # ================================================================
                # 2. Routing correlation comparison
                # ================================================================

                plt.figure(figsize=(12, 7))

                plt.plot(
                    layers,
                    layer_correlation_results["routing"]["reap"],
                    marker="o",
                    linewidth=2.5,
                    markersize=7,
                    label="REAP",
                )

                plt.plot(
                    layers,
                    layer_correlation_results["routing"]["selected"],
                    marker="s",
                    linewidth=2,
                    markersize=6,
                    label="Selected explainability (rank 16)",
                )

                plt.plot(
                    layers,
                    layer_correlation_results["routing"]["unselected"],
                    marker="^",
                    linewidth=2,
                    markersize=6,
                    label="Unselected explainability (rank 16)",
                )

                plt.plot(
                    layers,
                    layer_correlation_results["routing"]["all"],
                    marker="D",
                    linewidth=2,
                    markersize=6,
                    label="All-token explainability (rank 16)",
                )

                plt.axhline(
                    0,
                    linestyle="--",
                    linewidth=1,
                    alpha=0.6,
                )

                plt.xlabel(
                    "Layer",
                    fontsize=13,
                )

                plt.ylabel(
                    "Pearson correlation",
                    fontsize=13,
                )

                plt.title(
                    "Routing Correlation Across Layers: REAP vs Explainability",
                    fontsize=15,
                    fontweight="bold",
                )

                plt.xticks(layers)

                plt.grid(
                    True,
                    alpha=0.25,
                )

                plt.legend(
                    fontsize=10,
                )

                plt.tight_layout()

                plot_path = (
                    subspace_explainability_dirs["plots"]
                    / "routing_correlation_REAP_vs_explainability_across_layers_rank16.png"
                )

                plt.savefig(
                    plot_path,
                    dpi=250,
                    bbox_inches="tight",
                )

                plt.close()

                print(
                    f"✅ Saved routing correlation comparison:\n"
                    f"   {plot_path}"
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