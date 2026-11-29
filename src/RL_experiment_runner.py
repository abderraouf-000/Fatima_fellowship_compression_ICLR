import json
import logging
import os
import random
from pathlib import Path

import numpy as np

from src.adapters.OLMoEAdapter import CustomSparseMoEBlock, drop_experts_in_layer
from src.adapters.QwenMoEAdapter import Qwen3MoeCustomSparseMoeBlock
from src.main_utilities import create_experiment_directories, get_verification_batch

import torch

from src.mc_eval import evaluate_model
from src.model_utils import start_memory_usage_worker
from src.calibration import load_calibs
from src.eval import calibration_mixture_name
from src.visualizers.visualize_utils import run_visualizations
import transformers.modeling_utils as tm
from argparse import Namespace

from src.model_utils import (
    reload_compressed_model,
)


def _get_replaceability_score(statistics):
    """Get the persisted replaceability-only score."""
    
    if "replaceablity_only_score" in statistics:
        return statistics["replaceablity_only_score"];
    
    elif "hope_score_add" in statistics:
        return statistics["hope_score_add"];
    
    raise KeyError(
        "REAP statistics do not contain a replaceability-only score; "
        "expected: replaceablity_only_score"
    )


def _print_previous_evaluation_results(metrics_directory: Path) -> None:
    """Print result files already present before starting an evaluation."""
    for file in sorted(metrics_directory.iterdir()):
        if file.suffix != ".json":
            continue
        with file.open(encoding="utf-8") as results_file:
            results = json.load(results_file)
        print(f"Previous evaluation results for {file.name}:")
        if "mmlu" in results.get("results", {}):
            print(f"✅ MMLU results: {results['results']['mmlu']}")
        else:
            print(json.dumps(results.get("results", {}), indent=4))



def _get_pruning_scores(
    strategy,
    statistics,
    routing_probs,
    selection_frequency,
):
    """Return one score per expert; lower scores are pruned first."""
    score_by_strategy = {
        "reap_score": statistics["scores"],
        "replaceablity_only_score": _get_replaceability_score(statistics),
        "least_frequency": selection_frequency,
        "most_frequency": -selection_frequency,
        "least_routing_score": routing_probs.mean(dim=0),
        "most_routing_score": -routing_probs.mean(dim=0),
        "least_routing_probability": routing_probs.mean(dim=0),
        "most_frequent_routing_score": -routing_probs.mean(dim=0),
    }
    if strategy == "reap_squared":
        try:
            return statistics["scores_squared"]
        except KeyError as error:
            raise KeyError(
                "REAP statistics do not contain 'scores_squared'; "
                "recalibrate the model before using reap_squared."
            ) from error
    if strategy in {
        "replaceablity_amplified_score",
        "replaceablity_amplified_score_unnormalized",
    }:
        key = strategy
        try:
            return statistics[key]
        except KeyError as error:
            raise KeyError(
                f"REAP statistics do not contain {key!r}; "
                "recalibrate the model before using this strategy."
            ) from error
    if strategy in {
        "replaceability_score_norm_unsquared",
        "replaceability_score_norm_unsquared_unnormalized",
    }:
        try:
            return statistics[strategy]
        except KeyError as error:
            raise KeyError(
                f"REAP statistics do not contain {strategy!r}; "
                "recalibrate the model before using this strategy."
            ) from error
    if strategy == "random":
        return torch.rand(selection_frequency.shape)
    try:
        return score_by_strategy[strategy]
    except KeyError as error:
        supported = ", ".join(sorted((*score_by_strategy, "random")))
        raise ValueError(
            f"Unknown pruning strategy {strategy!r}. Supported strategies: {supported}"
        ) from error


def _analyze_pruned_expert_sets(
    subspace_explainability_dirs,
    layer_indices,
    compression_ratio,
    exclude_hitters,
    num_experts_per_token,
):
    """Compare expert sets selected by every persisted pruning score."""
    analysis = {
        "compression_ratio": compression_ratio,
        "exclude_hitters": exclude_hitters,
        "layers": {},
    }

    for layer_idx in layer_indices:

        statistics_path = (
            Path(subspace_explainability_dirs["reap_statistics"])
            / f"expert_reap_statistics_{layer_idx}.pt"
        );

        gate_logits_path = (
            Path(subspace_explainability_dirs["gate_logits"])
            / f"layer_{layer_idx}_gate_logits.pt"
        );

        if not statistics_path.exists() or not gate_logits_path.exists():
            print(
                f"Skipping score-set analysis for layer {layer_idx}: "
                f"missing {statistics_path if not statistics_path.exists() else gate_logits_path}"
            )
            continue

        statistics = torch.load(statistics_path, map_location="cpu");
        gate_logits = torch.load(gate_logits_path, map_location="cpu").float()
        num_experts = gate_logits.shape[-1]
        n_experts_to_prune = int(num_experts * compression_ratio);


        if n_experts_to_prune <= 0 or n_experts_to_prune >= (
            num_experts - num_experts_per_token
        ):
            print(
                f"Skipping score-set analysis for layer {layer_idx}: "
                f"invalid prune count {n_experts_to_prune}"
            )
            continue

        routing_scores = torch.softmax(gate_logits, dim=-1).mean(dim=0)
        selection_frequency = torch.bincount(
            torch.topk(
                gate_logits,
                k=min(num_experts_per_token, num_experts),
                dim=-1,
            ).indices.reshape(-1),
            minlength=num_experts,
        ).float()
        expert_norms = torch.tensor(
            [
                values.float().mean().item() if values.numel() else 0.0
                for values in statistics["norms"]
            ]
        )
        token_count = statistics["token_count"].float()

        protected_experts = set()
        if exclude_hitters:
            protected_experts = set(
                torch.topk(
                    selection_frequency,
                    k=min(num_experts_per_token, num_experts),
                ).indices.tolist()
            )

        score_tensors = {
            "reap_score": statistics["scores"],
            "reap_squared": statistics.get("scores_squared"),
            "replaceablity_only_score": statistics.get(
                "replaceablity_only_score"
            ) if "replaceablity_only_score" in statistics else statistics.get("hope_score_add"),
            "replaceability_score_norm_unsquared": statistics.get(
                "replaceability_score_norm_unsquared"
            ),
            "replaceablity_amplified_score": statistics.get(
                "replaceablity_amplified_score"
            ),
        }
        score_tensors = {
            name: values.float()
            for name, values in score_tensors.items()
            if values is not None
        }

        pruned_sets = {}
        score_statistics = {}
        for score_name, scores in score_tensors.items():
            sorted_indices = torch.argsort(scores).tolist()
            pruned = [
                expert_idx
                for expert_idx in sorted_indices
                if expert_idx not in protected_experts
            ][:n_experts_to_prune]
            pruned_sets[score_name] = pruned
            selected_scores = scores[pruned]
            score_correlations = {}
            for statistic_name, values in {
                "routing_score": routing_scores,
                "selection_frequency": selection_frequency,
                "expert_norm": expert_norms,
                "token_count": token_count,
            }.items():
                if scores.std(unbiased=False) == 0 or values.std(unbiased=False) == 0:
                    score_correlations[statistic_name] = None
                else:
                    score_correlations[statistic_name] = torch.corrcoef(
                        torch.stack([scores, values])
                    )[0, 1].item()
            score_statistics[score_name] = {
                "min": scores.min().item(),
                "max": scores.max().item(),
                "mean": scores.mean().item(),
                "std": scores.std(unbiased=False).item(),
                "pruned_mean": selected_scores.mean().item(),
                "pruned_min": selected_scores.min().item(),
                "pruned_max": selected_scores.max().item(),
                "pruned_routing_mean": routing_scores[pruned].mean().item(),
                "pruned_frequency_mean": selection_frequency[pruned].mean().item(),
                "pruned_norm_mean": expert_norms[pruned].mean().item(),
                "pruned_token_count_mean": token_count[pruned].mean().item(),
                "correlations": score_correlations,
            }

        overlap = {}
        score_names = list(pruned_sets)
        for left_idx, left_name in enumerate(score_names):
            left_set = set(pruned_sets[left_name])
            overlap[left_name] = {}
            for right_name in score_names[left_idx:]:
                right_set = set(pruned_sets[right_name])
                intersection = left_set & right_set
                union = left_set | right_set
                overlap[left_name][right_name] = {
                    "intersection_size": len(intersection),
                    "intersection": sorted(intersection),
                    "union_size": len(union),
                    "jaccard": len(intersection) / len(union) if union else 1.0,
                    "overlap_coefficient": (
                        len(intersection) / min(len(left_set), len(right_set))
                        if left_set and right_set
                        else 0.0
                    ),
                }

        analysis["layers"][str(layer_idx)] = {
            "num_experts": num_experts,
            "num_experts_to_prune": n_experts_to_prune,
            "protected_experts": sorted(protected_experts),
            "pruned_sets": pruned_sets,
            "score_statistics": score_statistics,
            "overlap": overlap,
            "global_statistics": {
                "routing_score_mean": routing_scores.mean().item(),
                "routing_score_std": routing_scores.std(unbiased=False).item(),
                "selection_frequency_mean": selection_frequency.mean().item(),
                "selection_frequency_std": selection_frequency.std(
                    unbiased=False
                ).item(),
                "expert_norm_mean": expert_norms.mean().item(),
                "expert_norm_std": expert_norms.std(unbiased=False).item(),
                "token_count_mean": token_count.mean().item(),
                "token_count_std": token_count.std(unbiased=False).item(),
            },
        }

    output_path = (
        Path(subspace_explainability_dirs["plots"])
        / "pruned_expert_score_set_analysis.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"Saved pruned expert score-set analysis to {output_path}")
    return analysis;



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

PARAMETRIC_PRUNING = False

# Layers to generate routing/explainability scatter plots for.
PLOT_LAYERS = list(range(LAYERS_PER_STEP))









@torch.no_grad()
def _iteratively_prune_experts(
    adapter,
    config,
    subspace_explainability_dirs,
):

    
    if config.experts_per_iteration <= 0:
        raise ValueError("experts_per_iteration must be greater than zero")
    if not 0 <= config.compression_ratio < 1:
        raise ValueError("compression_ratio must be in the range [0, 1)")

    original_experts = adapter.n_experts;

    target_pruned = min(
        int(original_experts * config.compression_ratio),
        original_experts - NUM_EXPERTS_PER_TOKEN,
    )
    if target_pruned == 0:
        print("Iterative pruning target is zero; skipping pruning.")
        return

    total_pruned = 0
    iteration = 0
    target_layers = list(range(adapter.n_layers))
    
    non_iterative_strategies = {
        "reap_score",
        "reap_squared",
        "least_frequency",
        "most_frequency",
        "least_routing_score",
        "most_routing_score",
        "least_routing_probability",
        "most_frequent_routing_score",
        "random",
    }
    freeze_scores_after_first_iteration = (
        config.pruning_strategy in non_iterative_strategies
    )
    frozen_scores_by_layer = {}
    frozen_frequency_by_layer = {}
    iterative_pruning_dir = (
        Path(subspace_explainability_dirs["pruning_statistics"])
        / "iterative_pruning"
    )
    iterative_pruning_dir.mkdir(parents=True, exist_ok=True)
    iteration_records = []

    if config.resume_from_latest_iteration:
        print(
            f"Resuming iterative pruning from latest iteration in "
            f"{iterative_pruning_dir}"
        )
        checkpoint_paths = sorted(
            iterative_pruning_dir.glob(
                f"iteration_*_{config.experts_per_iteration}_per_iteration.json"
            )
        )
        if checkpoint_paths:
            latest_checkpoint = checkpoint_paths[-1]
            with open(latest_checkpoint, "r", encoding="utf-8") as manifest_file:
                latest_record = json.load(manifest_file)

            iteration = latest_record["iteration"];

            if freeze_scores_after_first_iteration:
                saved_scores = latest_record.get("frozen_scores_by_layer")
                saved_frequency = latest_record.get(
                    "frozen_selection_frequency_by_layer"
                )
                if saved_scores is None or saved_frequency is None:
                    raise ValueError(
                        "Cannot resume a frozen-score strategy without its "
                        "first-iteration score cache"
                    )
                frozen_scores_by_layer = {
                    int(layer_idx): torch.tensor(scores)
                    for layer_idx, scores in saved_scores.items()
                }
                frozen_frequency_by_layer = {
                    int(layer_idx): torch.tensor(frequency)
                    for layer_idx, frequency in saved_frequency.items()
                }

            cumulative_by_layer = latest_record[
                "cumulative_experts_to_prune_by_layer"
            ]
            for layer_idx in target_layers:
                experts_to_prune = set(
                    cumulative_by_layer.get(str(layer_idx), [])
                )
                if experts_to_prune:
                    adapter.replace_router(experts_to_prune, layer_idx)

            cumulative_counts = {
                len(cumulative_by_layer[str(layer_idx)])
                for layer_idx in target_layers
            }
            if len(cumulative_counts) != 1:
                raise ValueError(
                    f"Invalid pruning checkpoint {latest_checkpoint}: "
                    "layers have different cumulative pruning counts"
                )
            total_pruned = cumulative_counts.pop()
            for path in checkpoint_paths:
                if int(path.name.split("_")[1]) <= iteration:
                    with open(path, "r", encoding="utf-8") as manifest_file:
                        iteration_records.append(json.load(manifest_file))
            print(
                f"Resuming iterative pruning from completed iteration {iteration} "
                f"({total_pruned}/{target_pruned} experts removed per layer)"
            )

    while total_pruned < target_pruned:
        iteration += 1
        experts_this_iteration = min(
            config.experts_per_iteration,
            target_pruned - total_pruned,
        )
        print(
            f"Starting iterative pruning iteration {iteration}: "
            f"pruning up to {experts_this_iteration} experts per layer"
        )

        for layer_idx in target_layers:
            experts = adapter.model.model.layers[layer_idx].mlp.experts
            router = adapter.model.model.layers[layer_idx].mlp.gate
            if not freeze_scores_after_first_iteration or iteration == 1:
                experts.set_replacement_aware_experts(
                    getattr(router, "experts_to_drop", None) or set()
                )
                experts.reset_reap_statistics()


        if not freeze_scores_after_first_iteration or iteration == 1:
            gate_logits, _, _ = load_calibs(
                adapter=adapter,
                n_samples=config.calib_size,
                batch_size=config.calibs_batch_size,
                dataset=(
                    adapter.config.calibration_mixture
                    or adapter.config.dataset
                ),
                target_layers=target_layers,
                include_answers=adapter.config.include_answers,
                seed=config.seed,
            )


        pruned_by_layer = {}
        candidate_experts_by_strategy_by_layer = {}
        for layer_idx in target_layers:
            if freeze_scores_after_first_iteration and iteration > 1:
                experts_scores = frozen_scores_by_layer[layer_idx]
                selection_frequency = frozen_frequency_by_layer[layer_idx]
            else:
                gate_logits_layer = torch.cat(gate_logits[layer_idx], dim=0).float()
                routing_probs = torch.softmax(gate_logits_layer, dim=-1)
                selection_frequency = torch.bincount(
                    torch.topk(
                        gate_logits_layer,
                        k=min(NUM_EXPERTS_PER_TOKEN, gate_logits_layer.shape[-1]),
                        dim=-1,
                    ).indices.reshape(-1),
                    minlength=gate_logits_layer.shape[-1],
                ).float()

                statistics = (
                    adapter.model.model.layers[layer_idx].mlp.experts
                    .get_reap_statistics()
                )
                experts_scores = _get_pruning_scores(
                    config.pruning_strategy,
                    statistics,
                    routing_probs,
                    selection_frequency,
                )
                if freeze_scores_after_first_iteration:
                    frozen_scores_by_layer[layer_idx] = experts_scores.detach().clone()
                    frozen_frequency_by_layer[layer_idx] = selection_frequency.detach().clone()

            protected_experts = set()
            router = adapter.model.model.layers[layer_idx].mlp.gate
            already_pruned = set(getattr(router, "experts_to_drop", None) or set())


            if config.exclude_hitters:
                protected_experts = set(
                    torch.topk(
                        selection_frequency,
                        k=min(NUM_EXPERTS_PER_TOKEN, len(selection_frequency)),
                    ).indices.tolist()
                )

            candidate_experts_by_strategy = {}
            candidate_experts_by_strategy[config.pruning_strategy] = []
            for strategy_name, strategy_scores in {
                config.pruning_strategy: experts_scores
            }.items():
                available = [
                    expert_idx
                    for expert_idx in torch.argsort(strategy_scores).tolist()
                    if expert_idx not in protected_experts
                    and expert_idx not in already_pruned
                ]
                candidate_experts_by_strategy[strategy_name] = available[
                    :experts_this_iteration
                ]
                candidate_experts_by_strategy_by_layer.setdefault(
                    strategy_name, {}
                )[str(layer_idx)] = candidate_experts_by_strategy[strategy_name]

            experts_to_prune = set(
                candidate_experts_by_strategy[config.pruning_strategy]
            )
            if not experts_to_prune:
                continue

            adapter.replace_router(experts_to_prune, layer_idx);

            pruned_by_layer[str(layer_idx)] = sorted(experts_to_prune)


            print(
                f"Iteration {iteration}: layer {layer_idx} pruned "
                f"{sorted(experts_to_prune)} using "
                f"{config.pruning_strategy}"
            )

            if iteration == 1:
                torch.save(
                    gate_logits_layer,
                    subspace_explainability_dirs["gate_logits"]
                    / f"layer_{layer_idx}_gate_logits.pt",
                )
                torch.save(
                    statistics,
                    subspace_explainability_dirs["reap_statistics"]
                    / f"expert_reap_statistics_{layer_idx}.pt",
                )
        if not pruned_by_layer:
            raise RuntimeError(
                "Iterative pruning made no progress; all candidate experts "
                "may be protected by exclude_hitters."
            )

        counts = {len(experts) for experts in pruned_by_layer.values()}
        if len(pruned_by_layer) != len(target_layers) or counts != {
            experts_this_iteration
        }:
            raise RuntimeError(
                "Iterative pruning did not prune the requested number of "
                "experts in every layer: "
                f"{pruned_by_layer}"
            )

        cumulative_by_layer = {}
        for layer_idx in target_layers:
            router = adapter.model.model.layers[layer_idx].mlp.gate
            cumulative_by_layer[str(layer_idx)] = sorted(router.experts_to_drop)

        iteration_record = {
            "iteration": iteration,
            "experts_requested_per_layer": experts_this_iteration,
            "new_experts_to_prune_by_layer": pruned_by_layer,
            "cumulative_experts_to_prune_by_layer": cumulative_by_layer,
            "candidate_experts_to_prune_by_strategy": candidate_experts_by_strategy_by_layer,
        }
        if freeze_scores_after_first_iteration:
            iteration_record["frozen_scores_by_layer"] = {
                str(layer_idx): scores.tolist()
                for layer_idx, scores in frozen_scores_by_layer.items()
            }
            iteration_record["frozen_selection_frequency_by_layer"] = {
                str(layer_idx): frequency.tolist()
                for layer_idx, frequency in frozen_frequency_by_layer.items()
            }
        iteration_records.append(iteration_record)
        with open(
            iterative_pruning_dir / f"iteration_{iteration:03d}_{config.experts_per_iteration}_per_iteration.json",
            "w",
            encoding="utf-8",
        ) as manifest_file:
            json.dump(iteration_record, manifest_file, indent=2)

        total_pruned += experts_this_iteration
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"Completed iterative pruning iteration {iteration}: "
            f"{total_pruned}/{target_pruned} experts removed per layer"
        )

    with open(
        iterative_pruning_dir / f"final_pruning_manifest_{config.experts_per_iteration}_per_iteration.json",
        "w",
        encoding="utf-8",
    ) as manifest_file:
        json.dump(
            {
                "pruning_strategy": config.pruning_strategy,
                "compression_ratio": config.compression_ratio,
                "original_experts_per_layer": original_experts,
                "target_pruned_per_layer": target_pruned,
                "experts_per_iteration": config.experts_per_iteration,
                "iterations": iteration_records,
            },
            manifest_file,
            indent=2,
        )
    print(
        f"Saved iterative pruning manifest to "
        f"{iterative_pruning_dir / f'final_pruning_manifest_{config.experts_per_iteration}_per_iteration.json'}"
    )











@torch.no_grad()
def main(trial: optuna.Trial = None, config: CompressionConfig | None = None):
    gc.collect()
    torch.cuda.empty_cache()

    adapter = None
    start_memory_usage_worker()

    if not config:
        config = CompressionConfig.from_args()

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    print(config.to_dict())

    model, tokenizer = reload_compressed_model(config.model)

    adapter = ModelAdapter.from_model(model=model, tokenizer=tokenizer)

    adapter.config = config

    n_layers = adapter.n_layers

    layers_per_step = LAYERS_PER_STEP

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
        dataset_directory_name=(
            calibration_mixture_name(config.calibration_mixture)
            if config.calibration_mixture
            else config.dataset
        ),
    )

    if config.calibrate:
        calibration_config_path = (
            subspace_explainability_dirs["config"] / "calibration_config.json"
        )
        with calibration_config_path.open("w", encoding="utf-8") as config_file:
            json.dump(config.to_dict(), config_file, indent=2)
            config_file.write("\n")
        print(f"Saved calibration config to {calibration_config_path}")

    plot_layers = PLOT_LAYERS

    eval_args = Namespace(
        model=None,
        batch_size=8,
        pruned_layer=layer_idx_to_prune if config.prune_experts else None,
        tasks=[config.eval_task],
        limit=config.eval_size_limit,
        exclude_hitters=config.exclude_hitters,
        confirm_run_unsafe_code=True,
        compression_ratio=config.compression_ratio,
        pruning_strategy=config.pruning_strategy,
        calibration_size=config.calib_size,
        normalize_explainability_scores=config.normalize_explainability_scores,
        explainability_calculation_method=config.explainability_calculation_method,
        explainability_type=config.explainability_type,
        iterative_pruning=config.iterative_pruning,
        experts_per_iteration=config.experts_per_iteration,
        save_directory=(
            subspace_explainability_dirs["metrics_pruned"]
            if config.prune_experts
            else subspace_explainability_dirs["metrics_original"]
        ),
    );




    if config.extrinsic_eval:
        ### Display previous evaluation results, they are json files, just extract the key "results"
        _print_previous_evaluation_results(
            subspace_explainability_dirs["metrics_pruned"]
        )
        _print_previous_evaluation_results(
            subspace_explainability_dirs["metrics_original"]
        )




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

            moe_block.__class__ = (
                Qwen3MoeCustomSparseMoeBlock
                if adapter.arch == "qwen3_moe"
                else CustomSparseMoEBlock
            )

            adapter.replace_OMoEExperts(
                layer_idx, saving_path=subspace_explainability_dirs, explainability_calculation_method=config.explainability_calculation_method
            )

            print(f"Replacing OMoE experts is Done, layer: {layer_idx}")




    if config.iterative_pruning and config.prune_experts:

        for pruned_layer_idx in range(n_layers):
            experts_to_prune = set()
            manifest_path = (
                subspace_explainability_dirs["pruning_statistics"]
                / "iterative_pruning"
                / f"iteration_{config.pruning_checkpoint_iteration:03d}_{config.experts_per_iteration}_per_iteration.json"
            )
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Pruning checkpoint iteration {config.pruning_checkpoint_iteration} "
                    f"not found at {manifest_path}"
                )
            with open(manifest_path, "r", encoding="utf-8") as f:
                iteration_record = json.load(f)
                experts_to_prune = set(
                    iteration_record["cumulative_experts_to_prune_by_layer"].get(
                        str(pruned_layer_idx), []
                    )
                )

            print(f"Experts to prune for layer {pruned_layer_idx}: {experts_to_prune}")

            if experts_to_prune:
                print(f"Replacing router for layer {pruned_layer_idx} with experts: {experts_to_prune}")
                adapter.replace_router(experts_to_prune, pruned_layer_idx);


        


    elif config.iterative_pruning:
        
        _iteratively_prune_experts(
            adapter=adapter,
            config=config,
            subspace_explainability_dirs=subspace_explainability_dirs,
        )





    elif config.prune_experts and not config.iterative_pruning and config.extrinsic_eval:

        ### 

        #     num_samples=8,
        #     seq_len=128,
        #     device=adapter.model.device,
        # );




        for pruned_layer_idx in range(n_layers):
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
            ).float();




            num_experts = gate_logits.shape[-1]


            assert num_experts == adapter.n_experts, (
                f"Number of experts mismatch at layer "
                f"{pruned_layer_idx}: "
                f"gate logits has {num_experts}, "
                f"adapter has {adapter.n_experts}"
            )

            routing_probs = torch.softmax(
                gate_logits,
                dim=-1,
            )


            avg_routing_score = routing_probs.mean(dim=0)


            top_k_indices = torch.topk(
                gate_logits,
                k=NUM_EXPERTS_PER_TOKEN,
                dim=-1,
            ).indices


            selection_frequency = torch.bincount(
                top_k_indices.reshape(-1),
                minlength=num_experts,
            ).float()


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


            reap_statistics = torch.load(
                reap_statistics_path,
                map_location="cpu",
            )

            reap_scores = reap_statistics["scores"].float()
            replaceablity_only_scores = _get_replaceability_score(
                reap_statistics
            ).float()


            assert reap_scores.shape == normalized_routing_score.shape, (
                f"Shape mismatch at layer "
                f"{pruned_layer_idx}: "
                f"routing={normalized_routing_score.shape}, "
                f"REAP={reap_scores.shape}"
            )

            assert replaceablity_only_scores.shape == normalized_routing_score.shape, (
                f"Shape mismatch at layer "
                f"{pruned_layer_idx}: "
                f"routing={normalized_routing_score.shape}, "
                f"replaceability-only={replaceablity_only_scores.shape}"
            )

            if config.pruning_strategy == "least_frequency":
                experts_scores = normalized_frequency
                score_description = "normalized_selection_frequency"

            elif config.pruning_strategy == "most_frequency":
                experts_scores = -normalized_frequency
                score_description = "negative_normalized_selection_frequency"

            elif config.pruning_strategy == "reap_score":
                experts_scores = reap_scores
                score_description = "reap_score"

            elif config.pruning_strategy == "reap_squared":
                try:
                    experts_scores = reap_statistics["scores_squared"].float()
                except KeyError as error:
                    raise KeyError(
                        "REAP statistics do not contain 'scores_squared'; "
                        "recalibrate the model before using reap_squared."
                    ) from error
                assert experts_scores.shape == normalized_routing_score.shape, (
                    f"Shape mismatch at layer "
                    f"{pruned_layer_idx}: "
                    f"routing={normalized_routing_score.shape}, "
                    f"REAP squared={experts_scores.shape}"
                )
                score_description = "reap_squared"

            elif config.pruning_strategy == "replaceablity_only_score":
                experts_scores = replaceablity_only_scores
                score_description = "replaceablity_only_score"

            elif config.pruning_strategy == "replaceability_score_norm_unsquared":
                try:
                    experts_scores = reap_statistics[
                        "replaceability_score_norm_unsquared"
                    ].float()
                except KeyError as error:
                    raise KeyError(
                        "REAP statistics do not contain "
                        "'replaceability_score_norm_unsquared'; recalibrate "
                        "the model before using this strategy."
                    ) from error
                score_description = "replaceability_score_norm_unsquared"

            elif config.pruning_strategy == "replaceability_score_norm_unsquared_unnormalized":
                experts_scores = reap_statistics[
                    "replaceability_score_norm_unsquared_unnormalized"
                ].float()
                score_description = (
                    "replaceability_score_norm_unsquared_unnormalized"
                )
            elif config.pruning_strategy == "replaceablity_amplified_score":
                try:
                    experts_scores = reap_statistics[
                        "replaceablity_amplified_score"
                    ].float()
                except KeyError as error:
                    raise KeyError(
                        "REAP statistics do not contain "
                        "'replaceablity_amplified_score'; "
                        "recalibrate the model before using this strategy."
                    ) from error
                assert experts_scores.shape == normalized_routing_score.shape, (
                    f"Shape mismatch at layer "
                    f"{pruned_layer_idx}: "
                    f"routing={normalized_routing_score.shape}, "
                    f"replaceability-amplified={experts_scores.shape}"
                )
                score_description = "replaceablity_amplified_score"

            elif config.pruning_strategy == "replaceablity_amplified_score_unnormalized":
                try:
                    experts_scores = reap_statistics[
                        "replaceablity_amplified_score_unnormalized"
                    ].float()
                except KeyError as error:
                    raise KeyError(
                        "REAP statistics do not contain "
                        "'replaceablity_amplified_score_unnormalized'; "
                        "recalibrate the model before using this strategy."
                    ) from error
                score_description = "replaceablity_amplified_score_unnormalized"

            elif config.pruning_strategy == "most_frequent_routing_score":
                experts_scores = -normalized_routing_score
                score_description = "negative_normalized_routing_score"

            elif config.pruning_strategy == "least_routing_score":
                experts_scores = normalized_routing_score
                score_description = "normalized_routing_score"

            elif config.pruning_strategy == "random":
                experts_scores = torch.rand_like(selection_frequency)
                score_description = "random"

            else:
                print(f"⚠️ Unknown pruning strategy: {config.pruning_strategy}.")

                print("Defaulting to normalized routing score.")

                experts_scores = normalized_routing_score

                score_description = "normalized_routing_score"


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

            _, sorted_expert_indices = torch.sort(experts_scores, descending=False)

            most_frequent_experts = torch.topk(
                selection_frequency,
                k=min(8, num_experts),
                largest=True,
            ).indices
            most_frequent_experts = set(most_frequent_experts.tolist())
            protected_experts = (
                most_frequent_experts if config.exclude_hitters else set()
            )

            # 12. Prune lowest-scoring non-protected experts
            # ========================================================

            experts_to_prune = set()

            for expert_idx in sorted_expert_indices.tolist():

                if expert_idx in protected_experts:
                    continue

                experts_to_prune.add(expert_idx)

                if len(experts_to_prune) == n_experts_to_prune:
                    break

            moe_block = adapter.model.model.layers[pruned_layer_idx].mlp


            if PARAMETRIC_PRUNING:
                drop_experts_in_layer(moe_block, experts_to_prune);

            
            else:
                print("⚠️ Parametric pruning is disabled. Only router weights will be updated.")
                print(f"Pruning experts {experts_to_prune} in layer {pruned_layer_idx} using strategy {config.pruning_strategy} with score {score_description}.")
                adapter.replace_router(
                    experts_to_prune,
                    pruned_layer_idx,
                );

                
                
            if torch.cuda.is_available():
                torch.cuda.empty_cache()








    else:
        print(f"⚠️ Pruning skipped for calibration: {adapter.config.dataset}")

    for start_idx in range(0, n_layers, layers_per_step):
        target_layers = [
            i for i in range(start_idx, min(n_layers, start_idx + layers_per_step))
        ]

        if config.extrinsic_eval and not config.subspace_explainability_calculation:
            _print_previous_evaluation_results(
                subspace_explainability_dirs["metrics_pruned"]
            )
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

        if (
            config.calibrate
            and not config.subspace_explainability_calculation
            and config.prune_experts
        ):
            print(
                f"✅ Starting calibration for: {adapter.config.dataset}, "
                f"layers {start_idx} to {min(n_layers, start_idx + layers_per_step)}"
            )

            _, mlp_activations, _ = load_calibs(
                adapter=adapter,
                n_samples=config.calib_size,
                batch_size=config.calibs_batch_size,
                dataset=(
                    adapter.config.calibration_mixture
                    or adapter.config.dataset
                ),
                target_layers=target_layers,
                include_answers=adapter.config.include_answers,
                seed=config.seed,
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
                dataset=(
                    adapter.config.calibration_mixture
                    or adapter.config.dataset
                ),
                target_layers=target_layers,
                include_answers=adapter.config.include_answers,
                seed=config.seed,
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


                # Track the last rank's paths for the summary log below.
                selected_statistics_path = unselected_statistics_path = None



                reap_statistics_dir = subspace_explainability_dirs["reap_statistics"];

                reap_statistics = experts.get_reap_statistics()

                print(
                    f"reap_statistics['norms'].shape: {reap_statistics['norms'][0].shape}"
                )
                print(
                    f"reap_statistics['norms'] length: {len(reap_statistics['norms'])}"
                )
                print(f"reap_statistics['scores'].shape: {reap_statistics['scores'].shape}")

                reap_statistics_path = (
                    reap_statistics_dir / f"expert_reap_statistics_{layer_idx}.pt"
                )

                torch.save(
                    reap_statistics,
                    reap_statistics_path,
                )
                torch.save(
                    reap_statistics["cosine_statistics"],
                    subspace_explainability_dirs["cosine_statistics"]
                    / f"layer_{layer_idx}_cosine_statistics.pt",
                )
                torch.save(
                    reap_statistics["score_terms"],
                    subspace_explainability_dirs["reap_statistics"]
                    / f"expert_score_terms_{layer_idx}.pt",
                )

                print("KEYS in reap_statistics: ", reap_statistics.keys())

                # ========================================================
                # Logging
                # ========================================================

                reap_scores = reap_statistics["scores"]

                replaceablity_only_score = reap_statistics[
                    "replaceablity_only_score"
                ];

                reap_token_count = reap_statistics["token_count"]

                active_experts = (reap_token_count > 0).sum().item()

                print(
                    f"✅ Expert statistics saved:\n"
                    f"   Selected explainability:   {selected_statistics_path}\n"
                    f"   Unselected explainability: {unselected_statistics_path}\n"
                    f"   REAP statistics:           {reap_statistics_path}\n"
                    f"\n"
                    f"   REAP active experts: {active_experts}/{experts.num_experts}\n"
                    f"   REAP min: {reap_scores.min().item():.6e}\n"
                    f"   REAP max: {reap_scores.max().item():.6e}\n"
                    f"   REAP mean: {reap_scores.mean().item():.6e}\n"

                );


                print(
                    f"   REAP range: "
                    f"[{reap_scores.min().item():.6e}, "
                    f"{reap_scores.max().item():.6e}]"
                );


    visualize_plots = True

    if visualize_plots:
        _analyze_pruned_expert_sets(
            subspace_explainability_dirs=subspace_explainability_dirs,
            layer_indices=PLOT_LAYERS,
            compression_ratio=config.compression_ratio,
            exclude_hitters=config.exclude_hitters,
            num_experts_per_token=NUM_EXPERTS_PER_TOKEN,
        )
        # run_visualizations(
        #     plot_layers=PLOT_LAYERS,
        #     subspace_explainability_dirs=subspace_explainability_dirs,
        #     num_experts_per_token=NUM_EXPERTS_PER_TOKEN,
        #     explainability_ranks=EXPLAINABILITY_RANKS,
        # )


if __name__ == "__main__":
    main()
