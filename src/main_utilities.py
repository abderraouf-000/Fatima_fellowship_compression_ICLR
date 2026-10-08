import os
import pickle
import random
from pathlib import Path
from typing import Literal
from src.adapters.CompressionConfig import CompressionConfig
import torch




def get_verification_batch(
    vocab_size: int,
    num_samples: int = 8,
    seq_len: int = 128,
    seed: int = 0,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Random token ids for verifying masked-vs-physical pruning equivalence.
    Any input works here since the check is a pure numerics comparison
    (masked softmax == softmax over rows physically removed), not a
    behavioral/quality check.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(
        low=0, high=vocab_size, size=(num_samples, seq_len), generator=g
    ).to(device)








def create_experiment_directories(
    output_root: str,
    dataset: str,
    experiment_name: str,
    dataset_directory_name: str | None = None,
):
    """
    Create the directory structure for one experiment.

    Returns
    -------
    dict[str, Path]
        Paths to the main experiment directories.
    """

    experiment_dir = (
        Path(output_root)
        / (dataset_directory_name or dataset)
        / experiment_name
    )

    directories = {
        "root": experiment_dir,
        "config": experiment_dir / "config",
        "router_statistics": experiment_dir / "router_statistics",
        "tensors": experiment_dir / "tensors",
        "gate_logits": experiment_dir / "tensors" / "gate_logits",
        "activations": experiment_dir / "tensors" / "activations",
        "experts_activations": experiment_dir / "tensors" / "experts_activations",
        "attention": experiment_dir / "tensors" / "attention",
        "final_subspace_explanation_statistics": experiment_dir / "tensors" / "final_subspace_explanation_statistics",
        "reap_statistics": experiment_dir / "tensors" / "reap_statistics",
        "cosine_statistics": experiment_dir / "tensors" / "cosine_statistics",
        "pruning_statistics": experiment_dir / "pruning_statistics",
        "correlations": experiment_dir / "correlations",
        "plots": experiment_dir / "plots",
        "metrics_original": experiment_dir / "metrics_original",
        "metrics_pruned": experiment_dir / "metrics_pruned",
    }

    for path in directories.values():
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    return directories






















PruningStrategy = Literal[
    "most_frequent",
    "least_frequent",
    "random",
]




def pearson_correlation(x, y):
    """
    Compute Pearson correlation while ignoring non-finite values.
    """
    x = x.float()
    y = y.float()

    mask = torch.isfinite(x) & torch.isfinite(y)

    x = x[mask]
    y = y[mask]

    if len(x) < 2:
        return float("nan")

    # Constant vector -> correlation is undefined
    if torch.std(x) == 0 or torch.std(y) == 0:
        return float("nan")

    return torch.corrcoef(torch.stack([x, y]))[0, 1].item()








def compute_expert_pruning_sets(
    save_dir: str,
    n_layers: int,
    config: CompressionConfig,
    strategy: PruningStrategy,
    router_top_k: int = 8,
    gate_logits_path: str = None,
    n_prune: int = 6,
    seed: int = 42,
):
    """
    Compute expert-pruning sets for one calibration dataset.

    Router/gate logits must come from the UNPRUNED model.

    Parameters
    ----------
    save_dir:
        Directory containing the saved unpruned gate logits.

    n_layers:
        Number of model layers.

    config:
        Compression configuration. `config.dataset` identifies
        the calibration dataset.

    strategy:
        Expert-selection strategy:
            - "most_frequent"  : prune the experts most often selected
                                  among the router's top-k picks.
            - "least_frequent" : prune the experts with the lowest
                                  average routing probability across
                                  the FULL expert set (not limited to
                                  experts that appear in the top-k).
            - "random"

    router_top_k:
        Number of top router experts considered for each token.

    n_prune:
        Number of experts to select for pruning per layer.

    seed:
        Random seed for the random strategy.

    Returns
    -------
    pruning_sets : dict[int, list[int]]
        Mapping:
            layer_idx -> experts to prune

    statistics : dict[int, dict]
        Full expert-routing statistics for each layer.
    """

    if strategy not in {
        "most_frequent",
        "least_frequent",
        "random",
    }:
        raise ValueError(f"Unknown pruning strategy: {strategy}")

    if router_top_k <= 0:
        raise ValueError(f"router_top_k must be > 0, got {router_top_k}")

    if n_prune <= 0:
        raise ValueError(f"n_prune must be > 0, got {n_prune}")

    # Reproducibility for random pruning.
    random.seed(seed)
    torch.manual_seed(seed)

    calibration_dataset = config.dataset

    pruning_sets: dict[int, list[int]] = {}
    statistics: dict[int, dict] = {}

    for layer_idx in range(n_layers):

        gate_path = os.path.join(
            gate_logits_path,
            f"layer_{layer_idx}_gate_logits.pt",
        )

        if not os.path.exists(gate_path):
            print(f"[MISSING] {gate_path} does not exist. Skipping layer {layer_idx}.")
            continue

        # =====================================================
        # Load router logits
        # =====================================================

        layer_calibration_logits = torch.load(
            gate_path,
            map_location="cpu",
            weights_only=True,
        );


        if layer_calibration_logits.ndim != 2:
            raise ValueError(
                f"Expected [tokens, experts] for layer "
                f"{layer_idx}, got shape "
                f"{tuple(layer_calibration_logits.shape)}"
            )

        n_tokens, n_experts = layer_calibration_logits.shape

        if router_top_k > n_experts:
            raise ValueError(
                f"router_top_k={router_top_k} is larger than n_experts={n_experts}"
            )

        if n_prune > n_experts:
            raise ValueError(f"n_prune={n_prune} is larger than n_experts={n_experts}")

        # =====================================================
        # Convert router logits to probabilities
        # =====================================================
        # Softmax is monotonic, so it doesn't change which experts
        # end up in the per-token top-k, but it gives us a properly
        # normalized routing probability per expert, which is what
        # we actually want to reason about (rather than raw,
        # unnormalized logit magnitudes).

        layer_calibration_probs = torch.softmax(
            layer_calibration_logits,
            dim=-1,
        );


        # =====================================================
        # Top-k experts per token (selection frequency)
        # =====================================================

        top_k_indices = torch.topk(
            layer_calibration_probs,
            k=router_top_k,
            dim=-1,
        ).indices




        # [tokens, top_k] -> [tokens * top_k]
        top_k_indices_flat = top_k_indices.reshape(-1)

        # =====================================================
        # Expert selection frequency (within top-k routing only)
        # =====================================================

        expert_counts = torch.bincount(
            top_k_indices_flat,
            minlength=n_experts,
        )

        total_selections = expert_counts.sum()

        if total_selections == 0:
            raise ValueError(f"No expert selections found for layer {layer_idx}")

        expert_frequencies = expert_counts.float() / total_selections

        # =====================================================
        # Expert average routing probability (FULL expert set)
        # =====================================================
        # Unlike expert_counts (which only reflects experts that
        # were actually chosen among the top-k per token, and is
        # therefore blind to how the remaining experts compare to
        # each other), this is computed over every expert in the
        # layer, using the full softmax distribution per token.

        expert_avg_probs = layer_calibration_probs.mean(dim=0)

        # =====================================================
        # Select experts to prune
        # =====================================================

        if strategy == "most_frequent":

            # Prune the experts the router relies on most heavily,
            # based on how often they land in the top-k per token.
            experts_to_prune = torch.topk(
                expert_counts,
                k=n_prune,
                largest=True,
            ).indices

        elif strategy == "least_frequent":

            # Prune the experts with the lowest average routing
            # probability across the WHOLE expert set, not just
            # among experts that happened to appear in the top-k.
            # This avoids arbitrary tie-breaking among the many
            # experts that may have zero top-k selections.
            experts_to_prune = torch.topk(
                expert_avg_probs,
                k=n_prune,
                largest=False,
            ).indices

        else:  # random
            experts_to_prune = torch.tensor(
                random.sample(
                    range(n_experts),
                    n_prune,
                ),
                dtype=torch.long,
            )

        experts_to_prune = experts_to_prune.tolist()

        # =====================================================
        # Store pruning set
        # =====================================================

        pruning_sets[layer_idx] = experts_to_prune

        # =====================================================
        # Store full statistics
        # =====================================================

        statistics[layer_idx] = {
            "expert_counts": expert_counts.tolist(),
            "expert_frequencies": expert_frequencies.tolist(),
            "expert_avg_probabilities": expert_avg_probs.tolist(),
            "n_tokens": n_tokens,
            "n_experts": n_experts,
            "router_top_k": router_top_k,
            "n_prune": n_prune,
            "strategy": strategy,
            "seed": seed,
            "experts_to_prune": experts_to_prune,
        }

        print(
            f"{calibration_dataset} | "
            f"Layer {layer_idx:>3} | "
            f"Strategy: {strategy:<14} | "
            f"Prune: {experts_to_prune}"
        )

    # =========================================================
    # Save results ONCE
    # =========================================================

    os.makedirs(
        save_dir,
        exist_ok=True,
    )

    pruning_path = os.path.join(
        save_dir,
        (f"{strategy}_top{router_top_k}_drop{n_prune}.pkl"),
    )

    statistics_path = os.path.join(
        save_dir,
        (f"expert_router_statistics_top{router_top_k}.pkl"),
    )

    metadata = {
        "dataset": calibration_dataset,
        "strategy": strategy,
        "router_top_k": router_top_k,
        "n_prune": n_prune,
        "seed": seed,
        "n_layers": n_layers,
    }

    pruning_data = {
        "metadata": metadata,
        "pruning_sets": pruning_sets,
    }

    statistics_data = {
        "metadata": metadata,
        "statistics": statistics,
    }

    with open(
        pruning_path,
        "wb",
    ) as f:
        pickle.dump(
            pruning_data,
            f,
        )

    with open(
        statistics_path,
        "wb",
    ) as f:
        pickle.dump(
            statistics_data,
            f,
        )

    print(f"\nSaved pruning sets to:\n  {pruning_path}")

    print(f"Saved router statistics to:\n  {statistics_path}")

    return pruning_sets, statistics