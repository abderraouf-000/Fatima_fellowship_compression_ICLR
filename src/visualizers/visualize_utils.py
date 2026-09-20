from pathlib import Path

import torch

import matplotlib.pyplot as plt


def load_reap_statistics(reap_dir, layer_idx):
    """Returns (reap_scores, reap_norms) for one layer."""
    path = Path(reap_dir) / f"expert_reap_statistics_{layer_idx}.pt"
    stats = torch.load(path, map_location="cpu")
    return stats["scores"].float(), stats["norms"]


def load_gate_logits(gate_logits_dir, layer_idx):
    path = Path(gate_logits_dir) / f"layer_{layer_idx}_gate_logits.pt"
    gate_logits = torch.load(path, map_location="cpu").float()
    print(f"Layer {layer_idx}: Gate logits shape = {gate_logits.shape}")
    return gate_logits


def load_pairwise_cosine_scores(pairwise_cosine_dir, layer_idx):
    """Load selected / unselected / mixed pairwise cosine similarity scores for one layer.

    Returns (scores_dict, missing_paths). `scores_dict` is None if any file
    is missing; `missing_paths` lists what wasn't found.
    """
    pairwise_cosine_dir = Path(pairwise_cosine_dir)

    paths = {
        "selected": pairwise_cosine_dir
        / f"expert_selected_pairwise_cosine_{layer_idx}.pt",
        "unselected": pairwise_cosine_dir
        / f"expert_unselected_pairwise_cosine_{layer_idx}.pt",
        "mixed": pairwise_cosine_dir / f"expert_mixed_pairwise_cosine_{layer_idx}.pt",
    }

    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        return None, missing

    scores = {
        name: torch.load(p, map_location="cpu").float() for name, p in paths.items()
    }
    return scores, []


def load_explainability_scores(statistics_dir, layer_idx, rank):
    """Load selected / weighted_selected / unselected / all explainability
    tensors for one (layer, rank) pair.

    Returns (scores_dict, missing_paths). `scores_dict` is None if any file
    is missing; `missing_paths` lists what wasn't found.
    """
    statistics_dir = Path(statistics_dir)

    paths = {
        "selected": statistics_dir
        / f"expert_explainability_selected_{layer_idx}_rank{rank}.pt",
        "weighted_selected": statistics_dir
        / f"expert_explainability_weighted_selected_{layer_idx}_rank{rank}.pt",
        "unselected": statistics_dir
        / f"expert_explainability_unselected_{layer_idx}_rank{rank}.pt",
        "all": statistics_dir / f"expert_explainability_all_{layer_idx}_rank{rank}.pt",
    }

    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        return None, missing

    scores = {
        name: torch.load(p, map_location="cpu").float() for name, p in paths.items()
    }
    return scores, []


def load_expert_norms(experts_activations_dir, layer_idx):
    """Load selected / unselected / all activation norms for one layer.

    Returns (norms_dict, missing_paths), same convention as
    `load_explainability_scores`.
    """
    experts_activations_dir = Path(experts_activations_dir)

    paths = {
        "selected": experts_activations_dir / f"expert_selected_norms_{layer_idx}.pt",
        "unselected": experts_activations_dir
        / f"expert_unselected_norms_{layer_idx}.pt",
        "all": experts_activations_dir / f"expert_all_norms_{layer_idx}.pt",
    }

    missing = [p for p in paths.values() if not p.exists()]
    if missing:
        return None, missing

    norms = {
        name: torch.load(p, map_location="cpu").float() for name, p in paths.items()
    }
    return norms, []


def normalize(x):
    """Scale a tensor so its max value is 1.0 (no-op if max <= 0)."""
    max_val = x.max()
    return x / max_val if max_val > 0 else x.clone()


def compute_expert_norms(reap_norms):
    """Mean output norm for each expert, from a list of per-expert tensors."""
    return torch.tensor(
        [
            norms.float().mean().item() if norms.numel() > 0 else 0.0
            for norms in reap_norms
        ]
    )


def compute_routing_score(gate_logits):
    """Average softmax routing probability assigned to each expert."""
    routing_probs = torch.softmax(gate_logits, dim=-1)
    return routing_probs.mean(dim=0)


def compute_selection_frequency(gate_logits, num_experts_per_token, num_experts):
    """Number of times each expert appears in the top-k routing decisions."""
    top_k_indices = torch.topk(gate_logits, k=num_experts_per_token, dim=-1).indices
    return torch.bincount(top_k_indices.reshape(-1), minlength=num_experts).float()


def top_k_expert_mask(selection_frequency, num_experts, k=8):
    """Boolean mask marking the `k` most frequently selected experts.

    Returns (mask, expert_indices).
    """
    num_top = min(k, num_experts)
    top_experts = torch.topk(selection_frequency, k=num_top, largest=True).indices

    mask = torch.zeros(num_experts, dtype=torch.bool)
    mask[top_experts] = True
    return mask, top_experts


def combined_conventional_importance(
    normalized_frequency, normalized_routing_score, normalized_norm
):
    """Simple average of the three normalized conventional importance signals."""
    return (normalized_frequency + normalized_routing_score + normalized_norm) / 3.0


def pearson_correlation(x, y):
    """Pearson correlation between two 1-D tensors, ignoring non-finite values.

    Returns float('nan') if fewer than two comparable points remain.
    """
    mask = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[mask], y[mask]

    if x.numel() < 2:
        return float("nan")

    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = x_centered.norm() * y_centered.norm()

    if denom == 0:
        return float("nan")

    return (x_centered @ y_centered / denom).item()


def scatter_with_highlighted_experts(
    x,
    y,
    x_label,
    y_label,
    title,
    save_path,
    top_expert_mask,
    top_label="Top-8 most frequent",
    other_label="Other experts",
    figsize=(9, 7),
    dpi=200,
    annotate=True,
):
    """Scatter `y` vs `x` for each expert, highlighting a subset (e.g. the
    most frequently selected experts) in a different color, with each point
    annotated by its expert index."""

    other_mask = ~top_expert_mask
    num_experts = len(x)

    plt.figure(figsize=figsize)

    plt.scatter(
        x[other_mask].numpy(),
        y[other_mask].numpy(),
        s=70,
        alpha=0.7,
        color="blue",
        label=other_label,
    )

    plt.scatter(
        x[top_expert_mask].numpy(),
        y[top_expert_mask].numpy(),
        s=110,
        alpha=0.9,
        color="red",
        label=top_label,
    )

    if annotate:
        for expert_idx in range(num_experts):
            if not (x[expert_idx].isfinite() and y[expert_idx].isfinite()):
                continue
            plt.annotate(
                str(expert_idx),
                (x[expert_idx].item(), y[expert_idx].item()),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
            )

    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.title(title, fontsize=13)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    print(f"Saved: {save_path}")
    return save_path


def line_plot_across_layers(
    layers,
    series,
    ylabel,
    title,
    save_path,
    markers=("o", "s", "^", "D", "v", "P"),
    figsize=(12, 7),
    dpi=250,
):
    """Plot several metric series (one line per label) across layer indices.

    `series` is a dict mapping a legend label to a list of values, one per
    entry in `layers`.
    """
    plt.figure(figsize=figsize)

    for (label, values), marker in zip(series.items(), markers):
        is_primary = marker == "o"
        plt.plot(
            layers,
            values,
            marker=marker,
            linewidth=2.5 if is_primary else 2,
            markersize=7 if is_primary else 6,
            label=label,
        )

    plt.axhline(0, linestyle="--", linewidth=1, alpha=0.6)
    plt.xlabel("Layer", fontsize=13)
    plt.ylabel(ylabel, fontsize=13)
    plt.title(title, fontsize=15, fontweight="bold")
    plt.xticks(layers)
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=10)
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()

    print(f"✅ Saved: {save_path}")
    return save_path


from matplotlib.colors import LinearSegmentedColormap


import seaborn as sns

import numpy as np

# Diverging colormap: blue (negative) -> white (zero) -> orange (positive).
# Built manually since no standard Matplotlib/Seaborn map uses this pairing.
ORANGE_WHITE_BLUE = LinearSegmentedColormap.from_list(
    "orange_white_blue",
    ["#2166AC", "#F7F7F7", "#E66101"],  # blue, white, orange
    N=256,
)


def plot_pairwise_cosine_heatmaps(
    cosine_scores,
    layer_idx,
    save_dir,
    title_prefix="Expert Pairwise Cosine Similarity",
    cmap=ORANGE_WHITE_BLUE,
    vmin=-0.15,
    vmax=+0.15,
    robust_percentile=98,
    max_ticks=20,
    annot_threshold=15,
    save_pdf=True,
):
    """
    Plot heatmaps of pairwise cosine similarity for selected,
    unselected, and mixed expert pairs, styled for inclusion in a
    NeurIPS-style paper (serif fonts, orange/white/blue diverging
    colormap, vector PDF output alongside a high-res PNG).

    Parameters
    ----------
    cosine_scores : dict
        Dictionary containing:
            - "selected"
            - "unselected"
            - "mixed"

        Each value should be a 2D tensor/array containing pairwise
        cosine similarities.

    layer_idx : int
        MoE layer index.

    save_dir : Path or str
        Directory where heatmaps will be saved.

    title_prefix : str
        Prefix used in plot titles.

    cmap : str or Colormap
        Colormap used for the heatmap. Defaults to a custom diverging
        map: orange for positive similarity, white at 0, blue for
        negative similarity.

    vmin, vmax : float, optional
        Fixed color scale limits. If left as None (default), the scale
        is set automatically per group from the data itself (see
        `robust_percentile`), which uses the full colormap range even
        when similarities are concentrated near 0. Pass e.g. -1.0/1.0
        to force the traditional fixed cosine range instead.

    robust_percentile : float
        When vmin/vmax are None, the color range is set to
        [-p, p] where p is this percentile of the off-diagonal absolute
        values, so a few outliers don't compress the color range that
        most cells actually use. Use 100 for the true min/max.

    max_ticks : int
        Max number of tick labels shown per axis before thinning them
        out, so large expert counts don't produce unreadable, overlapping
        ticks.

    annot_threshold : int
        If the matrix side length is <= this value, cell values are
        annotated directly on the heatmap.

    save_pdf : bool
        If True, also save a vector PDF (in addition to the PNG), which
        renders crisply at any size when embedded in a LaTeX paper.
    """

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    group_titles = {
        "selected": "Selected Experts",
        "unselected": "Unselected Experts",
        "mixed": "Mixed Expert Pairs",
    }

    # Publication-style rc settings: serif fonts (matches NeurIPS/LaTeX
    # body text), modest sizes, no chart junk.
    rc = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": "0.3",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
    }

    for group, scores in cosine_scores.items():
        # Convert torch tensor -> numpy
        if torch is not None and torch.is_tensor(scores):
            scores = scores.detach().cpu().numpy()
        scores = np.asarray(scores, dtype=float)
        n = scores.shape[0]

        # Auto-scale the color range to the data unless the caller fixed
        # it, so near-zero clustered values actually use the full
        # colormap instead of collapsing to one shade.
        off_diag = scores[~np.eye(n, dtype=bool)] if n > 1 else scores.ravel()
        if vmin is None or vmax is None:
            span = np.nanpercentile(np.abs(off_diag), robust_percentile)
            span = max(span, 1e-3)  # avoid a degenerate zero-width scale
            group_vmin = -span if vmin is None else vmin
            group_vmax = span if vmax is None else vmax
        else:
            group_vmin, group_vmax = vmin, vmax

        # Thin out tick labels for large matrices so they stay legible.
        step = max(1, n // max_ticks)
        ticks = np.arange(0, n, step)

        with plt.rc_context(rc):
            fig, ax = plt.subplots(figsize=(6.2, 5.2))

            sns.heatmap(
                scores,
                ax=ax,
                cmap=cmap,
                vmin=group_vmin,
                vmax=group_vmax,
                center=0,
                square=True,
                annot=n <= annot_threshold,
                fmt=".2f",
                annot_kws={"size": 7},
                linewidths=0.3 if n <= annot_threshold else 0,
                linecolor="white",
                cbar_kws={"label": "Cosine similarity", "shrink": 0.85},
            )

            ax.set_xticks(ticks + 0.5)
            ax.set_xticklabels(ticks, rotation=90, fontsize=8)
            ax.set_yticks(ticks + 0.5)
            ax.set_yticklabels(ticks, rotation=0, fontsize=8)

            mean_val = np.nanmean(off_diag) if n > 1 else np.nan
            ax.set_title(
                f"{title_prefix}\n"
                f"Layer {layer_idx} — {group_titles.get(group, group)} "
                f"(mean = {mean_val:.3f}, scale = ±{group_vmax:.2f})",
                pad=10,
            )

            ax.set_xlabel("Expert index")
            ax.set_ylabel("Expert index")

            fig.tight_layout()

            stem = f"pairwise_cosine_{group}_heatmap_layer_{layer_idx}"
            png_path = save_dir / f"{stem}.png"
            fig.savefig(png_path, dpi=300, bbox_inches="tight")

            if save_pdf:
                pdf_path = save_dir / f"{stem}.pdf"
                fig.savefig(pdf_path, bbox_inches="tight")

            plt.close(fig)

        print(f"Saved cosine similarity heatmap: {png_path}")


def analyze_layer(
    layer_idx, dirs, num_experts_per_token, explainability_ranks, top_k=8
):
    """Run the full REAP + explainability analysis for one MoE layer:

      1. REAP saliency vs frequency / routing score / expert norm / combined.
      2. Explainability vs activation norms and vs each other, per rank.
      3. Correlations (frequency, routing) between REAP/explainability
         signals, for the cross-layer trend plots.

    Returns {"frequency": {signal: value}, "routing": {signal: value}} for
    this layer (rank-16 explainability only, matching the cross-layer plots).
    """

    plots_dir = dirs["plots"]

    # ---- 1. Load REAP statistics + gate logits -------------------------
    reap_scores, reap_norms = load_reap_statistics(dirs["reap_statistics"], layer_idx)

    gate_logits = load_gate_logits(dirs["gate_logits"], layer_idx)

    num_experts = gate_logits.shape[-1]

    expert_norms = compute_expert_norms(reap_norms)

    normalized_norm = normalize(expert_norms)

    routing_score = compute_routing_score(gate_logits)

    normalized_routing_score = normalize(routing_score)

    selection_frequency = compute_selection_frequency(
        gate_logits, num_experts_per_token, num_experts
    )
    normalized_frequency = normalize(selection_frequency)

    top_expert_mask, top_experts = top_k_expert_mask(
        selection_frequency, num_experts, k=top_k
    )
    print(
        f"Layer {layer_idx} | Top-{len(top_experts)} frequent experts: {top_experts.tolist()}"
    )

    # ---- 2. REAP vs conventional-importance signals ---------------------
    reap_plot_specs = [
        (
            normalized_frequency,
            "Normalized Selection Frequency",
            f"reap_vs_normalized_frequency_layer_{layer_idx}.png",
            f"Layer {layer_idx}: Selection Frequency vs REAP Saliency",
        ),
        (
            normalized_routing_score,
            "Normalized Average Routing Score",
            f"reap_vs_routing_score_layer_{layer_idx}.png",
            f"Layer {layer_idx}: Routing Score vs REAP Saliency",
        ),
        (
            normalized_norm,
            "Normalized Mean Expert Output Norm",
            f"reap_vs_normalized_norm_layer_{layer_idx}.png",
            f"Layer {layer_idx}: Expert Norm vs REAP Saliency",
        ),
    ]

    for x, x_label, filename, title in reap_plot_specs:
        
        scatter_with_highlighted_experts(
            x=x,
            y=reap_scores,
            x_label=x_label,
            y_label="REAP Saliency",
            title=title,
            save_path=plots_dir / filename,
            top_expert_mask=top_expert_mask,
            top_label=f"Top-{len(top_experts)} most frequent",
        )

    conventional_importance = combined_conventional_importance(
        normalized_frequency, normalized_routing_score, normalized_norm
    )

    scatter_with_highlighted_experts(
        x=conventional_importance,
        y=reap_scores,
        x_label="Combined Conventional Importance\n(Frequency + Routing + Norm)",
        y_label="REAP Saliency",
        title=f"Layer {layer_idx}: Conventional Importance vs REAP Saliency",
        save_path=plots_dir
        / f"reap_vs_combined_conventional_importance_layer_{layer_idx}.png",
        top_expert_mask=top_expert_mask,
        top_label=f"Top-{len(top_experts)} most frequent",
    )

    cosine_scores, missing_cosine = load_pairwise_cosine_scores(
        dirs["cosine_statistics"],
        layer_idx,
    )

    if missing_cosine:
        print(
            f"⚠️ Pairwise cosine scores not found for layer {layer_idx}:\n"
            + "\n".join(f"   {p}" for p in missing_cosine)
        )
    else:
        plot_pairwise_cosine_heatmaps(
            cosine_scores=cosine_scores,
            layer_idx=layer_idx,
            save_dir=plots_dir,
        )

    # ---- 3. Explainability plots, per rank -------------------------------
    layer_correlations = {"frequency": {}, "routing": {}}

    for rank in explainability_ranks:
        print(f"Loading explainability scores for layer {layer_idx}, rank {rank}")

        explainability, missing_e = load_explainability_scores(
            dirs["final_subspace_explanation_statistics"], layer_idx, rank
        )
        norms, missing_n = load_expert_norms(dirs["experts_activations"], layer_idx)

        if missing_e or missing_n:
            print(
                f"⚠️ Explainability scores not found for layer {layer_idx}, rank {rank}:\n"
                + "\n".join(f"   {p}" for p in [*(missing_e or []), *(missing_n or [])])
            )
            continue

        _validate_shapes(explainability, norms, num_experts)


        average_routing_score = normalized_routing_score.mean().item()


        _plot_explainability_vs_norms_and_baselines(
            layer_idx, rank, explainability, norms, normalized_routing_score, top_expert_mask, plots_dir
        )

        # Rank-16 explainability feeds the cross-layer correlation trend plots.
        if rank == 16:
            for signal in ("selected", "unselected", "all"):
                layer_correlations["frequency"][signal] = pearson_correlation(
                    normalized_frequency, explainability[signal]
                )
                layer_correlations["routing"][signal] = pearson_correlation(
                    normalized_routing_score, explainability[signal]
                )

    layer_correlations["frequency"]["reap"] = pearson_correlation(
        normalized_frequency, reap_scores
    )
    layer_correlations["routing"]["reap"] = pearson_correlation(
        normalized_routing_score, reap_scores
    )

    print(f"✅ Finished layer {layer_idx}")
    return layer_correlations


def _validate_shapes(explainability, norms, num_experts):
    all_scores = {
        "selected": explainability["selected"],
        "weighted_selected": explainability["weighted_selected"],
        "unselected": explainability["unselected"],
        "all": explainability["all"],
        "selected_norms": norms["selected"],
        "unselected_norms": norms["unselected"],
        "all_norms": norms["all"],
    }
    for name, scores in all_scores.items():
        assert scores.ndim == 1, (
            f"{name} must have shape [num_experts], got {scores.shape}"
        )
        assert len(scores) == num_experts, (
            f"Expert count mismatch for {name}: "
            f"num_experts={num_experts}, {name}={len(scores)}"
        )













def _plot_explainability_vs_norms_and_baselines(
    layer_idx, rank, explainability, norms, normalized_routing_score, top_expert_mask, plots_dir
):

    print(normalized_routing_score.shape);
    
    plot_specs = {
        "selected_norms_vs_selected_explainability": (
            norms["selected"],
            explainability["selected"],
            "Selected-token norms",
            "Selected-token explainability",
        ),


        "selected_norms_vs_routed_selected_explainability": (
            norms["selected"],
            explainability["selected"] * normalized_routing_score,
            "Selected-token norms",
            "Selected-token routed explainability",
        ),
        "unselected_norms_vs_unselected_explainability": (
            norms["unselected"],
            explainability["unselected"],
            "Unselected-token norms",
            "Unselected-token explainability",
        ),
        "all_norms_vs_all_explainability": (
            norms["all"],
            explainability["all"],
            "All-token norms",
            "All-token explainability",
        ),
        "weighted_selected_explainability_vs_selected_explainability": (
            explainability["weighted_selected"],
            explainability["selected"],
            "Weighted selected-token explainability",
            "Selected-token explainability",
        ),
    }

    for plot_name, (x_scores, y_scores, x_label, y_label) in plot_specs.items():
        scatter_with_highlighted_experts(
            x=x_scores,
            y=y_scores,
            x_label=x_label,
            y_label=y_label,
            title=f"Layer {layer_idx} (rank {rank}): {y_label} vs {x_label}",
            save_path=plots_dir / f"{plot_name}_layer_{layer_idx}_rank{rank}.png",
            top_expert_mask=top_expert_mask,
            top_label="Top-8 most frequent",
            dpi=200,
        )
        print(f"✅ {plot_name.replace('_', ' ').capitalize()} plot saved.")


LABELS = {
    "reap": "REAP",
    "selected": "Selected explainability (rank 16)",
    "unselected": "Unselected explainability (rank 16)",
    "all": "All-token explainability (rank 16)",
}

PLOT_SPECS = [
    (
        "frequency",
        "frequency_correlation_REAP_vs_explainability_across_layers_rank16.png",
        "Frequency Correlation Across Layers: REAP vs Explainability",
    ),
    (
        "routing",
        "routing_correlation_REAP_vs_explainability_across_layers_rank16.png",
        "Routing Correlation Across Layers: REAP vs Explainability",
    ),
]


def plot_correlation_trends(layers, correlations, plots_dir):
    """`correlations` is {"frequency": {signal: [value_per_layer, ...]},
    "routing": {...}}, as aggregated across layers by `main.run_visualizations`.
    """
    for metric, filename, title in PLOT_SPECS:
        series = {
            LABELS[signal]: values
            for signal, values in correlations[metric].items()
            if values
        }

        line_plot_across_layers(
            layers=layers,
            series=series,
            ylabel="Pearson correlation",
            title=title,
            save_path=plots_dir / filename,
        )
        print(f"✅ Saved {metric} correlation comparison.")


def run_visualizations(
    plot_layers,
    subspace_explainability_dirs,
    num_experts_per_token,
    explainability_ranks,
    top_k=8,
):
    correlations = {
        "frequency": {"reap": [], "selected": [], "unselected": [], "all": []},
        "routing": {"reap": [], "selected": [], "unselected": [], "all": []},
    }

    for layer_idx in plot_layers:
        layer_result = analyze_layer(
            layer_idx=layer_idx,
            dirs=subspace_explainability_dirs,
            num_experts_per_token=num_experts_per_token,
            explainability_ranks=explainability_ranks,
            top_k=top_k,
        )

        for metric in ("frequency", "routing"):
            for signal, value in layer_result[metric].items():
                correlations[metric].setdefault(signal, []).append(value)

    plot_correlation_trends(
        layers=list(range(len(list(plot_layers)))),
        correlations=correlations,
        plots_dir=subspace_explainability_dirs["plots"],
    )

    print(
        "\n"
        + "=" * 70
        + "\n✅ Finished generating all routing/explainability plots.\n"
        + "=" * 70
    )
