from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "experiment-one"
MODELS = {
    "instruction_tuned": ("OLMoE-1B-7B-0924-Instruct", RESULTS / "primary"),
    "base": ("OLMoE-1B-7B-0924", RESULTS / "base"),
}


def rank_desc(values: list[float]) -> list[int]:
    order = sorted(range(len(values)), key=lambda index: (-values[index], index))
    ranks = [0] * len(values)
    for rank, index in enumerate(order, 1):
        ranks[index] = rank
    return ranks


def kendall_tau(left: list[int], right: list[int]) -> float:
    concordant = 0
    discordant = 0
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            product = (left[i] - left[j]) * (right[i] - right[j])
            concordant += product > 0
            discordant += product < 0
    return (concordant - discordant) / (concordant + discordant)


def checkpoint_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text())
    deltas: list[int] = []
    layer_taus: list[float] = []
    reap_ranks: list[int] = []
    product_ranks: list[int] = []
    for layer in payload["layers"]:
        experts = layer["experts"]
        ranks_a = rank_desc([expert["reap_score"] for expert in experts])
        ranks_b = rank_desc(
            [expert["mean_gate"] * expert["mean_norm"] for expert in experts]
        )
        deltas.extend(abs(a - b) for a, b in zip(ranks_a, ranks_b))
        layer_taus.append(kendall_tau(ranks_a, ranks_b))
        reap_ranks.extend(ranks_a)
        product_ranks.extend(ranks_b)
    tokens = int(path.stem.split("_")[1])
    return {
        "tokens": tokens,
        "mean_layer_kendall_tau": sum(layer_taus) / len(layer_taus),
        "pooled_within_layer_kendall_tau": kendall_tau(reap_ranks, product_ranks),
        "at_least_7_rank_places_percent": 100 * sum(x >= 7 for x in deltas) / len(deltas),
        "at_least_16_rank_places_percent": 100 * sum(x >= 16 for x in deltas) / len(deltas),
    }


def boundary_aggregate(path: Path) -> dict:
    rows = json.loads(path.read_text())
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["keep"], row["ranking_b"])].append(row)
    output = {}
    for (keep, ranking), members in grouped.items():
        key = f"r{keep}_{ranking}"
        output[key] = {
            "mean_jaccard": sum(row["jaccard"] for row in members) / len(members),
            "layers_with_any_flip": sum(row["disagreement_count"] > 0 for row in members),
            "total_membership_disagreements": sum(
                row["disagreement_count"] for row in members
            ),
            "one_sided_expert_swaps": sum(
                len(row["kept_only_by_reap"]) for row in members
            ),
        }
    return output


def read_tau(path: Path, ranking: str) -> float:
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["layer"] == "pooled_within_layer_ranks" and row["ranking_b"] == ranking:
                return float(row["kendall_tau"])
    raise ValueError(f"missing pooled tau for {ranking}")


def model_summary(label: str, path: Path) -> dict:
    analysis = json.loads((path / "analysis" / "analysis_summary.json").read_text())
    metrics = json.loads((path / "run_metrics.json").read_text())
    prediction = analysis["prediction_tests"]
    checkpoints = [
        checkpoint_metrics(path / "checkpoints" / f"c4_{tokens}_tokens.json")
        for tokens in (83_968, 819_200, 2_097_152)
    ]
    return {
        "model": label,
        "tokens": 2_097_152,
        "elapsed_seconds": metrics["elapsed_seconds"],
        "tokens_per_second": metrics["tokens_per_second"],
        "max_gpu_gib": metrics["max_gpu_gib"],
        "headline": analysis["headline"],
        "kendall_tau": {
            "marginal_product": read_tau(
                path / "analysis" / "rank_correlations.csv", "marginal_product"
            ),
            "average_marginals": read_tau(
                path / "analysis" / "rank_correlations.csv", "average_marginals"
            ),
        },
        "thresholds": analysis["thresholds"],
        "boundary": boundary_aggregate(path / "analysis" / "boundary_flips.json"),
        "predictions": prediction,
        "illustrative_experts": analysis["illustrative_experts"][:2],
        "convergence": checkpoints,
    }


def render_report(summary: dict) -> str:
    tuned = summary["models"]["instruction_tuned"]
    base = summary["models"]["base"]

    def row(model: dict) -> str:
        product = model["thresholds"]["marginal_product"]
        return (
            f"| {model['model']} | {model['kendall_tau']['marginal_product']:.3f} | "
            f"{model['kendall_tau']['average_marginals']:.3f} | "
            f"{product['10_percent']['percent']:.2f}% | "
            f"{product['25_percent']['percent']:.2f}% | "
            f"{model['boundary']['r24_marginal_product']['mean_jaccard']:.3f} | "
            f"{model['boundary']['r16_marginal_product']['mean_jaccard']:.3f} |"
        )

    lines = [
        "# Experiment One — full-sweep REAP vs. marginal rankings",
        "",
        "## Headline",
        "",
        f"- Instruction-tuned: {tuned['headline']}",
        f"- Base: {base['headline']}",
        "",
        "The full-scale result supports the existence of REAP/marginal disagreement, but "
        "shows that large product-rank reversals are rare. Smaller differences and pruning-boundary "
        "flips remain measurable. The robustness ranking that averages gate, norm, and frequency "
        "is substantially less aligned with REAP than the covariance-free marginal product.",
        "",
        "## Cross-model summary",
        "",
        "| Model | Product τ | Average-marginals τ | ≥7 places | ≥16 places | r24 Jaccard | r16 Jaccard |",
        "|---|---:|---:|---:|---:|---:|---:|",
        row(tuned),
        row(base),
        "",
        "All τ values are pooled Kendall correlations over within-layer ranks. Boundary Jaccards "
        "are means across the 16 MoE layers.",
        "",
        "## Prediction tests",
        "",
    ]
    for model in (tuned, base):
        lines.append(f"### {model['model']}")
        lines.append("")
        for test in model["predictions"]:
            margin = test["prediction_1_margin"]
            adjusted = test["prediction_2_adjusted_glm"]
            lines.append(
                f"- r{test['keep']}: cutoff proximity is strongly associated with flips "
                f"(one-sided Mann–Whitney p={margin['p_value_one_sided']:.2e}, "
                f"Cliff's δ={margin['cliffs_delta_disagree_vs_agree']:.3f}). "
                f"After controlling for margin and layer, lower selection count has odds ratio "
                f"{adjusted['log_n_odds_ratio']:.3f} but is not significant "
                f"(p={adjusted['log_n_p_value']:.3f})."
            )
        lines.append("")
    lines += [
        "Prediction 1 is supported in both models: disagreement is concentrated near the pruning "
        "cutoff. Prediction 2 is not statistically supported at this calibration size; its adjusted "
        "direction is negative in three of four model/boundary tests and slightly positive for the "
        "base model at r16.",
        "",
        "## Calibration-scale convergence",
        "",
        "| Model | Tokens | Product τ | ≥7 places | ≥16 places |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in (tuned, base):
        for checkpoint in model["convergence"]:
            lines.append(
                f"| {model['model']} | {checkpoint['tokens']:,} | "
                f"{checkpoint['mean_layer_kendall_tau']:.3f} | "
                f"{checkpoint['at_least_7_rank_places_percent']:.2f}% | "
                f"{checkpoint['at_least_16_rank_places_percent']:.2f}% |"
            )
    lines += [
        "",
        "The ~84k point is a prefix of the exact same C4 stream, not a reconstruction of the "
        "unavailable historical 84-segment run. This isolates calibration-size convergence while "
        "keeping model, corpus, ordering, and seed fixed.",
        "",
        "## Illustrative experts",
        "",
    ]
    for model in (tuned, base):
        lines.append(f"### {model['model']}")
        lines.append("")
        for expert in model["illustrative_experts"]:
            lines.append(
                f"- Layer {expert['layer']}, expert {expert['expert']}: REAP rank "
                f"{expert['rank_reap']:.0f} vs product rank "
                f"{expert['rank_marginal_product']:.0f} (Δ={expert['rank_delta_product']:.0f}); "
                f"n={expert['n_j']:,}, mean gate={expert['mean_gate']:.4f}, "
                f"mean norm={expert['mean_norm']:.4f}, REAP={expert['reap_score']:.4f}, "
                f"product={expert['marginal_product']:.4f}."
            )
        lines.append("")
    lines += [
        "## Comparison with the original anecdote",
        "",
        "The qualitative effect survives, but the full sweep weakens any implication that large "
        "REAP-versus-product reversals are common: only 0.49%–0.78% of layer-experts move by at "
        "least 16 places at full scale. The stronger and reproducible finding is boundary-local: "
        "membership flips cluster sharply near r24/r16 cutoffs. The original Expert-32/Expert-5 "
        "pair cannot be audited directly because its raw 84-segment observations were unavailable; "
        "the examples above are selected systematically from the completed sweep.",
        "",
        "## Reproducibility",
        "",
        "Both models used 1,024 packed C4 sequences × 2,048 tokens (2,097,152 tokens), seed 42, "
        "BF16 inference on a Modal L40S. Raw routed observations and SHA-256 chunk manifests remain "
        "in the `experiment-one-results` Modal volume; compact per-expert data and analyses are "
        "checked into this result directory.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    summary = {
        "experiment": "normal experiment one",
        "status": "complete",
        "models": {
            key: model_summary(label, path) for key, (label, path) in MODELS.items()
        },
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS / "REPORT.md").write_text(render_report(summary))
    artifacts = []
    for path in sorted(RESULTS.rglob("*")):
        if not path.is_file() or path.name == "MANIFEST.json":
            continue
        artifacts.append(
            {
                "path": str(path.relative_to(RESULTS)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "format_version": 1,
        "root": "results/experiment-one",
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    (RESULTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
