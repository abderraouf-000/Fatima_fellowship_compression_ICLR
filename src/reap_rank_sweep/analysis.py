from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, mannwhitneyu, rankdata


def _rank_desc(values: np.ndarray) -> np.ndarray:
    return rankdata(-values, method="average")


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if not len(x) or not len(y):
        return math.nan
    return float((np.greater.outer(x, y).sum() - np.less.outer(x, y).sum()) / (len(x) * len(y)))


def _safe_mannwhitney(x: pd.Series, y: pd.Series, alternative: str) -> tuple[float, float]:
    if len(x) == 0 or len(y) == 0:
        return math.nan, math.nan
    result = mannwhitneyu(x, y, alternative=alternative)
    return float(result.statistic), float(result.pvalue)


def load_statistics(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    rows = []
    total_by_layer = payload["total_tokens_by_layer"]
    for layer_entry in payload["layers"]:
        layer = layer_entry["layer"]
        for expert in layer_entry["experts"]:
            row = dict(expert)
            row["layer"] = layer
            row["total_tokens"] = total_by_layer[layer]
            rows.append(row)
    frame = pd.DataFrame(rows)
    if (frame["n_j"] <= 0).any():
        missing = frame.loc[frame["n_j"] <= 0, ["layer", "expert"]].to_dict("records")
        raise ValueError(f"experts with zero selected tokens: {missing}")
    return frame, payload


def add_rankings(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = []
    for _, layer in frame.groupby("layer", sort=True):
        layer = layer.copy()
        layer["marginal_product"] = layer["mean_gate"] * layer["mean_norm"]
        layer["rank_reap"] = _rank_desc(layer["reap_score"].to_numpy())
        layer["rank_marginal_product"] = _rank_desc(layer["marginal_product"].to_numpy())
        layer["rank_gate"] = _rank_desc(layer["mean_gate"].to_numpy())
        layer["rank_norm"] = _rank_desc(layer["mean_norm"].to_numpy())
        layer["rank_frequency"] = _rank_desc(layer["p_j"].to_numpy())
        layer["average_marginal_rank_raw"] = layer[
            ["rank_gate", "rank_norm", "rank_frequency"]
        ].mean(axis=1)
        layer["rank_average_marginals"] = rankdata(
            layer["average_marginal_rank_raw"].to_numpy(), method="average"
        )
        layer["rank_delta_product"] = (
            layer["rank_reap"] - layer["rank_marginal_product"]
        ).abs()
        layer["rank_delta_average"] = (
            layer["rank_reap"] - layer["rank_average_marginals"]
        ).abs()
        ranked.append(layer)
    return pd.concat(ranked, ignore_index=True)


def correlation_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for layer_idx, layer in frame.groupby("layer", sort=True):
        for name, column in (
            ("marginal_product", "rank_marginal_product"),
            ("average_marginals", "rank_average_marginals"),
        ):
            tau = kendalltau(layer["rank_reap"], layer[column])
            rows.append(
                {
                    "layer": int(layer_idx),
                    "ranking_b": name,
                    "kendall_tau": float(tau.statistic),
                    "p_value": float(tau.pvalue),
                }
            )
    for name, column in (
        ("marginal_product", "rank_marginal_product"),
        ("average_marginals", "rank_average_marginals"),
    ):
        tau = kendalltau(frame["rank_reap"], frame[column])
        rows.append(
            {
                "layer": "pooled_within_layer_ranks",
                "ranking_b": name,
                "kendall_tau": float(tau.statistic),
                "p_value": float(tau.pvalue),
            }
        )
    return pd.DataFrame(rows)


def boundary_analysis(frame: pd.DataFrame, keep_counts: tuple[int, ...]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    for layer_idx, layer in frame.groupby("layer", sort=True):
        for keep in keep_counts:
            set_a = set(layer.loc[layer["rank_reap"] <= keep, "expert"].astype(int))
            for name, column in (
                ("marginal_product", "rank_marginal_product"),
                ("average_marginals", "rank_average_marginals"),
            ):
                set_b = set(layer.loc[layer[column] <= keep, "expert"].astype(int))
                intersection = set_a & set_b
                union = set_a | set_b
                only_a = sorted(set_a - set_b)
                only_b = sorted(set_b - set_a)
                summaries.append(
                    {
                        "layer": int(layer_idx),
                        "keep": keep,
                        "ranking_b": name,
                        "jaccard": len(intersection) / len(union) if union else 1.0,
                        "overlap_count": len(intersection),
                        "disagreement_count": len(only_a) + len(only_b),
                        "kept_only_by_reap": only_a,
                        "kept_only_by_b": only_b,
                    }
                )
                for expert in sorted(set_a ^ set_b):
                    disagreements.append(
                        {
                            "layer": int(layer_idx),
                            "expert": expert,
                            "keep": keep,
                            "ranking_b": name,
                            "kept_by_reap": expert in set_a,
                            "kept_by_b": expert in set_b,
                        }
                    )
    return pd.DataFrame(summaries), disagreements


def threshold_summary(frame: pd.DataFrame) -> dict[str, Any]:
    num_experts = int(frame.groupby("layer").size().iloc[0])
    thresholds = {
        "10_percent": math.ceil(0.10 * num_experts),
        "25_percent": math.ceil(0.25 * num_experts),
    }
    output: dict[str, Any] = {"num_experts_per_layer": num_experts, "thresholds": thresholds}
    for name, column in (
        ("marginal_product", "rank_delta_product"),
        ("average_marginals", "rank_delta_average"),
    ):
        output[name] = {}
        for threshold_name, threshold in thresholds.items():
            mask = frame[column] >= threshold
            output[name][threshold_name] = {
                "rank_places": threshold,
                "count": int(mask.sum()),
                "total": int(len(mask)),
                "percent": float(100.0 * mask.mean()),
            }
        for quantile_name, fraction in (("decile", 0.10), ("quartile", 0.25)):
            width = math.ceil(fraction * num_experts)
            rank_b = "rank_marginal_product" if name == "marginal_product" else "rank_average_marginals"
            crossing = (
                ((frame["rank_reap"] <= width) & (frame[rank_b] > width))
                | ((frame[rank_b] <= width) & (frame["rank_reap"] > width))
                | ((frame["rank_reap"] > num_experts - width) & (frame[rank_b] <= num_experts - width))
                | ((frame[rank_b] > num_experts - width) & (frame["rank_reap"] <= num_experts - width))
            )
            output[name][f"top_or_bottom_{quantile_name}_crossing"] = {
                "count": int(crossing.sum()),
                "total": int(len(crossing)),
                "percent": float(100.0 * crossing.mean()),
            }
    return output


def prediction_tests(frame: pd.DataFrame, keep_counts: tuple[int, ...]) -> list[dict[str, Any]]:
    import statsmodels.formula.api as smf
    import statsmodels.api as sm

    results: list[dict[str, Any]] = []
    for keep in keep_counts:
        test = frame.copy()
        test["boundary_flip"] = (
            (test["rank_reap"] <= keep) != (test["rank_marginal_product"] <= keep)
        ).astype(int)
        test["rank_margin"] = (test["rank_reap"] - (keep + 0.5)).abs()
        reap_cutoffs = frame.groupby("layer")["reap_score"].transform(
            lambda x: np.sort(x.to_numpy())[-keep]
        )
        layer_ranges = frame.groupby("layer")["reap_score"].transform(
            lambda x: max(float(x.max() - x.min()), np.finfo(float).eps)
        )
        test["score_margin_normalized"] = (
            (test["reap_score"] - reap_cutoffs).abs() / layer_ranges
        )
        test["log_n"] = np.log1p(test["n_j"])

        disagree = test.loc[test["boundary_flip"] == 1]
        agree = test.loc[test["boundary_flip"] == 0]
        margin_u, margin_p = _safe_mannwhitney(
            disagree["score_margin_normalized"],
            agree["score_margin_normalized"],
            alternative="less",
        )
        count_u, count_p = _safe_mannwhitney(
            disagree["n_j"], agree["n_j"], alternative="less"
        )
        result: dict[str, Any] = {
            "keep": keep,
            "flip_count": int(test["boundary_flip"].sum()),
            "prediction_1_margin": {
                "disagree_mean": float(disagree["score_margin_normalized"].mean()),
                "agree_mean": float(agree["score_margin_normalized"].mean()),
                "mann_whitney_u": margin_u,
                "p_value_one_sided": margin_p,
                "cliffs_delta_disagree_vs_agree": _cliffs_delta(
                    disagree["score_margin_normalized"].to_numpy(),
                    agree["score_margin_normalized"].to_numpy(),
                ),
            },
            "prediction_2_counts_unadjusted": {
                "disagree_mean_n": float(disagree["n_j"].mean()),
                "agree_mean_n": float(agree["n_j"].mean()),
                "mann_whitney_u": count_u,
                "p_value_one_sided": count_p,
                "cliffs_delta_disagree_vs_agree": _cliffs_delta(
                    disagree["n_j"].to_numpy(), agree["n_j"].to_numpy()
                ),
            },
        }
        try:
            model = smf.glm(
                "boundary_flip ~ log_n + score_margin_normalized + C(layer)",
                data=test,
                family=sm.families.Binomial(),
            ).fit()
            result["prediction_2_adjusted_glm"] = {
                "log_n_coefficient": float(model.params["log_n"]),
                "log_n_odds_ratio": float(np.exp(model.params["log_n"])),
                "log_n_p_value": float(model.pvalues["log_n"]),
                "margin_coefficient": float(model.params["score_margin_normalized"]),
                "margin_p_value": float(model.pvalues["score_margin_normalized"]),
            }
        except Exception as exc:
            result["prediction_2_adjusted_glm"] = {"error": str(exc)}
        results.append(result)
    return results


def run_analysis(statistics_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, source = load_statistics(statistics_path)
    frame = add_rankings(frame)
    keep_counts = tuple(k for k in (24, 16) if k < source["num_experts"])

    correlations = correlation_table(frame)
    boundaries, disagreement_rows = boundary_analysis(frame, keep_counts)
    thresholds = threshold_summary(frame)
    predictions = prediction_tests(frame, keep_counts)

    frame.to_csv(output_dir / "per_expert_statistics_and_ranks.csv", index=False)
    correlations.to_csv(output_dir / "rank_correlations.csv", index=False)
    boundaries.to_json(output_dir / "boundary_flips.json", orient="records", indent=2)
    (output_dir / "disagreeing_experts.json").write_text(
        json.dumps(disagreement_rows, indent=2) + "\n"
    )
    (output_dir / "threshold_summary.json").write_text(
        json.dumps(thresholds, indent=2) + "\n"
    )
    (output_dir / "prediction_tests.json").write_text(
        json.dumps(predictions, indent=2) + "\n"
    )

    illustrative = (
        frame.sort_values(["rank_delta_product", "n_j"], ascending=[False, False])
        .head(4)[
            [
                "layer",
                "expert",
                "n_j",
                "mean_gate",
                "mean_norm",
                "reap_score",
                "marginal_product",
                "rank_reap",
                "rank_marginal_product",
                "rank_delta_product",
            ]
        ]
        .to_dict("records")
    )
    headline = thresholds["marginal_product"]["25_percent"]
    report = {
        "headline": (
            f"{headline['percent']:.2f}% of experts across all layers show "
            f"REAP-vs-marginal-product rank disagreement of at least "
            f"{headline['rank_places']} places."
        ),
        "thresholds": thresholds,
        "prediction_tests": predictions,
        "illustrative_experts": illustrative,
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("statistics_path")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    report = run_analysis(args.statistics_path, args.output_dir)
    print(report["headline"])


if __name__ == "__main__":
    main()
