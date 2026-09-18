import json

from src.reap_rank_sweep.analysis import run_analysis


def test_analysis_emits_required_artifacts(tmp_path):
    layers = []
    for layer in range(2):
        experts = []
        for expert in range(32):
            gate = 0.1 + expert / 100
            norm = 1.0 + (31 - expert) / 20
            covariance_signal = ((expert % 5) - 2) * 0.01
            experts.append(
                {
                    "expert": expert,
                    "n_j": 100 + expert * 3 + layer,
                    "p_j": (100 + expert * 3 + layer) / 10_000,
                    "mean_gate": gate,
                    "mean_norm": norm,
                    "reap_score": gate * norm + covariance_signal,
                }
            )
        layers.append({"layer": layer, "experts": experts})
    payload = {
        "num_layers": 2,
        "num_experts": 32,
        "top_k": 4,
        "total_tokens_by_layer": [10_000, 10_000],
        "layers": layers,
    }
    source = tmp_path / "statistics.json"
    source.write_text(json.dumps(payload))
    output = tmp_path / "analysis"
    report = run_analysis(source, output)

    assert "experts across all layers" in report["headline"]
    for name in (
        "per_expert_statistics_and_ranks.csv",
        "rank_correlations.csv",
        "boundary_flips.json",
        "disagreeing_experts.json",
        "threshold_summary.json",
        "prediction_tests.json",
        "analysis_summary.json",
    ):
        assert (output / name).exists()
