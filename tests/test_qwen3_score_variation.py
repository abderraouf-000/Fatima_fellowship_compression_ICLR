import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.qwen3_score_variation.scoring import (
    SCORE_KEYS,
    Qwen3ScoreCollector,
    clear_router_masks,
    instrument_qwen3_moe,
    pruning_set_overlap,
    pruning_sets,
    score_variation,
    set_router_masks,
)


class FakeExperts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_experts = 3
        self.gate_up_proj = nn.Parameter(torch.randn(3, 4, 3))
        self.down_proj = nn.Parameter(torch.randn(3, 3, 2))
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        for token in range(hidden_states.shape[0]):
            for top_k_position in range(top_k_index.shape[1]):
                expert = int(top_k_index[token, top_k_position])
                gate, up = F.linear(
                    hidden_states[token : token + 1], self.gate_up_proj[expert]
                ).chunk(2, dim=-1)
                expert_output = F.linear(
                    F.silu(gate) * up, self.down_proj[expert]
                )
                final[token] += expert_output[0] * top_k_weights[token, top_k_position]
        return final


class FakeRouter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_dim = 3
        self.top_k = 2
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.eye(3))

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        probabilities = F.softmax(logits, dtype=torch.float, dim=-1)
        weights, indices = torch.topk(probabilities, self.top_k, dim=-1)
        weights /= weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(logits.dtype), indices


class FakeLegacyMoe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_experts = 3
        self.top_k = 2
        self.norm_topk_prob = True
        self.gate = nn.Linear(3, 3, bias=False)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(3, 2), nn.SiLU(), nn.Linear(2, 3)) for _ in range(3)]
        )

    def forward(self, hidden_states):
        batch, sequence, hidden = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden)
        logits = self.gate(flat)
        weights = F.softmax(logits, dim=1, dtype=torch.float)
        weights, selected = torch.topk(weights, self.top_k, dim=-1)
        weights /= weights.sum(dim=-1, keepdim=True)
        weights = weights.to(flat.dtype)
        final = torch.zeros_like(flat)
        for token in range(flat.shape[0]):
            for position in range(self.top_k):
                expert = int(selected[token, position])
                final[token] += self.experts[expert](flat[token]) * weights[token, position]
        return final.reshape(batch, sequence, hidden), logits


def fake_model(experts=None, router=None):
    mlp = types.SimpleNamespace(
        experts=experts or FakeExperts(), gate=router or FakeRouter()
    )
    layer = types.SimpleNamespace(mlp=mlp)
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=[layer]))


def test_hand_computed_score_family():
    collector = Qwen3ScoreCollector(num_layers=1, num_experts=2)
    weights = torch.tensor([0.5])
    expert_output = torch.tensor([[2.0, 0.0]])
    final = torch.tensor([[1.0, 1.0]])
    collector.add_tokens(0, 1)
    collector.add_expert(0, 0, weights, expert_output, final)
    collector.add_expert(
        0,
        1,
        torch.tensor([1.0]),
        torch.tensor([[0.0, 1.0]]),
        final,
    )
    experts = collector.payload()["layers"][0]["experts"]

    first = experts[0]
    assert first["reap"] == 1.0
    assert first["contribution_energy"] == 1.0
    assert math.isclose(first["coverage_only"], 0.5, rel_tol=1e-6)
    assert first["replaceability_only"] == 1.0
    assert math.isclose(first["coverage_replaceability"], 0.5, rel_tol=1e-6)
    assert math.isclose(
        first["additive_coverage_replaceability"], 0.75, rel_tol=1e-6
    )
    assert first["signed_marginal_energy"] == 1.0


def test_raw_collector_state_resumes_without_changing_scores():
    collector = Qwen3ScoreCollector(num_layers=1, num_experts=2)
    collector.add_tokens(0, 1)
    collector.add_expert(
        0,
        0,
        torch.tensor([0.5]),
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[1.0, 1.0]]),
    )
    state = collector.state_dict()
    resumed = Qwen3ScoreCollector(num_layers=1, num_experts=2)
    resumed.load_state_dict(state, torch.device("cpu"))
    assert resumed.payload() == collector.payload()

    resumed.add_tokens(0, 1)
    resumed.add_expert(
        0,
        1,
        torch.tensor([1.0]),
        torch.tensor([[0.0, 1.0]]),
        torch.tensor([[1.0, 1.0]]),
    )
    assert resumed.total_tokens_by_layer == [2]


def test_instrumentation_preserves_expert_output():
    torch.manual_seed(7)
    experts = FakeExperts()
    model = fake_model(experts=experts)
    hidden = torch.randn(5, 3)
    indices = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 1], [1, 0]])
    weights = torch.softmax(torch.randn(5, 2), dim=-1)
    expected = experts(hidden, indices, weights)

    collector = Qwen3ScoreCollector(1, 3)
    instrumentation = instrument_qwen3_moe(model, collector)
    actual = experts(hidden, indices, weights)
    instrumentation.restore()

    torch.testing.assert_close(actual, expected)
    payload = collector.payload()
    assert sum(row["n_j"] for row in payload["layers"][0]["experts"]) == 10
    assert collector.total_tokens_by_layer == [5]


def test_legacy_transformers_moe_block_preserves_output():
    torch.manual_seed(11)
    moe = FakeLegacyMoe()
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=moe)])
    )
    hidden = torch.randn(2, 4, 3)
    expected_output, expected_logits = moe(hidden)
    collector = Qwen3ScoreCollector(1, 3)

    instrumentation = instrument_qwen3_moe(model, collector)
    actual_output, actual_logits = moe(hidden)
    instrumentation.restore()

    torch.testing.assert_close(actual_output, expected_output)
    torch.testing.assert_close(actual_logits, expected_logits)
    assert collector.total_tokens_by_layer == [8]


def test_router_mask_excludes_dropped_expert_and_restores():
    router = FakeRouter()
    model = fake_model(router=router)
    hidden = torch.tensor([[10.0, 9.0, 8.0]])
    original_forward = router.forward

    set_router_masks(model, {"0": [0]})
    _, weights, indices = router(hidden)
    assert 0 not in indices.tolist()[0]
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1))

    clear_router_masks(model)
    assert not hasattr(router, "_score_variation_dropped_experts")
    _, _, restored_indices = router(hidden)
    assert restored_indices.tolist()[0][0] == 0
    assert router.forward.__func__ == original_forward.__func__


def test_linear_router_mask_used_by_transformers_457():
    moe = FakeLegacyMoe()
    with torch.no_grad():
        moe.gate.weight.copy_(torch.eye(3))
    model = types.SimpleNamespace(
        model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=moe)])
    )
    hidden = torch.tensor([[[10.0, 9.0, 8.0]]])
    set_router_masks(model, {"0": [0]})
    _, logits = moe(hidden)
    assert logits[0, 0] == torch.finfo(logits.dtype).min
    clear_router_masks(model)
    _, restored_logits = moe(hidden)
    assert restored_logits[0, 0] == 10.0


def test_variation_pruning_sets_and_overlap_are_complete():
    collector = Qwen3ScoreCollector(1, 4)
    final = torch.tensor([[1.0, 1.0]])
    collector.add_tokens(0, 4)
    for expert in range(4):
        collector.add_expert(
            0,
            expert,
            torch.tensor([1.0]),
            torch.tensor([[float(expert + 1), 0.5]]),
            final,
        )
    payload = collector.payload()
    variation = score_variation(payload)
    assert len(variation["dispersion"]) == len(SCORE_KEYS)
    assert len(variation["rank_correlations"]) == math.comb(len(SCORE_KEYS), 2)

    selected = pruning_sets(payload, 0.25)
    assert set(selected) == set(SCORE_KEYS) | {"least_frequency"}
    assert all(len(layer_sets["0"]) == 1 for layer_sets in selected.values())
    overlap = pruning_set_overlap(selected, 0.25)
    assert len(overlap) == math.comb(len(selected), 2)
