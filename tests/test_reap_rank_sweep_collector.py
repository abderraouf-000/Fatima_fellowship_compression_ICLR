from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.reap_rank_sweep.collector import (
    StreamingObservationCollector,
    instrument_olmoe_model,
)


class TinyExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 3
        self.gate_up_proj = nn.Parameter(torch.randn(3, 8, 4))
        self.down_proj = nn.Parameter(torch.randn(3, 4, 4))
        self.act_fn = torch.nn.functional.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=4).permute(2, 1, 0)
        for expert_idx in range(3):
            pos, token = torch.where(mask[expert_idx])
            gate, up = F.linear(
                hidden_states[token], self.gate_up_proj[expert_idx]
            ).chunk(2, dim=-1)
            output = F.linear(self.act_fn(gate) * up, self.down_proj[expert_idx])
            final.index_add_(0, token, output * top_k_weights[token, pos, None])
        return final


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = TinyExperts()


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = TinyBlock()


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=nn.ModuleList([TinyLayer()]))


def test_tensorized_instrumentation_preserves_output_and_collects(tmp_path):
    torch.manual_seed(7)
    model = TinyModel()
    hidden = torch.randn(5, 4)
    indices = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2], [1, 0]])
    model_weights = torch.tensor(
        [[0.4, 0.2], [0.3, 0.2], [0.5, 0.1], [0.2, 0.2], [0.6, 0.1]]
    )
    expected = model.model.layers[0].mlp.experts(hidden, indices, model_weights)
    collector = StreamingObservationCollector(tmp_path, 1, 3, 2, chunk_tokens=5)
    instrument_olmoe_model(model, collector)
    actual = model.model.layers[0].mlp.experts(hidden, indices, model_weights)
    torch.testing.assert_close(actual, expected)

    assert collector.total_tokens.tolist() == [5]
    assert collector.count.sum().item() == 10
    # REAP gates are top-k-renormalized even though stock OLMoE output uses
    # the model's original, unnormalized weights.
    assert torch.isclose(collector.gate_sum.sum(), torch.tensor(5.0, dtype=torch.float64))
    summary = collector.summary_payload()
    assert summary["layers"][0]["experts"][0]["n_j"] > 0
    assert collector.flush_if_ready() is not None


def test_online_reap_equals_materialized_selected_product(tmp_path):
    collector = StreamingObservationCollector(tmp_path, 1, 3, 2)
    ids = torch.tensor([[0, 1], [0, 2], [1, 2]])
    gates = torch.tensor([[0.75, 0.25], [0.60, 0.40], [0.55, 0.45]])
    norms = torch.tensor([[2.0, 8.0], [3.0, 5.0], [4.0, 7.0]])
    collector.add_layer_batch(0, ids, gates, norms)
    experts = collector.summary_payload()["layers"][0]["experts"]

    expected = {
        0: (0.75 * 2.0 + 0.60 * 3.0) / 2,
        1: (0.25 * 8.0 + 0.55 * 4.0) / 2,
        2: (0.40 * 5.0 + 0.45 * 7.0) / 2,
    }
    for expert in experts:
        assert abs(expert["reap_score"] - expected[expert["expert"]]) < 1e-6

