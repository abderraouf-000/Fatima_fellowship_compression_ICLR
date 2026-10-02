from __future__ import annotations

import json
import math
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


SCORE_KEYS = (
    "reap",
    "contribution_energy",
    "coverage_only",
    "replaceability_only",
    "coverage_replaceability",
    "additive_coverage_replaceability",
    "signed_marginal_energy",
)


@dataclass
class _LayerTotals:
    count: torch.Tensor
    reap: torch.Tensor
    contribution_energy: torch.Tensor
    coverage_only: torch.Tensor
    replaceability_only: torch.Tensor
    coverage_replaceability: torch.Tensor
    additive_coverage_replaceability: torch.Tensor
    signed_marginal_energy: torch.Tensor


class Qwen3ScoreCollector:
    """Accumulate the selected-token saliency score family on the GPU."""

    def __init__(self, num_layers: int, num_experts: int) -> None:
        self.num_layers = num_layers
        self.num_experts = num_experts
        self._layers: dict[int, _LayerTotals] = {}
        self.total_tokens_by_layer = [0] * num_layers

    def _layer(self, layer_idx: int, device: torch.device) -> _LayerTotals:
        if layer_idx not in self._layers:
            self._layers[layer_idx] = _LayerTotals(
                count=torch.zeros(self.num_experts, dtype=torch.int64, device=device),
                reap=torch.zeros(self.num_experts, dtype=torch.float64, device=device),
                contribution_energy=torch.zeros(
                    self.num_experts, dtype=torch.float64, device=device
                ),
                coverage_only=torch.zeros(
                    self.num_experts, dtype=torch.float64, device=device
                ),
                replaceability_only=torch.zeros(
                    self.num_experts, dtype=torch.float64, device=device
                ),
                coverage_replaceability=torch.zeros(
                    self.num_experts, dtype=torch.float64, device=device
                ),
                additive_coverage_replaceability=torch.zeros(
                    self.num_experts, dtype=torch.float64, device=device
                ),
                signed_marginal_energy=torch.zeros(
                    self.num_experts, dtype=torch.float64, device=device
                ),
            )
        return self._layers[layer_idx]

    @torch.no_grad()
    def add_expert(
        self,
        layer_idx: int,
        expert_idx: int,
        routing_weights: torch.Tensor,
        expert_outputs: torch.Tensor,
        final_outputs: torch.Tensor,
    ) -> None:
        totals = self._layer(layer_idx, expert_outputs.device)
        contribution = expert_outputs.float() * routing_weights.float().unsqueeze(-1)
        final = final_outputs.float()
        other = final - contribution

        contribution_norm_sq = contribution.square().sum(dim=-1)
        coverage = F.cosine_similarity(contribution, final, dim=-1, eps=1e-8).square()
        redundancy = F.cosine_similarity(
            contribution, other, dim=-1, eps=1e-8
        ).square()
        replaceability = (1.0 - redundancy).clamp_(0.0, 1.0)
        reap = routing_weights.float() * torch.linalg.vector_norm(
            expert_outputs.float(), ord=2, dim=-1
        )

        totals.count[expert_idx] += expert_outputs.shape[0]
        totals.reap[expert_idx] += reap.double().sum()
        totals.contribution_energy[expert_idx] += contribution_norm_sq.double().sum()
        totals.coverage_only[expert_idx] += (
            contribution_norm_sq * coverage
        ).double().sum()
        totals.replaceability_only[expert_idx] += (
            contribution_norm_sq * replaceability
        ).double().sum()
        totals.coverage_replaceability[expert_idx] += (
            contribution_norm_sq * coverage * replaceability
        ).double().sum()
        totals.additive_coverage_replaceability[expert_idx] += (
            contribution_norm_sq * 0.5 * (coverage + replaceability)
        ).double().sum()
        # Exact change in squared output norm if c were removed:
        # ||y||^2 - ||y-c||^2 = 2<c,y> - ||c||^2.
        totals.signed_marginal_energy[expert_idx] += (
            2.0 * (contribution * final).sum(dim=-1) - contribution_norm_sq
        ).double().sum()

    def add_tokens(self, layer_idx: int, token_count: int) -> None:
        self.total_tokens_by_layer[layer_idx] += token_count

    def state_dict(self) -> dict[str, Any]:
        """Return raw accumulator sums so calibration can resume exactly."""
        return {
            "format_version": 1,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "total_tokens_by_layer": self.total_tokens_by_layer,
            "layers": {
                layer_idx: {
                    field: getattr(totals, field).detach().cpu()
                    for field in _LayerTotals.__dataclass_fields__
                }
                for layer_idx, totals in self._layers.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        if state["num_layers"] != self.num_layers:
            raise ValueError("checkpoint/model layer count mismatch")
        if state["num_experts"] != self.num_experts:
            raise ValueError("checkpoint/model expert count mismatch")
        self.total_tokens_by_layer = [
            int(value) for value in state["total_tokens_by_layer"]
        ]
        self._layers = {
            int(layer_idx): _LayerTotals(
                **{
                    field: tensors[field].to(device)
                    for field in _LayerTotals.__dataclass_fields__
                }
            )
            for layer_idx, tensors in state["layers"].items()
        }

    def payload(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        layers = []
        for layer_idx in range(self.num_layers):
            if layer_idx not in self._layers:
                raise RuntimeError(f"layer {layer_idx} did not collect statistics")
            totals = self._layers[layer_idx]
            count = totals.count.detach().cpu()
            safe_count = count.clamp_min(1).double()
            score_tensors = {
                "reap": totals.reap.detach().cpu() / safe_count,
                "contribution_energy": (
                    totals.contribution_energy.detach().cpu() / safe_count
                ),
                "coverage_only": totals.coverage_only.detach().cpu() / safe_count,
                "replaceability_only": (
                    totals.replaceability_only.detach().cpu() / safe_count
                ),
                "coverage_replaceability": (
                    totals.coverage_replaceability.detach().cpu() / safe_count
                ),
                "additive_coverage_replaceability": (
                    totals.additive_coverage_replaceability.detach().cpu()
                    / safe_count
                ),
                "signed_marginal_energy": (
                    totals.signed_marginal_energy.detach().cpu() / safe_count
                ),
            }
            total_tokens = max(self.total_tokens_by_layer[layer_idx], 1)
            experts = []
            for expert_idx in range(self.num_experts):
                row = {
                    "expert": expert_idx,
                    "n_j": int(count[expert_idx]),
                    "p_j": float(count[expert_idx] / total_tokens),
                }
                row.update(
                    {
                        score: float(values[expert_idx])
                        for score, values in score_tensors.items()
                    }
                )
                experts.append(row)
            layers.append({"layer": layer_idx, "experts": experts})
        return {
            "format_version": 1,
            "metadata": metadata or {},
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "total_tokens_by_layer": self.total_tokens_by_layer,
            "score_definitions": {
                "reap": "mean(g * ||f||_2)",
                "contribution_energy": "mean(||c||_2^2)",
                "coverage_only": "mean(||c||_2^2 * cos^2(c, y))",
                "replaceability_only": (
                    "mean(||c||_2^2 * (1 - cos^2(c, y-c)))"
                ),
                "coverage_replaceability": (
                    "mean(||c||_2^2 * cos^2(c, y) * "
                    "(1 - cos^2(c, y-c)))"
                ),
                "additive_coverage_replaceability": (
                    "mean(||c||_2^2 * (coverage + replaceability) / 2)"
                ),
                "signed_marginal_energy": (
                    "mean(||y||_2^2 - ||y-c||_2^2) = "
                    "mean(2<c,y> - ||c||_2^2)"
                ),
                "symbols": "c = g*f for one selected expert; y = sum of selected contributions",
            },
            "layers": layers,
        }

    def save(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.payload(metadata), indent=2) + "\n")
        return path


def _expert_output(experts: nn.Module, expert_idx: int, states: torch.Tensor) -> torch.Tensor:
    gate, up = F.linear(states, experts.gate_up_proj[expert_idx]).chunk(2, dim=-1)
    hidden = experts.act_fn(gate) * up
    return F.linear(hidden, experts.down_proj[expert_idx])


@dataclass
class Instrumentation:
    modules: list[nn.Module]

    def restore(self) -> None:
        for module in self.modules:
            original = getattr(module, "_score_variation_original_forward", None)
            if original is not None:
                module.forward = original
                delattr(module, "_score_variation_original_forward")


def instrument_qwen3_moe(
    model: nn.Module, collector: Qwen3ScoreCollector
) -> Instrumentation:
    """Patch Qwen3-MoE blocks while preserving their forward output."""
    layers = model.model.layers
    if len(layers) != collector.num_layers:
        raise ValueError("collector/model layer count mismatch")
    patched = []
    for layer_idx, layer in enumerate(layers):
        moe = layer.mlp
        experts = moe.experts
        if isinstance(experts, nn.ModuleList):
            original_forward = moe.forward

            @torch.no_grad()
            def legacy_forward(
                self: nn.Module,
                hidden_states: torch.Tensor,
                _layer_idx: int = layer_idx,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                batch_size, sequence_length, hidden_dim = hidden_states.shape
                flat_states = hidden_states.reshape(-1, hidden_dim)
                router_logits = self.gate(flat_states)
                routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
                routing_weights, selected_experts = torch.topk(
                    routing_weights, self.top_k, dim=-1
                )
                if self.norm_topk_prob:
                    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
                routing_weights = routing_weights.to(flat_states.dtype)
                final = torch.zeros_like(flat_states)
                expert_mask = F.one_hot(
                    selected_experts, num_classes=self.num_experts
                ).permute(2, 1, 0)
                expert_hit = (
                    expert_mask.sum(dim=(-1, -2)) > 0
                ).nonzero(as_tuple=False).flatten()
                records = []
                for expert_tensor in expert_hit:
                    expert_idx = int(expert_tensor)
                    top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                    outputs = self.experts[expert_idx](flat_states[token_idx])
                    weights = routing_weights[token_idx, top_k_pos]
                    final.index_add_(
                        0,
                        token_idx,
                        (outputs * weights[:, None]).to(flat_states.dtype),
                    )
                    records.append((expert_idx, token_idx, weights, outputs))
                for expert_idx, token_idx, weights, outputs in records:
                    collector.add_expert(
                        _layer_idx,
                        expert_idx,
                        weights,
                        outputs,
                        final[token_idx],
                    )
                collector.add_tokens(_layer_idx, flat_states.shape[0])
                return final.reshape(batch_size, sequence_length, hidden_dim), router_logits

            moe._score_variation_original_forward = original_forward
            moe.forward = types.MethodType(legacy_forward, moe)
            patched.append(moe)
            continue

        required = ("gate_up_proj", "down_proj", "act_fn", "num_experts")
        if not all(hasattr(experts, name) for name in required):
            raise TypeError(
                f"layer {layer_idx} is not an eager tensorized Qwen3-MoE expert module"
            )
        original_forward = experts.forward

        @torch.no_grad()
        def forward(
            self: nn.Module,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
            _layer_idx: int = layer_idx,
        ) -> torch.Tensor:
            final = torch.zeros_like(hidden_states)
            expert_mask = F.one_hot(
                top_k_index, num_classes=self.num_experts + 1
            ).permute(2, 1, 0)
            expert_hit = (
                expert_mask.sum(dim=(-1, -2)) > 0
            ).nonzero(as_tuple=False).flatten()
            records = []
            for expert_tensor in expert_hit:
                expert_idx = int(expert_tensor)
                if expert_idx == self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                outputs = _expert_output(self, expert_idx, hidden_states[token_idx])
                weights = top_k_weights[token_idx, top_k_pos]
                final.index_add_(
                    0,
                    token_idx,
                    (outputs * weights[:, None]).to(final.dtype),
                )
                records.append((expert_idx, token_idx, weights, outputs))

            for expert_idx, token_idx, weights, outputs in records:
                collector.add_expert(
                    _layer_idx,
                    expert_idx,
                    weights,
                    outputs,
                    final[token_idx],
                )
            collector.add_tokens(_layer_idx, hidden_states.shape[0])
            return final

        experts._score_variation_original_forward = original_forward
        experts.forward = types.MethodType(forward, experts)
        patched.append(experts)
    return Instrumentation(patched)


def _rank_desc(values: list[float]) -> list[int]:
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    ranks = [0] * len(values)
    for rank, index in enumerate(order, 1):
        ranks[index] = rank
    return ranks


def _pearson(left: list[float], right: list[float]) -> float:
    mean_left = sum(left) / len(left)
    mean_right = sum(right) / len(right)
    numerator = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right))
    denominator = math.sqrt(
        sum((a - mean_left) ** 2 for a in left)
        * sum((b - mean_right) ** 2 for b in right)
    )
    return numerator / denominator if denominator else math.nan


def pruning_sets(payload: dict[str, Any], ratio: float) -> dict[str, dict[str, list[int]]]:
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be between zero and one")
    count = int(payload["num_experts"] * ratio)
    result: dict[str, dict[str, list[int]]] = {
        score: {} for score in (*SCORE_KEYS, "least_frequency")
    }
    for layer in payload["layers"]:
        layer_key = str(layer["layer"])
        experts = layer["experts"]
        for score in SCORE_KEYS:
            ordered = sorted(experts, key=lambda row: (row[score], row["expert"]))
            result[score][layer_key] = sorted(row["expert"] for row in ordered[:count])
        ordered = sorted(experts, key=lambda row: (row["n_j"], row["expert"]))
        result["least_frequency"][layer_key] = sorted(
            row["expert"] for row in ordered[:count]
        )
    return result


def pruning_set_overlap(
    selected: dict[str, dict[str, list[int]]], ratio: float
) -> list[dict[str, Any]]:
    """Return per-layer pairwise Jaccard overlap for exact pruning sets."""
    strategies = list(selected)
    rows = []
    layers = next(iter(selected.values())).keys()
    for layer in layers:
        for left_index, left in enumerate(strategies):
            for right in strategies[left_index + 1 :]:
                left_set = set(selected[left][layer])
                right_set = set(selected[right][layer])
                union = left_set | right_set
                rows.append(
                    {
                        "ratio": ratio,
                        "layer": int(layer),
                        "left": left,
                        "right": right,
                        "jaccard": len(left_set & right_set) / len(union)
                        if union
                        else 1.0,
                    }
                )
    return rows


def score_variation(payload: dict[str, Any]) -> dict[str, Any]:
    rows = []
    correlations = []
    for layer in payload["layers"]:
        values = {
            score: [float(row[score]) for row in layer["experts"]]
            for score in SCORE_KEYS
        }
        for score, scores in values.items():
            mean = sum(scores) / len(scores)
            variance = sum((value - mean) ** 2 for value in scores) / len(scores)
            rows.append(
                {
                    "layer": layer["layer"],
                    "score": score,
                    "mean": mean,
                    "std": math.sqrt(variance),
                    "coefficient_of_variation": (
                        math.sqrt(variance) / abs(mean) if mean else math.nan
                    ),
                    "min": min(scores),
                    "max": max(scores),
                }
            )
        for left in SCORE_KEYS:
            for right in SCORE_KEYS:
                if SCORE_KEYS.index(right) <= SCORE_KEYS.index(left):
                    continue
                correlations.append(
                    {
                        "layer": layer["layer"],
                        "left": left,
                        "right": right,
                        "spearman_rank_correlation": _pearson(
                            _rank_desc(values[left]), _rank_desc(values[right])
                        ),
                    }
                )
    return {"dispersion": rows, "rank_correlations": correlations}


def _masked_router_forward(
    self: nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = F.linear(hidden_states, self.weight)
    dropped = getattr(self, "_score_variation_dropped_experts", ())
    if dropped:
        router_logits[:, list(dropped)] = torch.finfo(router_logits.dtype).min
    router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = torch.topk(
        router_probs, self.top_k, dim=-1
    )
    if self.norm_topk_prob:
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
    return router_logits, router_top_value.to(router_logits.dtype), router_indices


def _install_router_mask(router: nn.Module) -> None:
    if not hasattr(router, "_score_variation_original_forward"):
        router._score_variation_original_forward = router.forward
        if isinstance(router, nn.Linear):
            def masked_linear_forward(
                self: nn.Linear, hidden_states: torch.Tensor
            ) -> torch.Tensor:
                router_logits = F.linear(hidden_states, self.weight, self.bias)
                dropped = getattr(self, "_score_variation_dropped_experts", ())
                if dropped:
                    router_logits[..., list(dropped)] = torch.finfo(
                        router_logits.dtype
                    ).min
                return router_logits

            router.forward = types.MethodType(masked_linear_forward, router)
        else:
            router.forward = types.MethodType(_masked_router_forward, router)


def set_router_masks(model: nn.Module, experts_by_layer: dict[str, list[int]]) -> None:
    for layer_idx, layer in enumerate(model.model.layers):
        router = layer.mlp.gate
        _install_router_mask(router)
        router._score_variation_dropped_experts = tuple(
            int(x) for x in experts_by_layer[str(layer_idx)]
        )


def clear_router_masks(model: nn.Module) -> None:
    for layer in model.model.layers:
        router = layer.mlp.gate
        if hasattr(router, "_score_variation_original_forward"):
            router.forward = router._score_variation_original_forward
            delattr(router, "_score_variation_original_forward")
        if hasattr(router, "_score_variation_dropped_experts"):
            delattr(router, "_score_variation_dropped_experts")
