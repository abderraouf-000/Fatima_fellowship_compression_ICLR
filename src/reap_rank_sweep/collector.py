from __future__ import annotations

import hashlib
import json
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class _LayerBuffer:
    expert_ids: list[torch.Tensor]
    gate_values: list[torch.Tensor]
    output_norms: list[torch.Tensor]


class StreamingObservationCollector:
    """Collect selected-expert observations without retaining hidden states."""

    def __init__(
        self,
        output_dir: str | Path,
        num_layers: int,
        num_experts: int,
        top_k: int,
        chunk_tokens: int = 32_768,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.chunks_dir = self.output_dir / "chunks"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.num_layers = num_layers
        self.num_experts = num_experts
        self.top_k = top_k
        self.chunk_tokens = chunk_tokens
        self.metadata = metadata or {}

        shape = (num_layers, num_experts)
        self.count = torch.zeros(shape, dtype=torch.int64)
        self.gate_sum = torch.zeros(shape, dtype=torch.float64)
        self.norm_sum = torch.zeros(shape, dtype=torch.float64)
        self.product_sum = torch.zeros(shape, dtype=torch.float64)
        self.total_tokens = torch.zeros(num_layers, dtype=torch.int64)

        self._buffers = {
            layer: _LayerBuffer([], [], []) for layer in range(num_layers)
        }
        self._buffered_tokens = torch.zeros(num_layers, dtype=torch.int64)
        self._chunk_index = 0
        self._chunk_manifest: list[dict[str, Any]] = []

    @torch.no_grad()
    def add_layer_batch(
        self,
        layer_idx: int,
        expert_ids: torch.Tensor,
        gate_values: torch.Tensor,
        output_norms: torch.Tensor,
    ) -> None:
        expected = (expert_ids.shape[0], self.top_k)
        if tuple(expert_ids.shape) != expected:
            raise ValueError(f"expert_ids must be [tokens, {self.top_k}]")
        if tuple(gate_values.shape) != expected or tuple(output_norms.shape) != expected:
            raise ValueError("gate_values and output_norms must match expert_ids")
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"invalid layer index: {layer_idx}")

        ids = expert_ids.detach().to(device="cpu", dtype=torch.int64)
        gates = gate_values.detach().to(device="cpu", dtype=torch.float32)
        norms = output_norms.detach().to(device="cpu", dtype=torch.float32)
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.num_experts):
            raise ValueError("expert id outside configured range")
        if not torch.isfinite(gates).all() or not torch.isfinite(norms).all():
            raise ValueError("non-finite gate or norm observation")

        flat_ids = ids.reshape(-1)
        flat_gates = gates.reshape(-1).to(torch.float64)
        flat_norms = norms.reshape(-1).to(torch.float64)
        self.count[layer_idx] += torch.bincount(
            flat_ids, minlength=self.num_experts
        )
        self.gate_sum[layer_idx] += torch.bincount(
            flat_ids, weights=flat_gates, minlength=self.num_experts
        )
        self.norm_sum[layer_idx] += torch.bincount(
            flat_ids, weights=flat_norms, minlength=self.num_experts
        )
        self.product_sum[layer_idx] += torch.bincount(
            flat_ids,
            weights=flat_gates * flat_norms,
            minlength=self.num_experts,
        )
        self.total_tokens[layer_idx] += ids.shape[0]

        buffer = self._buffers[layer_idx]
        buffer.expert_ids.append(ids.to(torch.uint8))
        buffer.gate_values.append(gates)
        buffer.output_norms.append(norms)
        self._buffered_tokens[layer_idx] += ids.shape[0]

    def flush_if_ready(self) -> Path | None:
        if int(self._buffered_tokens.min()) < self.chunk_tokens:
            return None
        return self.flush()

    def flush(self) -> Path | None:
        counts = [int(self._buffered_tokens[i]) for i in range(self.num_layers)]
        if not any(counts):
            return None
        if len(set(counts)) != 1:
            raise RuntimeError(f"layer buffers are token-misaligned: {counts}")

        payload = {
            "format_version": 1,
            "chunk_index": self._chunk_index,
            "expert_ids": torch.stack(
                [torch.cat(self._buffers[i].expert_ids, dim=0) for i in range(self.num_layers)]
            ),
            "gate_values": torch.stack(
                [torch.cat(self._buffers[i].gate_values, dim=0) for i in range(self.num_layers)]
            ),
            "output_norms": torch.stack(
                [torch.cat(self._buffers[i].output_norms, dim=0) for i in range(self.num_layers)]
            ),
        }
        path = self.chunks_dir / f"observations_{self._chunk_index:05d}.pt"
        torch.save(payload, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self._chunk_manifest.append(
            {
                "path": str(path.relative_to(self.output_dir)),
                "tokens": counts[0],
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
        for layer in range(self.num_layers):
            self._buffers[layer] = _LayerBuffer([], [], [])
        self._buffered_tokens.zero_()
        self._chunk_index += 1
        return path

    def summary_payload(self) -> dict[str, Any]:
        count_float = self.count.to(torch.float64)
        safe_count = count_float.clamp_min(1)
        total = self.total_tokens[:, None].to(torch.float64).clamp_min(1)
        return {
            "format_version": 1,
            "metadata": self.metadata,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "total_tokens_by_layer": self.total_tokens.tolist(),
            "layers": [
                {
                    "layer": layer,
                    "experts": [
                        {
                            "expert": expert,
                            "n_j": int(self.count[layer, expert]),
                            "p_j": float(self.count[layer, expert] / total[layer, 0]),
                            "mean_gate": float(self.gate_sum[layer, expert] / safe_count[layer, expert]),
                            "mean_norm": float(self.norm_sum[layer, expert] / safe_count[layer, expert]),
                            "reap_score": float(
                                self.product_sum[layer, expert] / safe_count[layer, expert]
                            ),
                        }
                        for expert in range(self.num_experts)
                    ],
                }
                for layer in range(self.num_layers)
            ],
            "chunks": self._chunk_manifest,
        }

    def save_summary(self, name: str = "per_expert_statistics.json") -> Path:
        path = self.output_dir / name
        path.write_text(json.dumps(self.summary_payload(), indent=2) + "\n")
        return path

    def save_checkpoint(self, label: str) -> Path:
        path = self.checkpoints_dir / f"{label}.json"
        path.write_text(json.dumps(self.summary_payload(), indent=2) + "\n")
        return path

    def close(self) -> tuple[Path | None, Path]:
        final_chunk = self.flush()
        return final_chunk, self.save_summary()


def _tensorized_expert_output(experts: nn.Module, expert_idx: int, states: torch.Tensor) -> torch.Tensor:
    gate, up = F.linear(states, experts.gate_up_proj[expert_idx]).chunk(2, dim=-1)
    hidden = experts.act_fn(gate) * up
    return F.linear(hidden, experts.down_proj[expert_idx])


def _instrument_tensorized_experts(
    experts: nn.Module,
    layer_idx: int,
    collector: StreamingObservationCollector,
) -> None:
    original_forward = experts.forward

    @torch.no_grad()
    def forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        norms = torch.zeros_like(top_k_weights, dtype=torch.float32)
        reap_gate_values = top_k_weights.float()
        reap_gate_values = reap_gate_values / reap_gate_values.sum(
            dim=-1, keepdim=True
        ).clamp_min(torch.finfo(torch.float32).eps)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).flatten()
        for expert_idx_tensor in expert_hit:
            expert_idx = int(expert_idx_tensor)
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            outputs = _tensorized_expert_output(self, expert_idx, hidden_states[token_idx])
            norms[token_idx, top_k_pos] = torch.linalg.vector_norm(
                outputs.float(), ord=2, dim=-1
            )
            weighted = outputs * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))
        collector.add_layer_batch(layer_idx, top_k_index, reap_gate_values, norms)
        return final_hidden_states

    experts._reap_rank_sweep_original_forward = original_forward
    experts.forward = types.MethodType(forward, experts)


def _instrument_legacy_block(
    block: nn.Module,
    layer_idx: int,
    collector: StreamingObservationCollector,
) -> None:
    original_forward = block.forward

    @torch.no_grad()
    def forward(self: nn.Module, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_dim)
        router_logits = self.gate(flat)
        all_routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(
            all_routing_weights, self.top_k, dim=-1
        )
        reap_gate_values = routing_weights / routing_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(torch.finfo(torch.float32).eps)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(flat.dtype)
        final = torch.zeros_like(flat)
        norms = torch.zeros_like(routing_weights, dtype=torch.float32)
        mask = F.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)
        for expert_idx in range(self.num_experts):
            top_k_pos, token_idx = torch.where(mask[expert_idx])
            outputs = self.experts[expert_idx](flat[token_idx])
            norms[token_idx, top_k_pos] = torch.linalg.vector_norm(
                outputs.float(), ord=2, dim=-1
            )
            weighted = outputs * routing_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, weighted.to(final.dtype))
        collector.add_layer_batch(layer_idx, selected_experts, reap_gate_values, norms)
        return final.reshape(batch_size, sequence_length, hidden_dim), router_logits

    block._reap_rank_sweep_original_forward = original_forward
    block.forward = types.MethodType(forward, block)


def instrument_olmoe_model(
    model: nn.Module, collector: StreamingObservationCollector
) -> None:
    layers = model.model.layers
    if len(layers) != collector.num_layers:
        raise ValueError("collector/model layer count mismatch")
    for layer_idx, layer in enumerate(layers):
        block = layer.mlp
        experts = block.experts
        if isinstance(experts, nn.ModuleList):
            _instrument_legacy_block(block, layer_idx, collector)
        elif all(hasattr(experts, name) for name in ("gate_up_proj", "down_proj", "act_fn")):
            _instrument_tensorized_experts(experts, layer_idx, collector)
        else:
            raise TypeError(
                f"unsupported OLMoE expert layout at layer {layer_idx}: {type(experts)!r}"
            )
