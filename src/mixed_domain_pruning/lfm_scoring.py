"""Read-only LFM2.5 MoE scoring and reversible, architecture-specific pruning.

Supported runtime: transformers==5.12.1, Lfm2MoeForCausalLM.  Calibration
hooks NEVER replace model outputs or routing weights.  They recompute one
expert's contributions in bounded chunks, using the native selected weights,
and retain only O(layers * experts) sums.  This intentionally trades an extra
expert forward for an uncomplicated native-forward parity guarantee.

The released 24B model has two dense layers and 38 MoE layers, but no such
counts are hardcoded here.  LFM routing uses sigmoid, optional expert bias
ONLY for selection, and selected-weight normalization with epsilon 1e-6.
Masking is logical expert removal, not physical checkpoint compression.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from types import MethodType
from typing import Any, Mapping

import torch
import torch.nn.functional as F
import transformers
from transformers.models.lfm2_moe.modeling_lfm2_moe import (
    Lfm2MoeExperts,
    Lfm2MoeSparseMoeBlock,
)

SUPPORTED_TRANSFORMERS = "5.12.1"
SCORE_NAMES = ("reap", "energy", "replaceability_only")
SCHEMA_VERSION = 1


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _runtime(model) -> dict[str, Any]:
    return {
        "transformers": transformers.__version__,
        "parameter_dtypes": sorted({str(parameter.dtype) for parameter in model.parameters()}),
        "experts_implementation": getattr(model.config, "_experts_implementation", None),
        "attention_implementation": getattr(model.config, "_attn_implementation", None),
    }


def _blocks(model: torch.nn.Module) -> dict[int, Lfm2MoeSparseMoeBlock]:
    if transformers.__version__ != SUPPORTED_TRANSFORMERS:
        raise ValueError(f"LFM scoring requires transformers=={SUPPORTED_TRANSFORMERS}")
    config = model.config
    if config.model_type != "lfm2_moe":
        raise ValueError("Expected an Lfm2Moe model; Qwen routing is not interchangeable")
    layers = model.model.layers if hasattr(model, "model") else model.layers
    if len(layers) != config.num_hidden_layers:
        raise ValueError("Layer count does not match model configuration")
    result = {}
    for index, layer in enumerate(layers):
        module = layer.feed_forward
        expected_moe = index >= config.num_dense_layers
        if isinstance(module, Lfm2MoeSparseMoeBlock) != expected_moe:
            raise ValueError(f"Unexpected dense/MoE layout at layer {index}")
        if not expected_moe:
            continue
        if not isinstance(module.experts, Lfm2MoeExperts):
            raise ValueError(f"Unsupported expert implementation at layer {index}")
        if module.experts.num_experts != config.num_experts or module.top_k != config.num_experts_per_tok:
            raise ValueError(f"Expert count/top-k mismatch at layer {index}")
        if not callable(getattr(module, "route_tokens_to_experts", None)):
            raise ValueError("Unsupported LFM router API")
        result[index] = module
    if not result:
        raise ValueError("No sparse layers found")
    return result


def _scores_unchecked(c: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    c, y = c.float(), y.float()
    energy = c.square().sum(dim=-1)
    cosine = F.cosine_similarity(c, y - c, dim=-1, eps=1e-12).clamp(-1, 1)
    return {"reap": energy.sqrt(), "energy": energy, "replaceability_only": energy * (1 - cosine.square())}


def contribution_scores(contribution: torch.Tensor, routed_output: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-token FP32 scores, including the matched direction-off E control.

    Zero-norm cosine is defined as zero (the PyTorch cosine convention).
    REAP = ||c||, E = ||c||², ER = E*(1-cos²(c,y-c)).
    """
    if contribution.shape != routed_output.shape or contribution.ndim != 2:
        raise ValueError("Expected matching [tokens, hidden] contributions and outputs")
    c, y = contribution.float(), routed_output.float()
    if not torch.isfinite(c).all() or not torch.isfinite(y).all():
        raise ValueError("Non-finite expert contribution/output")
    result = _scores_unchecked(c, y)
    if any(not torch.isfinite(value).all() for value in result.values()):
        raise ValueError("Non-finite saliency score")
    return result


class LfmScoreCollector:
    """Batch-transactional streaming collector with JSON-safe raw checkpoints.

    ``collect_batch`` accepts packed, unpadded input_ids and always disables KV
    caching.  Batch IDs must uniquely identify immutable calibration blocks;
    provenance should include model revision and the token-manifest hash.
    Checkpoints include completed batch IDs and reject replayed batches.
    Persist ``state_dict()`` atomically after each bounded chunk of batches.
    """

    def __init__(self, model: torch.nn.Module, provenance: Mapping[str, Any], *, chunk_tokens: int = 256):
        self.model = model
        self.blocks = _blocks(model)
        if not isinstance(chunk_tokens, int) or isinstance(chunk_tokens, bool) or chunk_tokens < 1:
            raise ValueError("chunk_tokens must be a positive integer")
        if not provenance:
            raise ValueError("Calibration provenance is required")
        if not isinstance(provenance.get("model_revision"), str) or not provenance["model_revision"]:
            raise ValueError("An explicit model_revision is required")
        actual_revision = getattr(model.config, "_commit_hash", None)
        if actual_revision is not None and provenance["model_revision"] != actual_revision:
            raise ValueError("Provenance model revision differs from loaded model revision")
        self.chunk_tokens = chunk_tokens
        self.provenance = copy.deepcopy(dict(provenance))
        self.config_sha256 = _sha(model.config.to_dict())
        self.runtime = _runtime(model)
        self.signature = _sha({"config": self.config_sha256, "runtime": self.runtime, "provenance": self.provenance, "schema": SCHEMA_VERSION})
        self.layers = {
            str(index): {
                "tokens": 0,
                "calls": 0,
                "counts": [0] * model.config.num_experts,
                "sums": {key: [0.0] * model.config.num_experts for key in SCORE_NAMES},
            }
            for index in self.blocks
        }
        self.completed_batches: list[str] = []
        self._active = False

    def _hook(self, index: int):
        @torch.no_grad()
        def observe(experts, args, output):
            hidden, selected, weights = args
            if hidden.ndim != 2 or selected.shape != weights.shape or output.shape != hidden.shape:
                raise ValueError("Unexpected native expert hook signature/shapes")
            if selected.shape != (hidden.shape[0], self.model.config.num_experts_per_tok):
                raise ValueError("Unexpected selected expert count")
            if not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("Invalid native routing weights")
            if (selected < 0).any() or (selected >= experts.num_experts).any():
                raise ValueError("Out-of-range selected expert")
            state = self.layers[str(index)]
            # One tiny CPU transfer per layer rather than synchronizing once per
            # expert, score and chunk.  No activation history leaves this hook.
            batch_sums = torch.zeros((experts.num_experts, len(SCORE_NAMES)), dtype=torch.float64, device=output.device)
            batch_counts = []
            for expert_id in range(experts.num_experts):
                # Native LFM's one-hot expert mask enumerates slot before token.
                # Preserve that row order to avoid unnecessary GEMM rounding
                # differences, even though expert evaluations are independent.
                slots, token_indices = torch.where((selected == expert_id).T)
                count = token_indices.numel()
                batch_counts.append(count)
                for start in range(0, count, self.chunk_tokens):
                    rows, positions = token_indices[start : start + self.chunk_tokens], slots[start : start + self.chunk_tokens]
                    gate, up = F.linear(hidden[rows], experts.gate_up_proj[expert_id]).chunk(2, dim=-1)
                    expert_output = F.linear(experts.act_fn(gate) * up, experts.down_proj[expert_id])
                    # Match native multiplication/cast before FP32 score arithmetic.
                    c = (expert_output * weights[rows, positions, None]).to(output.dtype)
                    values = _scores_unchecked(c, output[rows])
                    for score_index, name in enumerate(SCORE_NAMES):
                        batch_sums[expert_id, score_index] += values[name].double().sum()
            scalar_sums = batch_sums.cpu().tolist()
            for expert_id, values in enumerate(scalar_sums):
                state["counts"][expert_id] += batch_counts[expert_id]
                for score_index, name in enumerate(SCORE_NAMES):
                    value = values[score_index]
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Non-finite expert saliency sum")
                    state["sums"][name][expert_id] += value
            state["tokens"] += hidden.shape[0]
            state["calls"] += 1
            # Returning None explicitly preserves the original native output.
            return None

        return observe

    def collect_batch(self, batch_id: str, **model_kwargs):
        if not isinstance(batch_id, str) or not batch_id or batch_id in self.completed_batches:
            raise ValueError("Batch ID must be nonempty and not already completed")
        if self._active or self.model.training:
            raise ValueError("Collector requires a non-reentrant eval-mode model")
        if any(hasattr(block, "_mixed_domain_pruning_mask") for block in self.blocks.values()):
            raise ValueError("Calibration must use the unpruned native model")
        tokens = model_kwargs.get("input_ids")
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.numel() == 0:
            raise ValueError("Provide nonempty packed input_ids [batch, sequence]")
        attention_mask = model_kwargs.get("attention_mask")
        if attention_mask is not None and (attention_mask.shape != tokens.shape or not bool((attention_mask == 1).all())):
            raise ValueError("This calibration protocol requires unpadded packed blocks")
        if model_kwargs.get("past_key_values") is not None or model_kwargs.get("use_cache", False):
            raise ValueError("Calibration must not reuse/generate a KV cache")
        model_kwargs["use_cache"] = False
        before = copy.deepcopy(self.layers)
        handles = []
        self._active = True
        try:
            for index, block in self.blocks.items():
                handles.append(block.experts.register_forward_hook(self._hook(index)))
            with torch.inference_mode():
                output = self.model(**model_kwargs)
            for index in self.layers:
                if self.layers[index]["calls"] != before[index]["calls"] + 1:
                    raise ValueError(f"Sparse layer {index} was not observed exactly once")
                if self.layers[index]["tokens"] != before[index]["tokens"] + tokens.numel():
                    raise ValueError(f"Token count mismatch in sparse layer {index}")
            self.completed_batches.append(batch_id)
            return output
        except BaseException:
            self.layers = before
            raise
        finally:
            for handle in handles:
                handle.remove()
            self._active = False

    def state_dict(self) -> dict[str, Any]:
        if self._active:
            raise ValueError("Cannot checkpoint an incomplete calibration batch")
        return copy.deepcopy({
            "schema_version": SCHEMA_VERSION,
            "signature": self.signature,
            "config_sha256": self.config_sha256,
            "runtime": self.runtime,
            "provenance": self.provenance,
            "layers": self.layers,
            "completed_batches": self.completed_batches,
        })

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if self._active or self.completed_batches:
            raise ValueError("Load checkpoints only into an unused, inactive collector")
        if state.get("schema_version") != SCHEMA_VERSION or state.get("signature") != self.signature:
            raise ValueError("Incompatible calibration checkpoint/provenance")
        if state.get("config_sha256") != self.config_sha256 or state.get("provenance") != self.provenance:
            raise ValueError("Checkpoint provenance/configuration mismatch")
        _validate_state(self.model, state, require_observed=False)
        self.layers = copy.deepcopy(state["layers"])
        self.completed_batches = list(state["completed_batches"])

    def finalize(self) -> dict[str, Any]:
        state = self.state_dict()
        _validate_state(self.model, state, require_observed=True)
        for layer in state["layers"].values():
            layer["means"] = {
                name: [value / count if count else 0.0 for value, count in zip(values, layer["counts"])]
                for name, values in layer["sums"].items()
            }
            layer["frequency"] = [count / layer["tokens"] for count in layer["counts"]]
            layer["unobserved_experts"] = [i for i, count in enumerate(layer["counts"]) if not count]
        state["statistics_sha256"] = _sha(state)
        return state


def _validate_state(model, state: Mapping[str, Any], *, require_observed: bool) -> None:
    blocks = _blocks(model)
    if state.get("config_sha256") != _sha(model.config.to_dict()):
        raise ValueError("Statistics do not match model configuration")
    if state.get("runtime") != _runtime(model):
        raise ValueError("Statistics runtime/dtype does not match model")
    if set(state.get("layers", {})) != {str(index) for index in blocks}:
        raise ValueError("Statistics must cover every sparse layer, with no extras")
    batch_ids = state.get("completed_batches")
    if not isinstance(batch_ids, list) or any(not isinstance(x, str) or not x for x in batch_ids) or len(batch_ids) != len(set(batch_ids)):
        raise ValueError("Invalid completed batch IDs")
    totals = set()
    for layer in state["layers"].values():
        tokens, calls = layer.get("tokens"), layer.get("calls")
        if type(tokens) is not int or tokens < 0 or type(calls) is not int or calls != len(batch_ids):
            raise ValueError("Invalid layer observation counts")
        if require_observed and (tokens == 0 or calls == 0):
            raise ValueError("No observations: do not prune from empty statistics")
        totals.add(tokens)
        counts = layer.get("counts", [])
        if len(counts) != model.config.num_experts or any(type(n) is not int or n < 0 or n > tokens for n in counts):
            raise ValueError("Invalid expert selection counts")
        if sum(counts) != tokens * model.config.num_experts_per_tok:
            raise ValueError("Selected counts do not match tokens * top-k")
        if set(layer.get("sums", {})) != set(SCORE_NAMES):
            raise ValueError("Missing saliency sums")
        for values in layer["sums"].values():
            if len(values) != len(counts) or any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("Invalid/non-finite saliency sums")
            if any(count == 0 and value != 0 for count, value in zip(counts, values)):
                raise ValueError("Unobserved expert has a nonzero score")
    if len(totals) != 1:
        raise ValueError("Sparse layers observed different token totals")


def build_pruning_masks(model, statistics: Mapping[str, Any], strategy: str, pruning_ratio: float, *, expected_provenance: Mapping[str, Any], reduction: str = "mean") -> dict[int, tuple[int, ...]]:
    """Select lowest scores per layer, breaking ties by ascending expert ID.

    Exactly ``int(num_experts * pruning_ratio)`` experts are removed per MoE
    layer.  Never-observed experts have an explicit zero conditional mean.
    The returned mask specifies removed IDs, not kept IDs.  Expected provenance
    must come from the intended run manifest, not from the incoming artifact.
    """
    if strategy not in (*SCORE_NAMES, "frequency") or reduction not in ("mean", "sum"):
        raise ValueError("Unknown strategy/reduction")
    if not isinstance(pruning_ratio, (int, float)) or isinstance(pruning_ratio, bool) or not math.isfinite(pruning_ratio) or not 0 <= pruning_ratio < 1:
        raise ValueError("Invalid pruning ratio")
    _validate_state(model, statistics, require_observed=True)
    if statistics.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported statistics schema")
    provenance = statistics.get("provenance")
    if provenance != dict(expected_provenance):
        raise ValueError("Statistics provenance differs from the intended run manifest")
    actual_revision = getattr(model.config, "_commit_hash", None)
    if actual_revision is not None and provenance.get("model_revision") != actual_revision:
        raise ValueError("Statistics refer to a different model weight revision")
    expected_signature = _sha({"config": statistics["config_sha256"], "runtime": statistics["runtime"], "provenance": provenance, "schema": SCHEMA_VERSION})
    if not provenance or statistics.get("signature") != expected_signature:
        raise ValueError("Invalid statistics provenance/signature")
    payload = dict(statistics)
    digest = payload.pop("statistics_sha256", None)
    if digest != _sha(payload):
        raise ValueError("Missing or corrupt finalized statistics digest")
    count = int(model.config.num_experts * pruning_ratio)
    if model.config.num_experts - count < model.config.num_experts_per_tok:
        raise ValueError("Too few retained experts for native top-k")
    masks = {}
    for index, layer in statistics["layers"].items():
        if strategy == "frequency":
            scores = layer["counts"]
        else:
            scores = layer["sums"][strategy]
            if reduction == "mean":
                scores = [value / n if n else 0.0 for value, n in zip(scores, layer["counts"])]
        masks[int(index)] = tuple(sorted(range(len(scores)), key=lambda expert: (scores[expert], expert))[:count])
    return masks


class LfmPruningHandle:
    """Restore native routing with close() or a with-block; no weights changed."""

    def __init__(self, originals):
        self.originals = originals

    def close(self):
        for block, original in self.originals:
            block.route_tokens_to_experts = original
            delattr(block, "_mixed_domain_pruning_mask")
        self.originals = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def apply_lfm_pruning(model, masks: Mapping[int, tuple[int, ...]]) -> LfmPruningHandle:
    """Mask routing eligibility before top-k while retaining native LFM weights.

    All sparse-layer masks are validated before any change.  Bias affects
    eligibility only; retained selected weights still come from sigmoid(logit).
    Dense layers, attention/convolution, weights and expert top-k remain intact.
    """
    blocks = _blocks(model)
    if set(masks) != set(blocks):
        raise ValueError("Provide an explicit mask for every sparse layer")
    validated = {}
    for index, block in blocks.items():
        if hasattr(block, "_mixed_domain_pruning_mask"):
            raise ValueError("Pruning already installed")
        removed = tuple(masks[index])
        if len(set(removed)) != len(removed) or any(type(x) is not int or not 0 <= x < block.experts.num_experts for x in removed):
            raise ValueError("Invalid/duplicate removed expert IDs")
        if block.experts.num_experts - len(removed) < block.top_k:
            raise ValueError("Mask retains fewer experts than top-k")
        validated[index] = removed

    def make_route(removed, native):
        def route(block, logits):
            if not removed:
                return native(logits)
            weights = logits.sigmoid()
            selection = weights + block.expert_bias if block.use_expert_bias else weights
            selection = selection.clone()
            selection[:, list(removed)] = -torch.inf
            selected = torch.topk(selection, k=block.top_k, dim=-1).indices
            selected_weights = torch.gather(weights, dim=1, index=selected).type_as(logits)
            if block.norm_topk_prob:
                selected_weights = selected_weights / (selected_weights.sum(dim=-1, keepdim=True) + 1e-6)
            return selected, selected_weights * block.routed_scaling_factor
        return route

    originals = []
    for index, block in blocks.items():
        native = block.route_tokens_to_experts
        originals.append((block, native))
        block._mixed_domain_pruning_mask = validated[index]
        block.route_tokens_to_experts = MethodType(make_route(validated[index], native), block)
    return LfmPruningHandle(originals)


__all__ = ["LfmScoreCollector", "LfmPruningHandle", "apply_lfm_pruning", "build_pruning_masks", "contribution_scores"]
