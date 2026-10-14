"""Adapter for Qwen3 MoE checkpoints.

Qwen3 MoE stores expert parameters in the same stacked representation used by
OLMoE.  The adapter therefore reuses the existing calibration and REAP
statistics implementation while preserving Qwen's router and MoE block types.
"""

from copy import copy

import torch

from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeSparseMoeBlock,
    Qwen3MoeTopKRouter,
)

from .OLMoEAdapter import (
    OLMoEAdapter,
    OlmoeAllExperts,
)


class PrunableQwen3MoeTopKRouter(Qwen3MoeTopKRouter):
    """Qwen router with the same cumulative masking semantics as OLMoE."""

    def set_experts_to_drop(self, experts_to_drop):
        self.experts_to_drop = set(
            getattr(self, "experts_to_drop", None) or set()
        ) | {int(index) for index in experts_to_drop}
        mask = torch.zeros(
            self.num_experts, dtype=torch.bool, device=self.weight.device
        )
        if self.experts_to_drop:
            mask[list(self.experts_to_drop)] = True
            self._drop_mask = mask
        else:
            self._drop_mask = None

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = torch.nn.functional.linear(hidden_states, self.weight)
        if getattr(self, "_drop_mask", None) is not None:
            router_logits = router_logits.masked_fill(
                self._drop_mask, float("-inf")
            )
        router_probs = torch.softmax(router_logits, dtype=torch.float, dim=-1)
        top_values, top_indices = torch.topk(
            router_probs, self.top_k, dim=-1
        )
        if self.norm_topk_prob:
            top_values = top_values / top_values.sum(dim=-1, keepdim=True)
        return router_logits, top_values.to(router_logits.dtype), top_indices


class Qwen3MoeCustomSparseMoeBlock(Qwen3MoeSparseMoeBlock):
    """Qwen MoE block that forwards all router probabilities to the experts."""

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        flattened = hidden_states.reshape(-1, hidden_dim)
        router_logits, routing_weights, selected_experts = self.gate(flattened)
        # REAP indexes routing weights by every expert id. Qwen's native
        # router returns only the selected top-k weights, so expose the full
        # softmax probabilities to the statistics-enabled expert module.
        all_routing_weights = torch.nn.functional.softmax(
            router_logits, dtype=torch.float, dim=-1
        )
        return self.experts(
            flattened, selected_experts, all_routing_weights
        ).reshape(batch_size, sequence_length, hidden_dim)


class Qwen3MoeAllExperts(OlmoeAllExperts):
    """REAP-enabled Qwen expert collection."""

    def __init__(self, config):
        # OlmoeExperts reads ``intermediate_size`` while Qwen uses
        # ``moe_intermediate_size`` for routed experts.
        compatible_config = copy(config)
        compatible_config.intermediate_size = config.moe_intermediate_size
        compatible_config.num_local_experts = config.num_experts
        super().__init__(compatible_config)


class QwenMoEAdapter(OLMoEAdapter):
    @property
    def arch(self) -> str:
        return "qwen3_moe"

    def replace_OMoEExperts(
        self,
        layer_idx,
        saving_path=None,
        explainability_calculation_method="cosine_similarity",
    ):
        block = self.get_transformer_blocks()[layer_idx]
        old_experts = block.mlp.experts
        device = old_experts.gate_up_proj.device
        dtype = old_experts.gate_up_proj.dtype

        with torch.device("meta"):
            replacement = Qwen3MoeAllExperts(self.model.config)
        replacement.load_state_dict(old_experts.state_dict(), assign=True, strict=True)
        replacement.to(device=device, dtype=dtype)
        replacement.layer_idx = layer_idx
        replacement.saving_path = saving_path
        replacement.explainability_calculation_method = (
            explainability_calculation_method
        )

        for key, old_tensor in old_experts.state_dict().items():
            new_tensor = replacement.state_dict()[key]
            if not torch.equal(old_tensor, new_tensor):
                raise RuntimeError(
                    f"Qwen expert replacement changed parameter {key!r}"
                )

        block.mlp.experts = replacement
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def replace_router(self, experts_set_to_replace, layer_idx):
        block = self.get_transformer_blocks()[layer_idx]
        router = block.mlp.gate
        router.__class__ = PrunableQwen3MoeTopKRouter
        router.set_experts_to_drop(experts_set_to_replace)
        return router
