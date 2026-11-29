from src.Experiments.RL_modeling.subspace_contribution import (
    activation_subspace_explained,
    cosine_explained_ratio,
)

from .model_adapter import (
    ModelAdapter,
    MLPComponents,
    MLPTensors,
    AttentionComponents,
    VOComponents,
    VOTensors,
    QKComponents,
    QKTensors,
)

import torch
import torch.nn as nn
from typing import Tuple, Optional
from torch import Tensor

from src.model_utils import calib_device

from transformers.models.olmoe.modeling_olmoe import OlmoeTopKRouter
from transformers.models.olmoe.modeling_olmoe import OlmoeExperts
from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
import torch.nn.functional as F


HOPE_BALANCED_SAMPLE_RATIO = 0.10


class OlmoeAllExperts(OlmoeExperts):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # ============================================================
        # Existing history
        # ============================================================
        self.mlp_input_history = []
        self.top_k_index_history = []
        self.routing_weights_history = []

        # ============================================================
        # Explainability statistics
        # ============================================================

        self.norms_selected = None
        self.norms_unselected = None
        self.norms_all = None

        self.selected_cosine_similarities = None  ## Shape: [num_experts, num_selected_tokens] ## pairwise cosine similarity between selected experts activations
        self.unselected_cosine_similarities = None  ## shape: [num_experts, num_selected_tokens ] ## pairwise cosine similarity between unselected experts activations
        self.selected_unselected_cosine_similarities = None  ## shape: [num_experts, num_selected_tokens ] ## pairwise cosine similarity between selected and unselected experts activations for each token

        self.reap_score_sum = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )

        self.reap_squared_score_sum = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )

        self.reap_token_count = torch.zeros(
            self.num_experts,
            dtype=torch.long,
            device="cpu",
        )

        self.reap_scores = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )
        self.reap_squared_scores = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )
        self.replaceablity_only_score_sum = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )
        self.replaceability_score_norm_unsquared_sum = torch.zeros(
            self.num_experts, dtype=torch.float64, device="cpu"
        )
        self.replaceablity_amplified_score_sum = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )
        self.replaceablity_only_score = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )
        self.replaceability_score_norm_unsquared = torch.zeros(
            self.num_experts, dtype=torch.float64, device="cpu"
        )
        self.replaceablity_amplified_score = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )
        self.replaceability_score_norm_unsquared_unnormalized = torch.zeros(
            self.num_experts, dtype=torch.float64, device="cpu"
        )
        self.replaceablity_amplified_score_unnormalized = torch.zeros(
            self.num_experts,
            dtype=torch.float64,
            device="cpu",
        )


        self.reap_norms = [[] for _ in range(self.num_experts)]
        self.score_terms = {
            name: [[] for _ in range(self.num_experts)]
            for name in (
                "routing_weights",
                "expert_output_norm",
                "expert_contribution_norm",
                "cosine_coverage",
                "coverage_factor",
                "cosine_redundancy",
                "uniqueness_factor",
                "replaceablity_only_score",
                "replaceability_score_norm_unsquared",
                "replaceablity_amplified_score",
            )
        }
        self.total_token_count = 0
        self.replacement_aware_experts = set()


        self.explainability_calculation_method = "cosine_similarity"  # or "subspace_explainability"

    @torch.no_grad()

    def reset_reap_statistics(self):

        self.reap_score_sum.zero_()
        self.reap_squared_score_sum.zero_()
        self.reap_token_count.zero_()
        self.reap_scores.zero_()
        self.reap_squared_scores.zero_()
        self.replaceablity_only_score_sum.zero_()
        self.replaceability_score_norm_unsquared_sum.zero_()
        self.replaceablity_amplified_score_sum.zero_()
        self.replaceablity_only_score.zero_()
        self.replaceability_score_norm_unsquared.zero_()
        self.replaceablity_amplified_score.zero_()
        self.replaceability_score_norm_unsquared_unnormalized.zero_()
        self.replaceablity_amplified_score_unnormalized.zero_()
        self.reap_norms = [[] for _ in range(self.num_experts)]
        self.score_terms = {
            name: [[] for _ in range(self.num_experts)]
            for name in self.score_terms
        }
        self.total_token_count = 0

    @torch.no_grad()
    def set_replacement_aware_experts(self, experts_to_replace):
        self.replacement_aware_experts = {
            int(expert_idx) for expert_idx in experts_to_replace
        }

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        all_experts_routing_weights: torch.Tensor,
    ) -> torch.Tensor:

        self.total_token_count += hidden_states.shape[0]

        self.mlp_input_history.append(hidden_states.detach().cpu())

        self.top_k_index_history.append(top_k_index.detach().cpu())

        self.routing_weights_history.append(all_experts_routing_weights.detach().cpu())

        final_hidden_states = torch.zeros_like(hidden_states)

        replacement_hidden_states = None

        if self.replacement_aware_experts:


            replacement_hidden_states = torch.zeros_like(hidden_states);

            for expert_idx in self.replacement_aware_experts:

                gate, up = nn.functional.linear(
                    hidden_states,
                    self.gate_up_proj[expert_idx],
                ).chunk(2, dim=-1);

                replacement_hidden = self.act_fn(gate) * up;

                replacement_hidden_states += nn.functional.linear(
                    replacement_hidden,
                    self.down_proj[expert_idx],
                );
        

        

        # ============================================================
        # Build expert mask
        #
        # top_k_index:
        #     [num_tokens, top_k]
        #
        # expert_mask:
        #     [num_experts, top_k, num_tokens]
        # ============================================================
        
        
        
        expert_mask = torch.nn.functional.one_hot(
            top_k_index,
            num_classes=self.num_experts,
        ).permute(2, 1, 0)








        # ============================================================
        # Find experts selected by at least one token
        # ============================================================








        expert_hit = (
            (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).flatten()
        );





        expert_records = [];







        for expert_idx_tensor in expert_hit:
            expert_idx = expert_idx_tensor.item()

            # --------------------------------------------------------
            # Find tokens routed to this expert
            # --------------------------------------------------------
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])

            current_state = hidden_states[token_idx]

            # --------------------------------------------------------
            # Expert forward
            #
            # E_e(x) =
            #     W_down(
            #         act(W_gate(x)) * W_up(x)
            #     )
            # --------------------------------------------------------
            gate, up = nn.functional.linear(
                current_state,
                self.gate_up_proj[expert_idx],
            ).chunk(2, dim=-1)

            expert_hidden_states = self.act_fn(gate) * up

            expert_outputs = nn.functional.linear(
                expert_hidden_states,
                self.down_proj[expert_idx],
            )

            # ========================================================
            # REAP SALIENCY
            #
            # REAP contribution:
            #
            #     pi_e(x) * ||E_e(x)||_2
            #
            # IMPORTANT:
            # expert_outputs is measured BEFORE applying the routing
            # weight. The routing weight is applied explicitly below.
            # ========================================================
            routing_weights = all_experts_routing_weights[
                token_idx,
                expert_idx,
            ]

            expert_output_norm = torch.linalg.vector_norm(
                expert_outputs,
                ord=2,
                dim=-1,
            )

            self.reap_norms[expert_idx].append(expert_output_norm.detach().cpu())

            reap_contribution = routing_weights * expert_output_norm
            ## We use the cosine similarity between the expert output and the MLP output to compute the new reap contribution

            # --------------------------------------------------------
            # Accumulate REAP numerator
            #
            # sum_x pi_e(x) * ||E_e(x)||_2
            # --------------------------------------------------------
            self.reap_score_sum[expert_idx] += (
                reap_contribution.detach().to(torch.float64).sum().cpu()
            )

            self.reap_squared_score_sum[expert_idx] += (
                (routing_weights  * expert_output_norm).square()
                .detach()
                .to(torch.float64)
                .sum()
                .cpu()
            )


            # --------------------------------------------------------
            # Accumulate number of selected tokens
            # --------------------------------------------------------
            self.reap_token_count[expert_idx] += token_idx.numel()

            # ========================================================
            # Normal MoE computation
            # ========================================================
            current_hidden_states = expert_outputs * routing_weights[:, None]

            expert_records.append(
            (
                expert_idx,
                token_idx,
                routing_weights,
                expert_outputs,
                expert_output_norm,
            )
        )

            final_hidden_states.index_add_(
                0,
                token_idx,
                current_hidden_states.to(final_hidden_states.dtype),
            )






        for (expert_idx, token_idx, routing_weights,
            expert_outputs, expert_output_norm) in expert_records:


            final_outputs = final_hidden_states[token_idx]

            expert_contribution = routing_weights[:, None] * expert_outputs

            expert_contribution_norm = torch.linalg.vector_norm(
                expert_contribution,
                ord=2,
                dim=-1,
            )

            # ---------------------------------------------------------
            # Coverage: how much of the expert contribution lies
            # in the final MLP-output direction
            # ---------------------------------------------------------

            cosine_coverage = torch.nn.functional.cosine_similarity(
                expert_contribution.float(),
                final_outputs.float(),
                dim=-1,
            )

            coverage_factor = cosine_coverage**2


            # ---------------------------------------------------------
            # Uniqueness: how much of the expert contribution is
            # NOT represented by the other experts
            # ---------------------------------------------------------

            other_experts_output = final_outputs - expert_contribution

            cosine_redundancy = torch.nn.functional.cosine_similarity(
                expert_contribution.float(),
                other_experts_output.float(),
                dim=-1,
            )

            uniqueness_factor = 1.0 - cosine_redundancy**2

            replaceablity_only_score = (
                expert_contribution_norm**2
                * (uniqueness_factor)
            )
            replaceability_score_norm_unsquared = (
                expert_contribution_norm * uniqueness_factor
            )
            replaceablity_amplified_score = (
                expert_contribution_norm**2
                * uniqueness_factor**4
            )

            self.replaceablity_only_score_sum[expert_idx] += (
                replaceablity_only_score
                .detach()
                .to(torch.float64)
                .sum()
                .cpu()
            )
            self.replaceability_score_norm_unsquared_sum[expert_idx] += (
                replaceability_score_norm_unsquared.detach()
                .to(torch.float64)
                .sum()
                .cpu()
            )
            self.replaceablity_amplified_score_sum[expert_idx] += (
                replaceablity_amplified_score
                .detach()
                .to(torch.float64)
                .sum()
                .cpu()
            )
            score_terms = {
                "routing_weights": routing_weights,
                "expert_output_norm": expert_output_norm,
                "expert_contribution_norm": expert_contribution_norm,
                "cosine_coverage": cosine_coverage,
                "coverage_factor": coverage_factor,
                "cosine_redundancy": cosine_redundancy,
                "uniqueness_factor": uniqueness_factor,
                "replaceablity_only_score": replaceablity_only_score,
                "replaceability_score_norm_unsquared": replaceability_score_norm_unsquared,
                "replaceablity_amplified_score": replaceablity_amplified_score,
            }

            
            for term_name, term_values in score_terms.items():
                self.score_terms[term_name][expert_idx].append(
                    term_values.detach().to(torch.float64).cpu()
                )


        return final_hidden_states   # outside the loop
        

    @torch.no_grad()
    def compute_reap_scores(self):
        """
        Compute the final REAP saliency score for every expert.

        For expert e:

            REAP_e =
                sum_x pi_e(x) * ||E_e(x)||_2
                --------------------------------
                         |X_e|

            REAP_squared_e =
                sum_x pi_e(x) * ||E_e(x)||_2^2
                --------------------------------
                         |X_e|

        Returns:
            torch.Tensor:
                REAP scores with shape [num_experts].
        """

        # Reset in case this method is called more than once.
        self.reap_scores.zero_()
        self.replaceablity_only_score.zero_()
        self.replaceability_score_norm_unsquared.zero_()
        self.replaceablity_amplified_score.zero_()
        self.replaceability_score_norm_unsquared_unnormalized.zero_()
        self.replaceablity_amplified_score_unnormalized.zero_()

        # Do this expert-by-expert rather than using boolean indexing.
        # This avoids triggering torch.nonzero() in problematic
        # meta/fake-tensor contexts.
        for expert_idx in range(self.num_experts):
            count = self.reap_token_count[expert_idx]

            if count.item() > 0:
                self.reap_scores[expert_idx] = self.reap_score_sum[
                    expert_idx
                ] / count.to(torch.float64)
                self.reap_squared_scores[expert_idx] = self.reap_squared_score_sum[
                    expert_idx
                ] / count.to(torch.float64)
                self.replaceablity_only_score[expert_idx] = (
                    self.replaceablity_only_score_sum[
                    expert_idx
                    ]
                    / count.to(torch.float64)
                )
                self.replaceability_score_norm_unsquared[expert_idx] = (
                    self.replaceability_score_norm_unsquared_sum[expert_idx]
                    / count.to(torch.float64)
                )
                self.replaceablity_amplified_score[expert_idx] = (
                    self.replaceablity_amplified_score_sum[expert_idx]
                    / count.to(torch.float64)
                )
                self.replaceability_score_norm_unsquared_unnormalized[expert_idx] = (
                    self.replaceability_score_norm_unsquared_sum[expert_idx]
                )
                self.replaceablity_amplified_score_unnormalized[expert_idx] = (
                    self.replaceablity_amplified_score_sum[expert_idx]
                )
        return self.reap_scores









    @torch.no_grad()
    def get_reap_statistics(self):
        """
        Return all accumulated REAP statistics.

        Returns:
            dict containing:
                score_sum:   [num_experts]
                token_count: [num_experts]
                scores:      [num_experts]
        """

        # Make sure final normalized scores are up to date.
        self.compute_reap_scores()

        norms = [
            torch.cat(expert_norms, dim=0)
            if expert_norms
            else torch.empty(0, dtype=torch.float32)
            for expert_norms in self.reap_norms
        ]

        return {
            "score_sum": self.reap_score_sum.detach().cpu().clone(),
            "squared_score_sum": self.reap_squared_score_sum.detach().cpu().clone(),
            "token_count": self.reap_token_count.detach().cpu().clone(),
            "scores": self.reap_scores.detach().cpu().clone(),
            "scores_squared": self.reap_squared_scores.detach().cpu().clone(),
            "replaceablity_only_score": self.replaceablity_only_score.detach().cpu().clone(),
            "replaceability_score_norm_unsquared": self.replaceability_score_norm_unsquared.detach().cpu().clone(),
            "replaceablity_amplified_score": self.replaceablity_amplified_score.detach().cpu().clone(),
            "replaceability_score_norm_unsquared_unnormalized": self.replaceability_score_norm_unsquared_unnormalized.detach().cpu().clone(),
            "replaceablity_amplified_score_unnormalized": self.replaceablity_amplified_score_unnormalized.detach().cpu().clone(),
            "norms": norms,
            "score_terms": {
                term_name: [
                    torch.cat(expert_terms, dim=0)
                    if expert_terms
                    else torch.empty(0, dtype=torch.float64)
                    for expert_terms in per_expert_terms
                ]
                for term_name, per_expert_terms in self.score_terms.items()
            },
            "cosine_statistics": {
                term_name: [
                    torch.cat(expert_terms, dim=0)
                    if expert_terms
                    else torch.empty(0, dtype=torch.float64)
                    for expert_terms in per_expert_terms
                ]
                for term_name, per_expert_terms in self.score_terms.items()
                if term_name.startswith("cosine_")
                or term_name in ("coverage_factor", "uniqueness_factor")
            },
        }
























class PrunableOlmoeTopKRouter(OlmoeTopKRouter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.experts_to_drop = None;
        self._drop_mask = None;
    def set_experts_to_drop(self, experts_to_drop):
        """Call this instead of setting .experts_to_drop directly —
        precomputes the mask once instead of rebuilding it every forward."""
        self.experts_to_drop = set(getattr(self, "experts_to_drop", None) or set()) | set(
            experts_to_drop
        )
        if self.experts_to_drop:
            mask = torch.zeros(
                self.weight.shape[0], dtype=torch.bool, device=self.weight.device
            )
            mask[list(self.experts_to_drop)] = True
            self._drop_mask = mask
        else:
            self._drop_mask = None
    @torch.no_grad()
    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        if self._drop_mask is not None:
            router_logits = router_logits.masked_fill(self._drop_mask, float("-inf"))
        router_probs = torch.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(
                dim=-1, keepdim=True
            )
        router_top_value = router_top_value.to(router_logits.dtype)


        return router_logits, router_top_value, router_indices























@torch.no_grad()
def drop_experts_in_layer(moe_block, experts_to_drop):
    """Physically remove experts from one OlmoeSparseMoeBlock."""

    router, experts = moe_block.gate, moe_block.experts;

    num_experts = router.weight.shape[0];

    drop = set(int(e) for e in experts_to_drop);

    keep = [e for e in range(num_experts) if e not in drop];

    if len(keep) < router.top_k:
        raise ValueError(
            f"Only {len(keep)} experts would remain, but top_k={router.top_k}"
        )
    
    keep_idx = torch.tensor(keep, device=router.weight.device, dtype=torch.long);

    # print(f"OlMoE adaper: router.weight shape before dropping: {router.weight.shape}")
    ## Set to dtype of original router weight
    router.weight = nn.Parameter(
        router.weight.index_select(0, keep_idx).clone(),
        requires_grad=router.weight.requires_grad,
    ).to(router.weight.dtype)



    print(f"OlMoE adaper: New router weight shape: {router.weight.shape}");

    # print(f"OlMoE adaper: Expert parameters mean before dropping: {experts.gate_up_proj.mean(dim = -1)}, std: {experts.gate_up_proj.std(dim = -1)}");

    for name in ("gate_up_proj", "down_proj"):
        p = getattr(experts, name)
        setattr(
            experts,
            name,
            nn.Parameter(
                p.index_select(0, keep_idx).clone(),  # clone -> frees the old storage
                requires_grad=p.requires_grad,
            ).to(p.dtype),
        )

    # print(f"OlMoE adaper: Expert parameters mean after dropping: {experts.gate_up_proj.mean(dim = -1)}, std: {experts.gate_up_proj.std(dim = -1)}");

    for module in (router, experts, moe_block):
        if hasattr(module, "num_experts"):
            module.num_experts = len(keep);


    
    return keep  # new_idx -> original_idx mapping




























class CustomSparseMoEBlock(OlmoeSparseMoeBlock):

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        batch_size, sequence_length, hidden_dim = hidden_states.shape

        hidden_states = hidden_states.view(-1, hidden_dim)

        all_logits, top_k_weights, top_k_index = self.gate(hidden_states)

        all_probs = torch.nn.functional.softmax(all_logits, dtype=torch.float, dim=-1)

        final_hidden_states = self.experts(
            hidden_states, top_k_index, all_probs
        ).reshape(batch_size, sequence_length, hidden_dim)


        # ## here the first 8 experts weights in all_probs == top_k_weights, you should assert that, you should first sort all_probs and then compare the first 8 experts weights with top_k_weights
        # _, sorted_indices = torch.sort(all_probs, dim=-1, descending=True)

        # ## Let's loop over top_k_index and sort_indices and check if they are the same

        # selected_indices = sorted_indices[:, :num_experts_per_tok]

        # assert torch.equal(
        #     torch.sort(selected_indices, dim=-1).values,
        #     torch.sort(top_k_index, dim=-1).values,
        # ), "Routing indices do not match top-k expert sets"




        return final_hidden_states



















class OLMoEAdapter(ModelAdapter):
    @property
    def arch(self) -> str:
        return "olmoe"

    ## TOTEST
    def get_transformer_blocks(self) -> nn.ModuleList:
        return self.model.model.layers

    ## Check whether it is the hidden_dimesnion or the intermediate size
    ## TOTEST
    def get_n_inner(self) -> int:
        return self.model_config.hidden_size

    def register_hooks(
        self,
        layer_idx,
        block,
        gate_logits,
        experts_activations,
        attention_activations,
        handles,
        logger,
    ):
        ## Here we get a specific layer, so we should extract the expert MLP,...

        handles.append(
            block.mlp.gate.register_forward_hook(
                self._make_gate_hook(layer_idx, gate_logits)
            )
        )  ## 64

        handles.append(
            block.mlp.experts.register_forward_hook(
                self._make_experts_hook(layer_idx, experts_activations)
            )
        )  ## 2048

        handles.append(
            block.self_attn.register_forward_hook(
                self._make_attention_hook(layer_idx, attention_activations)
            )
        )

        ## TODO (Abderraouf): Add manual hooks for internal layers.

        # handles.append(block.mlp.experts.down_proj.register_forward_hook(self._make_down_proj_hook(layer_idx, down_activations))); ## 2048

    def on_batch_end_step(self, layer_idx, x_in, cov_x_list):
        cov_x_list[layer_idx] += torch.sum(x_in.mT @ x_in, dim=0).to(
            device=calib_device
        )

    def get_mlp_components(self, layer_idx: int) -> MLPComponents:
        block = self.get_transformer_blocks()[layer_idx]
        return MLPComponents(block=block, up_proj=block.fc1, down_proj=block.fc2)

    ## DONE
    def get_mlp_tensors(
        self, layer_idx: int, expert_idx: int | None = None
    ) -> MLPTensors:
        mlp_block = self.get_transformer_blocks()[layer_idx].mlp
        ## We have here three projection layers: gate, gate_up_proj, down_proj

        assert expert_idx is not None, "expert_idx must be provided for OLMoE models"

        return MLPTensors(
            up_proj=mlp_block.experts.gate_up_proj[expert_idx],
            down_proj=mlp_block.experts.down_proj[expert_idx],
            gate_proj=mlp_block.gate.weight,
        )

    # def gate_weights(self, layer_idx: int) -> Optional[torch.Tensor]:
    #     block = self.get_transformer_blocks()[layer_idx];

    #     if hasattr(block, "gate_proj"):
    #         return block.gate_proj.weight
    #     else:
    #         return None

    def get_vo_components(
        self, layer_idx: int, expert_idx: int | None = None
    ) -> VOComponents:
        block = self.get_transformer_blocks()[layer_idx]
        return VOComponents(
            block=block,
            v_proj=block.self_attn.v_proj,
            o_proj=block.self_attn.out_proj,
        )

    def get_vo_tensors(
        self, layer_idx: int, expert_idx: int | None = None
    ) -> VOTensors:
        block = self.get_transformer_blocks()[layer_idx]
        return VOTensors(
            v_proj=block.self_attn.v_proj.weight,
            o_proj=block.self_attn.out_proj.weight,
        )

    def get_qk_components(
        self, layer_idx: int, expert_idx: int | None = None
    ) -> QKComponents:
        block = self.get_transformer_blocks()[layer_idx]
        return QKComponents(
            block=block,
            query_proj=block.self_attn.q_proj,
            key_proj=block.self_attn.k_proj,
        )

    def get_qk_tensors(
        self, layer_idx: int, expert_idx: int | None = None
    ) -> QKTensors:
        block = self.get_transformer_blocks()[layer_idx]
        return QKTensors(
            query_proj=block.self_attn.q_proj.weight,
            key_proj=block.self_attn.k_proj.weight,
        )

    def replace_mlp_layers(
        self,
        layer_idx: int,
        new_up: nn.Module,
        new_down: nn.Module,
        new_gate: Optional[nn.Module] = None,
        expert_idx: Optional[int] = None,
    ) -> None:
        block = self.get_transformer_blocks()[layer_idx]
        block.fc1 = new_up
        block.fc2 = new_down

    def get_attn_components(self, layer_idx: int) -> AttentionComponents:
        block = self.get_transformer_blocks()[layer_idx]
        return AttentionComponents(
            block=block,
            q_proj=block.self_attn.q_proj,
            k_proj=block.self_attn.k_proj,
            v_proj=block.self_attn.v_proj,
            o_proj=block.self_attn.out_proj,
        )

    def replace_attn_layers(
        self,
        layer_idx: int,
        new_q: Optional[nn.Module],
        new_k: Optional[nn.Module],
        new_v: Optional[nn.Module],
        new_o: Optional[nn.Module],
    ) -> None:
        block = self.get_transformer_blocks()[layer_idx]
        if new_q is not None:
            block.self_attn.q_proj = new_q
        if new_k is not None:
            block.self_attn.k_proj = new_k
        if new_v is not None:
            block.self_attn.v_proj = new_v
        if new_o is not None:
            block.self_attn.out_proj = new_o

    def get_qk_weights(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        block = self.get_transformer_blocks()[layer_idx]
        W_q = block.self_attn.q_proj.weight
        W_k = block.self_attn.k_proj.weight
        return W_q, W_k

    def get_vo_weights(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        block = self.get_transformer_blocks()[layer_idx]
        W_v = block.self_attn.v_proj.weight
        W_o = block.self_attn.out_proj.weight
        return W_v, W_o

    def replace_OMoEExperts(self, layer_idx, saving_path=None, explainability_calculation_method="cosine_similarity"):
        block = self.get_transformer_blocks()[layer_idx]

        device = block.mlp.experts.gate_up_proj.device

        dtype = block.mlp.experts.gate_up_proj.dtype

        old_sd = block.mlp.experts.state_dict()

        with torch.device("meta"):
            OlmoeAllExpertsLayer = OlmoeAllExperts(self.model.config)

        OlmoeAllExpertsLayer.load_state_dict(old_sd, assign=True, strict=True)

        OlmoeAllExpertsLayer.to(device=device, dtype=dtype)

        OlmoeAllExpertsLayer.layer_idx = layer_idx
        OlmoeAllExpertsLayer.saving_path = saving_path
        OlmoeAllExpertsLayer.explainability_calculation_method = explainability_calculation_method;

        for key, old_tensor in old_sd.items():
            assert torch.equal(old_tensor, OlmoeAllExpertsLayer.state_dict()[key])
        del old_sd

        # Replace the SAME attribute name the forward pass actually uses,
        # so the old module is dropped, not kept alongside the new one.
        del block.mlp.experts
        block.mlp.experts = OlmoeAllExpertsLayer

        torch.cuda.empty_cache()

    # def replace_router(self, experts_set_to_replace, layer_idx):
    #     block = self.get_transformer_blocks()[layer_idx]
    #     old_router = block.mlp.gate
    #     old_state = old_router.state_dict()  # references the same tensors as old_router

    #     with torch.device("meta"):
    #         prunable_router = PrunableOlmoeTopKRouter(self.model.config)

    #     prunable_router.load_state_dict(old_state, assign=True)
    #     prunable_router.experts_to_drop = experts_set_to_replace
    #     block.mlp.gate = prunable_router  # old_router is now unreachable via block

    #     if __debug__:
    #         new_state = prunable_router.state_dict()
    #         assert old_state.keys() == new_state.keys()
    #         assert all(torch.equal(old_state[k], new_state[k]) for k in old_state)

    #     # Drop references to the old module so it (the wrapper, not the shared
    #     # tensors) can be garbage-collected.
    #     del old_state, old_router
    #     if torch.cuda.is_available():
    #         torch.cuda.empty_cache()

    #     return prunable_router

    def replace_router(self, experts_set_to_replace, layer_idx):
        block = self.get_transformer_blocks()[layer_idx]
        router = block.mlp.gate

        router.__class__ = PrunableOlmoeTopKRouter
        router.set_experts_to_drop(experts_set_to_replace)

        return router

    def calibrate_model(
        self,
        n_samples: int,
        batch_size: int,
        target_layers: list[int],
        dataset="wikitext",
    ):
        raise NotImplementedError("custom calibrate model not impl for OPT")

    def compute_layer_energy(
        self, layer_idx: int, Ca: Tensor | None = None
    ) -> MLPTensors:
        raise NotImplementedError("compute_layer_energy not imp for OPT")
