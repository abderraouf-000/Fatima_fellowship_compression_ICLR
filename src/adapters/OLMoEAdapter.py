from src.Experiments.RL_modeling.subspace_contribution import (
    activation_subspace_explained,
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
from torch import Tensor, device

from src.model_utils import calib_device

from transformers.models.olmoe.modeling_olmoe import OlmoeTopKRouter
from transformers.models.olmoe.modeling_olmoe import OlmoeExperts
from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock
import torch.nn.functional as F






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
        self.explainability_selected = None
        self.explainability_unselected = None
        self.explainability_all = None

        self.norms_selected = None
        self.norms_unselected = None
        self.norms_all = None

        self.selected_cosine_similarities = None ## Shape: [num_experts, num_selected_tokens] ## pairwise cosine similarity between selected experts activations
        self.unselected_cosine_similarities = None ## shape: [num_experts, num_selected_tokens ] ## pairwise cosine similarity between unselected experts activations
        self.selected_unselected_cosine_similarities = None ## shape: [num_experts, num_selected_tokens ] ## pairwise cosine similarity between selected and unselected experts activations for each token



        # ============================================================
        # REAP statistics
        #
        # For each expert e:
        #
        # reap_score_sum[e]
        #     = sum_{x in X_e} pi_e(x) * ||E_e(x)||_2
        #
        # reap_token_count[e]
        #     = |X_e|
        #
        # Final:
        #
        # reap_scores[e]
        #     = reap_score_sum[e] / reap_token_count[e]
        #
        # Keep these on CPU because they are only statistics.
        # ============================================================
        self.reap_score_sum = torch.zeros(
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

        self.reap_norms = [[] for _ in range(self.num_experts)]




    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        all_experts_routing_weights: torch.Tensor,
    ) -> torch.Tensor:

        # ============================================================
        # Track input hidden states and top-k expert choices
        # ============================================================
        self.mlp_input_history.append(
            hidden_states.detach().cpu()
        )

        self.top_k_index_history.append(
            top_k_index.detach().cpu()
        )

        self.routing_weights_history.append(
            all_experts_routing_weights.detach().cpu()
        )

        # ============================================================
        # Output buffer
        # ============================================================
        final_hidden_states = torch.zeros_like(hidden_states)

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
            expert_mask.sum(dim=(-1, -2)) > 0
        ).nonzero(as_tuple=False).flatten()

        # ============================================================
        # Process each active expert
        # ============================================================
        for expert_idx_tensor in expert_hit:

            expert_idx = expert_idx_tensor.item()

            # --------------------------------------------------------
            # Find tokens routed to this expert
            # --------------------------------------------------------
            top_k_pos, token_idx = torch.where(
                expert_mask[expert_idx]
            )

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

            expert_hidden_states = (
                self.act_fn(gate) * up
            )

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

            self.reap_norms[expert_idx].append(
                expert_output_norm.detach().cpu()
            )


            reap_contribution = (
                routing_weights * expert_output_norm
            )

            # --------------------------------------------------------
            # Accumulate REAP numerator
            #
            # sum_x pi_e(x) * ||E_e(x)||_2
            # --------------------------------------------------------
            self.reap_score_sum[expert_idx] += (
                reap_contribution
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
            current_hidden_states = (
                expert_outputs
                * routing_weights[:, None]
            )

            final_hidden_states.index_add_(
                0,
                token_idx,
                current_hidden_states.to(
                    final_hidden_states.dtype
                ),
            )

        return final_hidden_states



    @torch.no_grad()
    def compute_reap_scores(self):
        """
        Compute the final REAP saliency score for every expert.

        For expert e:

            REAP_e =
                sum_x pi_e(x) * ||E_e(x)||_2
                --------------------------------
                         |X_e|

        Returns:
            torch.Tensor:
                REAP scores with shape [num_experts].
        """

        # Reset in case this method is called more than once.
        self.reap_scores.zero_()

        # Do this expert-by-expert rather than using boolean indexing.
        # This avoids triggering torch.nonzero() in problematic
        # meta/fake-tensor contexts.
        for expert_idx in range(self.num_experts):

            count = self.reap_token_count[expert_idx]

            if count.item() > 0:
                self.reap_scores[expert_idx] = (
                    self.reap_score_sum[expert_idx]
                    / count.to(torch.float64)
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
            "token_count": self.reap_token_count.detach().cpu().clone(),
            "scores": self.reap_scores.detach().cpu().clone(),
            "norms": norms,
        }




















    @torch.no_grad()
    def compute_expert_contribution_scores(
        self,
        mlp_activations: torch.Tensor,
        rank: int = 8,
        device=None,
        chunk_size: int = 2056,
    ):

        
        if len(self.mlp_input_history) == 0:
            raise RuntimeError("No MLP inputs were collected.")

        all_mlp_inputs = torch.cat(self.mlp_input_history, dim=0);


        all_top_k_indices = torch.cat(self.top_k_index_history, dim=0)

        all_routing_weights = torch.cat(
            self.routing_weights_history,
            dim=0
        )


        if device is None:
            device = self.gate_up_proj.device

        mlp_activations = mlp_activations.to(device)

        num_tokens = mlp_activations.shape[0];


        # Make sure everything is token-aligned.
        if all_mlp_inputs.shape[0] != num_tokens:
            raise ValueError(
                f"Token mismatch: mlp_activations has {num_tokens} tokens, "
                f"but mlp_input_history has {all_mlp_inputs.shape[0]} tokens."
            )

        if all_top_k_indices.shape[0] != num_tokens:
            raise ValueError(
                f"Token mismatch: mlp_activations has {num_tokens} tokens, "
                f"but top_k_index_history has {all_top_k_indices.shape[0]} tokens."
            )

        if all_routing_weights.shape[0] != num_tokens:
            raise ValueError(
                f"Token mismatch: mlp_activations has {num_tokens} tokens, "
                f"but routing_weights_history has "
                f"{all_routing_weights.shape[0]} tokens."
            )


        # ---------------------------------------------------------
        # Three separate scores for every expert
        # ---------------------------------------------------------
        selected_explainability = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )


        weighted_selected_explainability = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )

        unselected_explainability = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        );



        all_explainability = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )




        selected_norms = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )

        unselected_norms = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )

        all_norms = torch.full(
            (self.num_experts,),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )





        # Pairwise cosine-similarity matrices.
        # Rows/columns correspond to expert indices.
        #
        # 1) both selected:      tokens where i AND j are selected
        # 2) both unselected:    tokens where i AND j are unselected
        # 3) mixed:              tokens where exactly one of i/j is selected
        selected_pairwise_cosine = torch.full(
            (self.num_experts, self.num_experts),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )

        unselected_pairwise_cosine = torch.full(
            (self.num_experts, self.num_experts),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )

        mixed_pairwise_cosine = torch.full(
            (self.num_experts, self.num_experts),
            float("nan"),
            device=device,
            dtype=torch.float32,
        )

        # We need the output of every expert on the same tokens in order
        # to compute pairwise cosine similarities after the expert loop.
        # Outputs are kept on CPU to reduce GPU memory pressure.
        all_expert_outputs_cpu = []



        selected_masks_for_cosine_similarity_calculation = torch.full(
            (self.num_experts,num_tokens),
            False,
            device=device,
            dtype=torch.bool,
        )
        unselected_masks_for_cosine_similarity_calculation = torch.full(
            (self.num_experts,num_tokens),
            False,
            device=device,
            dtype=torch.bool,
        )







        for expert_idx in range(self.num_experts):


            print(
                f"Computing expert {expert_idx + 1}/{self.num_experts}"
            )


            selected_mask = (
                (all_top_k_indices == expert_idx)
                .any(dim=-1)
            )




            expert_routing_weights = all_routing_weights[
                :, expert_idx
            ].to(device)


            unselected_mask = ~selected_mask;


            num_selected = selected_mask.sum().item();


            num_unselected = unselected_mask.sum().item();

            print(
                f"  Selected:   {num_selected:,} "
                f"({100.0 * num_selected / num_tokens:.2f}%)"
            )
            print(
                f"  Unselected: {num_unselected:,} "
                f"({100.0 * num_unselected / num_tokens:.2f}%)"
            )



            expert_outputs = []



            for start in range(0, num_tokens, chunk_size):


                end = min(start + chunk_size, num_tokens)


                current_input = all_mlp_inputs[start:end].to(device)



                gate, up = nn.functional.linear(
                    current_input,
                    self.gate_up_proj[expert_idx],
                ).chunk(2, dim=-1)



                intermediate = self.act_fn(gate) * up



                expert_output = nn.functional.linear(
                    intermediate,
                    self.down_proj[expert_idx],
                )

                

                # Keep chunks on CPU to limit GPU memory.
                expert_outputs.append(
                    expert_output.cpu()
                )



            expert_outputs = torch.cat(
                expert_outputs,
                dim=0,
            ).to(device)



            # ---------------------------------------------------------
            # 3. Explainability on SELECTED tokens
            # ---------------------------------------------------------

            if num_selected > 0:

                selected_mlp = mlp_activations[selected_mask]

                selected_expert = expert_outputs[selected_mask]

                selected_weights = expert_routing_weights[selected_mask]

                print("Selected shapes:", selected_mlp.shape, selected_expert.shape, selected_weights.shape)

                selected_masks_for_cosine_similarity_calculation[expert_idx] = selected_mask;

                score_selected, _ , _ = activation_subspace_explained(
                    MLP_activations=selected_mlp,
                    Expert_activations=selected_expert,
                    rank=rank,
                )

                weighted_score_selected, _ , _ = activation_subspace_explained(
                    MLP_activations=selected_mlp,
                    Expert_activations=selected_expert,
                    rank=rank,
                    weights=selected_weights,
                )                

                print("Weighted selected score:", weighted_score_selected)
                print("Selected score:", score_selected)

                selected_explainability[expert_idx] = score_selected;


                weighted_selected_explainability[expert_idx] = weighted_score_selected;


                selected_norms[expert_idx] = (
                    selected_expert.norm(p=2, dim=-1).mean()
                )

                print("Selected norms:", selected_norms[expert_idx]);

                # Pairwise cosine similarities are computed after all experts
                # have been evaluated, because they must be compared on the
                # exact same tokens.   





            

            # ---------------------------------------------------------
            # 4. Explainability on UNSELECTED tokens
            # ---------------------------------------------------------
            if num_unselected > 0:

                unselected_mlp = mlp_activations[unselected_mask];


                unselected_expert = expert_outputs[unselected_mask];


                unselected_norms[expert_idx] = (
                    unselected_expert.norm(p=2, dim=-1).mean()
                )
    
                unselected_masks_for_cosine_similarity_calculation[expert_idx] = unselected_mask

                print("Unselected norms:", unselected_norms[expert_idx]);


                score_unselected, _, _ = activation_subspace_explained(
                    MLP_activations=unselected_mlp,
                    Expert_activations=unselected_expert,
                    rank=rank,
                )



                unselected_explainability[expert_idx] = score_unselected



            # ---------------------------------------------------------
            # 5. Explainability on ALL tokens
            # ---------------------------------------------------------
            score_all, _, _ = activation_subspace_explained(
                MLP_activations=mlp_activations,
                Expert_activations=expert_outputs,
                rank=rank,
            )

            all_explainability[expert_idx] = score_all

            all_norms[expert_idx] = (
                expert_outputs.norm(p=2, dim=-1).mean()
            )
            print("All norms:", all_norms[expert_idx])

            # Keep a CPU copy for pairwise comparisons with other experts.
            all_expert_outputs_cpu.append(expert_outputs.detach().cpu())

            del expert_outputs


        # ---------------------------------------------------------
        # Pairwise cosine similarity: three routing cases
        # ---------------------------------------------------------
        #
        # Important: cosine similarity is computed between raw expert
        # activations on the SAME token. This measures directional
        # alignment/interference independently of activation magnitude.
        #
        # Case 1: both selected
        # Case 2: both unselected
        # Case 3: exactly one selected and one unselected
        #
        # The result is an [num_experts x num_experts] symmetric matrix
        # for each case.
        # ---------------------------------------------------------

        for i in range(self.num_experts):
            # Diagonal for selected-selected and unselected-unselected:
            # an expert compared with itself has cosine similarity 1.
            if selected_masks_for_cosine_similarity_calculation[i].any():
                selected_pairwise_cosine[i, i] = 1.0

            if unselected_masks_for_cosine_similarity_calculation[i].any():
                unselected_pairwise_cosine[i, i] = 1.0

            for j in range(i + 1, self.num_experts):
                output_i = all_expert_outputs_cpu[i].to(device)
                output_j = all_expert_outputs_cpu[j].to(device)

                selected_i = selected_masks_for_cosine_similarity_calculation[i]
                selected_j = selected_masks_for_cosine_similarity_calculation[j]

                unselected_i = unselected_masks_for_cosine_similarity_calculation[i]
                unselected_j = unselected_masks_for_cosine_similarity_calculation[j]

                # -----------------------------------------------------
                # 1. BOTH SELECTED
                # -----------------------------------------------------
                both_selected = selected_i & selected_j

                if both_selected.any():
                    cos = nn.functional.cosine_similarity(
                        output_i[both_selected],
                        output_j[both_selected],
                        dim=-1,
                    ).mean()

                    selected_pairwise_cosine[i, j] = cos
                    selected_pairwise_cosine[j, i] = cos

                # -----------------------------------------------------
                # 2. BOTH UNSELECTED
                # -----------------------------------------------------
                both_unselected = unselected_i & unselected_j

                if both_unselected.any():
                    cos = nn.functional.cosine_similarity(
                        output_i[both_unselected],
                        output_j[both_unselected],
                        dim=-1,
                    ).mean()

                    unselected_pairwise_cosine[i, j] = cos
                    unselected_pairwise_cosine[j, i] = cos

                # -----------------------------------------------------
                # 3. MIXED: ONE SELECTED, ONE UNSELECTED
                # -----------------------------------------------------
                mixed = selected_i ^ selected_j

                if mixed.any():
                    cos = nn.functional.cosine_similarity(
                        output_i[mixed],
                        output_j[mixed],
                        dim=-1,
                    ).mean()

                    mixed_pairwise_cosine[i, j] = cos
                    mixed_pairwise_cosine[j, i] = cos

                # We no longer need these two tensors on GPU for this pair.
                del output_i, output_j

        # Move pairwise results to CPU, consistent with the other stored
        # analysis results.
        self.selected_pairwise_cosine = selected_pairwise_cosine.cpu()
        self.unselected_pairwise_cosine = unselected_pairwise_cosine.cpu()
        self.mixed_pairwise_cosine = mixed_pairwise_cosine.cpu()

        # ---------------------------------------------------------
        # Store separately
        # ---------------------------------------------------------
        self.explainability_selected = (
            selected_explainability.cpu()
        )

        self.explainability_unselected = (
            unselected_explainability.cpu()
        )

        self.weighted_selected_explainability = (
            weighted_selected_explainability.cpu()
        )

        self.explainability_all = (
            all_explainability.cpu()
        )

        self.selected_norms = selected_norms.cpu()
        self.unselected_norms = unselected_norms.cpu()
        self.all_norms = all_norms.cpu()

        return (
            self.explainability_selected,
            self.weighted_selected_explainability,
            self.explainability_unselected,
            self.explainability_all,
            self.selected_norms,
            self.unselected_norms,
            self.all_norms,
            self.selected_pairwise_cosine,
            self.unselected_pairwise_cosine,
            self.mixed_pairwise_cosine,
        );

















# class OlmoeAllExperts(OlmoeExperts):
#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)

#         # Store the input to the MoE for every calibration batch.
#         #
#         # Each element:
#         #   [num_tokens, hidden_dim]
#         #
#         # After calibration:
#         #   [total_tokens, hidden_dim]

#         # self.reap_saliency_score = []

#         self.mlp_input_history = []

#         self.expert_contribution_scores = None

#     def forward(
#         self,
#         hidden_states: torch.Tensor,
#         top_k_index: torch.Tensor,
#         all_experts_routing_weights: torch.Tensor,
#     ) -> torch.Tensor:
#         self.mlp_input_history.append(hidden_states.detach().cpu())

#         final_hidden_states = torch.zeros_like(hidden_states)

#         with torch.no_grad():
#             expert_mask = torch.nn.functional.one_hot(
#                 top_k_index,
#                 num_classes=self.num_experts,
#             )

#             expert_mask = expert_mask.permute(2, 1, 0)

#             expert_hit = (
#                 (expert_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).flatten()
#             )

#         for expert_idx in expert_hit:
#             top_k_pos, token_idx = torch.where(expert_mask[expert_idx])

#             current_state = hidden_states[token_idx]

#             gate, up = nn.functional.linear(
#                 current_state,
#                 self.gate_up_proj[expert_idx],
#             ).chunk(2, dim=-1)

#             current_hidden_states = self.act_fn(gate) * up

#             current_hidden_states = nn.functional.linear(
#                 current_hidden_states,
#                 self.down_proj[expert_idx],
#             )

#             current_hidden_states *= all_experts_routing_weights[
#                 token_idx,
#                 expert_idx,
#                 None,
#             ]

#             final_hidden_states.index_add_(
#                 0,
#                 token_idx,
#                 current_hidden_states.to(final_hidden_states.dtype),
#             )

#         return final_hidden_states

#     @torch.no_grad()
#     def compute_expert_contribution_scores(
#         self,
#         mlp_activations: torch.Tensor,
#         rank: int = 8,
#         device=None,
#         chunk_size: int = 2056,
#     ):
#         if len(self.mlp_input_history) == 0:
#             raise RuntimeError("No MLP inputs were collected.")

#         all_mlp_inputs = torch.cat(
#             self.mlp_input_history,
#             dim=0,
#         )

#         print(f"MLP inputs collected: {all_mlp_inputs.shape}")

#         if device is None:
#             device = self.gate_up_proj.device

#         mlp_activations = mlp_activations.to(device)

#         expert_contribution_scores = torch.zeros(
#             self.num_experts,
#             device=device,
#             dtype=torch.float32,
#         )

#         for expert_idx in range(self.num_experts):
#             print(f"Computing expert {expert_idx + 1}/{self.num_experts}")

#             expert_outputs = []

#             for start in range(
#                 0,
#                 all_mlp_inputs.shape[0],
#                 chunk_size,
#             ):
#                 end = min(
#                     start + chunk_size,
#                     all_mlp_inputs.shape[0],
#                 )

#                 current_input = all_mlp_inputs[start:end].to(device)

#                 gate, up = nn.functional.linear(
#                     current_input,
#                     self.gate_up_proj[expert_idx],
#                 ).chunk(2, dim=-1)

#                 intermediate_activation = self.act_fn(gate) * up

#                 expert_output = nn.functional.linear(
#                     intermediate_activation,
#                     self.down_proj[expert_idx],
#                 )

#                 expert_outputs.append(expert_output.cpu())

#             expert_outputs = torch.cat(
#                 expert_outputs,
#                 dim=0,
#             ).to(device)

#             expert_contribution, _, _ = activation_subspace_explained(
#                 MLP_activations=mlp_activations,
#                 Expert_activations=expert_outputs,
#                 rank=rank,
#             )

#             expert_contribution_scores[expert_idx] = expert_contribution

#             del expert_outputs

#         self.expert_contribution_scores = expert_contribution_scores.cpu()

#         return self.expert_contribution_scores












# class PrunableOlmoeTopKRouter(OlmoeTopKRouter):
#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.experts_to_drop = None
#         self._drop_bias = None  # precomputed additive bias, cached

#     def set_experts_to_drop(self, experts_to_drop):
#         """Call this instead of setting .experts_to_drop directly —
#         precomputes an additive bias once instead of rebuilding it every
#         forward. Unlike a uniform -inf mask, each dropped expert gets a
#         distinct large-negative value, so torch.topk never has to resolve
#         a huge tied block (which is what made higher pruning % slower)."""
#         self.experts_to_drop = experts_to_drop

#         if experts_to_drop:
#             drop_idx = sorted(experts_to_drop)
#             bias = torch.zeros(
#                 self.weight.shape[0], dtype=torch.float32, device=self.weight.device
#             )
#             # Far below any realistic logit, but each entry is unique so
#             # there's no bit-identical tied block for topk to choke on.
#             base = -1e4
#             for rank, idx in enumerate(drop_idx):
#                 bias[idx] = base - rank * 1e-2
#             self._drop_bias = bias
#         else:
#             self._drop_bias = None

#     @torch.no_grad()
#     def forward(self, hidden_states):
#         hidden_states = hidden_states.reshape(-1, self.hidden_dim)
#         router_logits = F.linear(hidden_states, self.weight)

#         if self._drop_bias is not None:
#             router_logits = router_logits + self._drop_bias.to(router_logits.dtype)

#         router_probs = torch.softmax(router_logits, dtype=torch.float, dim=-1)
#         router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)

#         if self.norm_topk_prob:
#             router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)

#         router_top_value = router_top_value.to(router_logits.dtype)
#         return router_logits, router_top_value, router_indices



























class PrunableOlmoeTopKRouter(OlmoeTopKRouter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.experts_to_drop = None
        self._drop_mask = None  # precomputed boolean mask, cached

    def set_experts_to_drop(self, experts_to_drop):
        """Call this instead of setting .experts_to_drop directly —
        precomputes the mask once instead of rebuilding it every forward."""
        self.experts_to_drop = experts_to_drop

        if experts_to_drop:
            mask = torch.zeros(self.weight.shape[0], dtype=torch.bool, device=self.weight.device)
            mask[list(experts_to_drop)] = True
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
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)

        router_top_value = router_top_value.to(router_logits.dtype)
        return router_logits, router_top_value, router_indices


















## Do not forget to copy the weights to the new module.


class CustomSparseMoEBlock(OlmoeSparseMoeBlock):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape

        hidden_states = hidden_states.view(-1, hidden_dim)

        all_logits, top_k_weights, top_k_index = self.gate(hidden_states)

        num_experts_per_tok = top_k_index.shape[-1]
        ## apply softmax to all_logits to get the routing probabilities for all experts

        all_probs = torch.nn.functional.softmax(all_logits, dtype=torch.float, dim=-1)

        ## here the first 8 experts weights in all_probs == top_k_weights, you should assert that, you should first sort all_probs and then compare the first 8 experts weights with top_k_weights
        _, sorted_indices = torch.sort(all_probs, dim=-1, descending=True)

        ## Let's loop over top_k_index and sort_indices and check if they are the same

        selected_indices = sorted_indices[:, :num_experts_per_tok]

        assert torch.equal(
            torch.sort(selected_indices, dim=-1).values,
            torch.sort(top_k_index, dim=-1).values,
        ), "Routing indices do not match top-k expert sets"

        final_hidden_states = self.experts(
            hidden_states, top_k_index, all_probs
        ).reshape(batch_size, sequence_length, hidden_dim)

        ## check if the final_hidden_states is None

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





    def replace_OMoEExperts(self, layer_idx, saving_path=None):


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
