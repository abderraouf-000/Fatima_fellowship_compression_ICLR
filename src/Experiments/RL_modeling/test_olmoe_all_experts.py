

import torch
import torch.nn as nn
from src.adapters.OLMoEAdapter import OlmoeAllExperts
from transformers.models.olmoe.configuration_olmoe import OlmoeConfig



def test_olmoe_all_experts():

    """
    Test that OlmoeAllExperts:

    1. Produces the same sparse MoE output as the reference computation.
    2. Evaluates every expert on every token.
    3. Stores routing scores correctly.
    4. Stores expert activation norms correctly.
    5. Computes one subspace-contribution value per expert.
    """

    torch.manual_seed(42)

    # ============================================================
    # Tiny synthetic configuration
    # ============================================================

    num_tokens = 8






    config = OlmoeConfig()

    # ============================================================
    # Create model
    # ============================================================
    print(f"Creating OlmoeAllExperts module... with Config{config}");
    
    model = OlmoeAllExperts(config)

    model.eval()

    # ============================================================
    # Synthetic inputs
    # ============================================================

    hidden_states = torch.randn(
        num_tokens,
        config.hidden_size,
    )

    # ------------------------------------------------------------
    # Create top-k routing indices
    # ------------------------------------------------------------

    top_k_index = torch.empty(
        num_tokens,
        config.num_experts_per_tok,
        dtype=torch.long,
    )

    for k in range(config.num_experts_per_tok):
        top_k_index[:, k] = torch.randint(
            0,
            config.num_experts,
            (num_tokens,),
        )

    # # Make sure the k selected experts are different
    for t in range(num_tokens):
        for k in range(1, config.num_experts_per_tok):
            if top_k_index[t, k] == top_k_index[t, 0]:
                top_k_index[t, k] = (
                    top_k_index[t, k] + 1
                ) % config.num_experts

    # ------------------------------------------------------------
    # Full routing probability distribution
    #
    # [num_tokens, num_experts]
    # ------------------------------------------------------------

    router_logits = torch.randn(
        num_tokens,
        config.num_experts,
    )

    all_experts_routing_weights = torch.softmax(
        router_logits,
        dim=-1,
    )

    # ============================================================
    # Forward pass
    # ============================================================

    output = model(
        hidden_states=hidden_states,
        top_k_index=top_k_index,
        all_experts_routing_weights=all_experts_routing_weights,
    )

    # ============================================================
    # Test 1: output shape
    # ============================================================

    assert output.shape == (
        num_tokens,
        config.hidden_size,
    );

    # ============================================================
    # Test 2: routing scores were stored correctly
    # ============================================================

    assert model.routing_scores is not None

    assert model.routing_scores.shape == (
        num_tokens,
        config.num_experts,
    )

    torch.testing.assert_close(
        model.routing_scores,
        all_experts_routing_weights,
    )

    # ============================================================
    # Test 3: activation norms exist for EVERY
    #         token/expert pair
    # ============================================================

    assert model.expert_output_norms is not None

    assert model.expert_output_norms.shape == (
        num_tokens,
        config.num_experts,
    )

    # Every expert should have an activation norm for every token.
    assert torch.all(
        model.expert_output_norms >= 0
    )

    # ============================================================
    # Test 4: every expert has a contribution result
    # ============================================================

    assert len(
        model.routing_weight_to_contribution
    ) == config.num_experts

    for expert_idx in range(config.num_experts):

        assert expert_idx in (
            model.routing_weight_to_contribution
        )

        contribution = (
            model.routing_weight_to_contribution[
                expert_idx
            ]
        )

        assert contribution is not None


    # ============================================================
    # Test 5: manually verify expert activation norm
    #
    # Pick one expert and recompute it independently.
    # ============================================================

    expert_idx = 0

    gate, up = nn.functional.linear(
        hidden_states,
        model.gate_up_proj[expert_idx],
    ).chunk(2, dim=-1)

    intermediate = (
        model.act_fn(gate) * up
    )

    expected_expert_output = nn.functional.linear(
        intermediate,
        model.down_proj[expert_idx],
    )

    expected_norm = expected_expert_output.norm(
        p=2,
        dim=-1,
    )

    torch.testing.assert_close(
        model.expert_output_norms[:, expert_idx],
        expected_norm,
    )

    # ============================================================
    # Test 6: verify sparse MoE output manually
    # ============================================================

    expected_final_output = torch.zeros_like(
        hidden_states
    )

    for token_idx in range(num_tokens):

        for k in range(config.num_experts_per_tok):

            expert_idx = top_k_index[
                token_idx,
                k,
            ].item()

            # Expert forward
            gate, up = nn.functional.linear(
                hidden_states[token_idx:token_idx + 1],
                model.gate_up_proj[expert_idx],
            ).chunk(2, dim=-1)

            intermediate = (
                model.act_fn(gate) * up
            )

            expert_output = nn.functional.linear(
                intermediate,
                model.down_proj[expert_idx],
            )

            # Router weight
            routing_weight = (
                all_experts_routing_weights[
                    token_idx,
                    expert_idx,
                ]
            )

            expected_final_output[
                token_idx
            ] += (
                routing_weight * expert_output[0]
            )

    torch.testing.assert_close(
        output,
        expected_final_output,
        rtol=1e-4,
        atol=1e-5,
    )


if __name__ == "__main__":
    test_olmoe_all_experts()
    # test_unselected_expert_is_analyzed()

    print("All tests passed!")