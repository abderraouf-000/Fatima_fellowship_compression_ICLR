"""CPU-only tests on real tiny Lfm2MoeForCausalLM, no pretrained downloads."""

import copy
import json

import pytest
import torch
from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

from src.mixed_domain_pruning.lfm_scoring import (
    LfmScoreCollector,
    apply_lfm_pruning,
    build_pruning_masks,
    contribution_scores,
)

PROVENANCE = {"model_revision": "random-test-only", "token_manifest": "fixed-test-tokens"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("remove_count", [2, 4])
@pytest.mark.parametrize("use_bias", [True, False])
def test_mask_matches_physically_sliced_native_experts(model, inputs, dtype, remove_count, use_bias):
    """Independent native-router reference, including cached autoregressive decode.

    Tiny random weights only: this checks implementation, not pretrained quality.
    The reference removes gate rows, bias entries and expert tensors physically;
    it never invokes the custom masked router.
    """
    model = model.to(dtype=dtype)
    masks = {}
    for index in (2, 3):
        block = model.model.layers[index].feed_forward
        block.use_expert_bias = use_bias
        block.expert_bias.copy_(torch.linspace(-0.03, 0.03, 8))
        masks[index] = tuple(([0, 3, 5, 7] if index == 2 else [1, 2, 4, 6])[:remove_count])
    physical = copy.deepcopy(model)
    for index, removed in masks.items():
        block = physical.model.layers[index].feed_forward
        kept = [i for i in range(8) if i not in removed]
        block.gate.weight = torch.nn.Parameter(block.gate.weight.detach()[kept].clone())
        block.gate.out_features = len(kept)
        block.expert_bias = block.expert_bias[kept].clone()
        block.experts.gate_up_proj = torch.nn.Parameter(block.experts.gate_up_proj.detach()[kept].clone())
        block.experts.down_proj = torch.nn.Parameter(block.experts.down_proj.detach()[kept].clone())
        block.experts.num_experts = len(kept)
    physical.config.num_experts = 8 - remove_count
    args = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=True,
                do_sample=False, max_new_tokens=6, eos_token_id=None, pad_token_id=0,
                return_dict_in_generate=True, output_logits=True)
    tolerance = 2e-6 if dtype == torch.float32 else 0.005
    with torch.inference_mode():
        reference = physical.generate(**args)
        before = model.generate(**args)
        with apply_lfm_pruning(model, masks):
            masked = model.generate(**args)
        after = model.generate(**args)
    torch.testing.assert_close(masked.sequences, reference.sequences, rtol=0, atol=0)
    for actual, expected in zip(masked.logits, reference.logits):
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(before.sequences, after.sequences, rtol=0, atol=0)
    for first, restored in zip(before.logits, after.logits):
        torch.testing.assert_close(first, restored, rtol=0, atol=0)


@pytest.fixture
def model():
    torch.manual_seed(127)
    config = Lfm2MoeConfig(
        vocab_size=48,
        hidden_size=24,
        intermediate_size=40,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_dense_layers=2,
        num_attention_heads=3,
        num_key_value_heads=1,
        num_experts=8,
        num_experts_per_tok=2,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
        conv_L_cache=3,
        use_expert_bias=True,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    return Lfm2MoeForCausalLM(config).eval()


@pytest.fixture
def inputs():
    return torch.tensor([[1, 4, 5, 7, 12, 9], [1, 9, 12, 14, 3, 2]])


def collector(model, **kwargs):
    return LfmScoreCollector(model, PROVENANCE, **kwargs)


def test_scores_have_expected_geometry_and_zero_convention():
    c = torch.tensor([[3.0, 0], [3.0, 0], [3.0, 0], [0.0, 0]])
    y = torch.tensor([[3.0, 4], [6.0, 0], [0.0, 0], [1.0, 1]])
    values = contribution_scores(c, y)
    torch.testing.assert_close(values["reap"], torch.tensor([3.0, 3.0, 3.0, 0]))
    torch.testing.assert_close(values["energy"], torch.tensor([9.0, 9.0, 9.0, 0]))
    torch.testing.assert_close(values["replaceability_only"], torch.tensor([9.0, 0.0, 0.0, 0]))
    with pytest.raises(ValueError, match="Non-finite"):
        contribution_scores(torch.tensor([[float("nan"), 0]]), torch.ones(1, 2))


def test_native_forward_exact_parity_complete_stats_and_dense_exclusion(model, inputs):
    with torch.inference_mode():
        original = model(inputs, use_cache=False).logits.clone()
    instrumented = collector(model, chunk_tokens=3)
    observed = instrumented.collect_batch("block-0", input_ids=inputs).logits
    # Hooks return None, and hence do not even change native accumulation order.
    torch.testing.assert_close(observed, original, rtol=0, atol=0)
    stats = instrumented.finalize()
    assert set(stats["layers"]) == {"2", "3"}
    for layer in stats["layers"].values():
        assert layer["tokens"] == inputs.numel()
        assert sum(layer["counts"]) == inputs.numel() * model.config.num_experts_per_tok
        assert layer["calls"] == 1
        for values in (*layer["sums"].values(), *layer["means"].values()):
            assert len(values) == 8
            assert torch.isfinite(torch.tensor(values)).all()
        for index, count in enumerate(layer["counts"]):
            for key in layer["means"]:
                assert layer["means"][key][index] == (layer["sums"][key][index] / count if count else 0)
    json.dumps(stats, allow_nan=False)
    # No hidden-state history, hooks, or checkpoints retain activation tensors.
    assert all(not module._forward_hooks for module in [b.experts for b in instrumented.blocks.values()])


def test_checkpoint_resume_exact_equivalence_and_duplicate_rejection(model, inputs):
    continuous = collector(model, chunk_tokens=4)
    continuous.collect_batch("a", input_ids=inputs)
    checkpoint = json.loads(json.dumps(continuous.state_dict()))
    continuous.collect_batch("b", input_ids=inputs.flip(1))
    resumed = collector(model, chunk_tokens=4)
    resumed.load_state_dict(checkpoint)
    resumed.collect_batch("b", input_ids=inputs.flip(1))
    assert resumed.state_dict() == continuous.state_dict()
    assert resumed.finalize() == continuous.finalize()
    with pytest.raises(ValueError, match="already completed"):
        resumed.collect_batch("a", input_ids=inputs)
    wrong = LfmScoreCollector(model, {"model_revision": "different"})
    with pytest.raises(ValueError, match="Incompatible"):
        wrong.load_state_dict(checkpoint)


def test_mask_cardinality_exclusion_finite_output_and_restoration(model, inputs):
    score_collector = collector(model)
    original = score_collector.collect_batch("a", input_ids=inputs).logits.clone()
    stats = score_collector.finalize()
    for strategy in ("reap", "energy", "replaceability_only", "frequency"):
        for ratio in (0.25, 0.5):
            masks = build_pruning_masks(model, stats, strategy, ratio, expected_provenance=PROVENANCE)
            assert set(masks) == {2, 3}
            assert all(len(mask) == int(8 * ratio) for mask in masks.values())
            native = {i: block.route_tokens_to_experts for i, block in score_collector.blocks.items()}
            seen = []
            handles = []
            with apply_lfm_pruning(model, masks):
                for index, block in score_collector.blocks.items():
                    def check(experts, args, index=index):
                        selected, weights = args[1:]
                        assert not any((selected == removed).any() for removed in masks[index])
                        assert torch.isfinite(weights).all()
                        seen.append(index)
                    handles.append(block.experts.register_forward_pre_hook(check))
                with torch.inference_mode():
                    output = model(inputs, use_cache=False).logits
                assert torch.isfinite(output).all()
                assert not torch.equal(output, original)
                with pytest.raises(ValueError, match="unpruned"):
                    collector(model).collect_batch("bad", input_ids=inputs)
                for hook in handles:
                    hook.remove()
            assert set(seen) == {2, 3}
            assert all(block.route_tokens_to_experts == native[i] for i, block in score_collector.blocks.items())
    with torch.inference_mode():
        torch.testing.assert_close(model(inputs, use_cache=False).logits, original, atol=0, rtol=0)


def test_zero_masks_have_bitwise_native_output(model, inputs):
    with torch.inference_mode():
        reference = model(inputs, use_cache=False).logits
        with apply_lfm_pruning(model, {2: (), 3: ()}):
            result = model(inputs, use_cache=False).logits
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_bias_is_selection_only_and_weight_normalization_is_preserved(model):
    block = model.model.layers[2].feed_forward
    with torch.no_grad():
        block.expert_bias.copy_(torch.tensor([0.0, 0, 8, 7, 0, 0, 0, 0]))
    logits = torch.tensor([[3.0, 2.0, -3.0, -2.0, 1.0, 0.0, 0.0, 0.0]])
    with apply_lfm_pruning(model, {2: (0, 7), 3: (0, 7)}):
        selected, weights = block.route_tokens_to_experts(logits)
        assert selected.tolist() == [[2, 3]]
        unnormalized = logits.sigmoid().gather(1, selected)
        expected = unnormalized / (unnormalized.sum(-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(weights, expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_router_variants_preserve_retained_weights(model, use_bias, normalize):
    block = model.model.layers[2].feed_forward
    block.use_expert_bias = use_bias
    block.norm_topk_prob = normalize
    block.routed_scaling_factor = 1.7
    with torch.no_grad():
        block.expert_bias.copy_(torch.tensor([0.0, 0.0, 0.9, 0.7, 0.0, 0.0, 0.0, 0.0]))
    logits = torch.tensor([[4.0, 2.0, -3.0, -2.0, 1.0, 0.0, 0.0, 0.0]])
    raw = logits.sigmoid()
    eligibility = raw + block.expert_bias if use_bias else raw.clone()
    eligibility[:, [0, 7]] = -torch.inf
    expected_indices = eligibility.topk(2, dim=-1).indices
    expected_weights = raw.gather(1, expected_indices)
    if normalize:
        expected_weights = expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-6)
    expected_weights *= 1.7
    with apply_lfm_pruning(model, {2: (0, 7), 3: ()}):
        indices, weights = block.route_tokens_to_experts(logits)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_recomputed_contributions_reconstruct_native_sum_and_scores(model, inputs, dtype):
    model.to(dtype=dtype)
    reference = {}
    handles = []
    def make_reference(layer_id):
        def observe(experts, args, output):
            hidden, selected, weights = args
            reconstructed = torch.zeros_like(output)
            sums = {name: [0.0] * 8 for name in ("reap", "energy", "replaceability_only")}
            for expert_id in range(8):
                # Match the native expert_mask.permute(2, 1, 0) row order.
                slots, rows = torch.where((selected == expert_id).T)
                gate, up = torch.nn.functional.linear(hidden[rows], experts.gate_up_proj[expert_id]).chunk(2, dim=-1)
                c = torch.nn.functional.linear(experts.act_fn(gate) * up, experts.down_proj[expert_id])
                c = (c * weights[rows, slots, None]).to(output.dtype)
                reconstructed.index_add_(0, rows, c)
                for name, values in contribution_scores(c, output[rows]).items():
                    sums[name][expert_id] = values.double().sum().item()
            # The native CPU default is grouped_mm; this independent reference
            # uses individual F.linear GEMMs.  Their reduction kernels can
            # differ by about one ULP, even with identical token ordering.
            # Bound reconstruction by two dtype epsilons at the output scale;
            # the actual native-vs-instrumented logits test below stays exact.
            eps = torch.finfo(dtype).eps
            torch.testing.assert_close(reconstructed, output, rtol=2 * eps, atol=2 * eps * output.abs().max().item())
            reference[str(layer_id)] = sums
        return observe
    for index in (2, 3):
        handles.append(model.model.layers[index].feed_forward.experts.register_forward_hook(make_reference(index)))
    scores = collector(model, chunk_tokens=3)
    with torch.inference_mode():
        baseline = model(inputs, use_cache=False).logits
    observed = scores.collect_batch("a", input_ids=inputs).logits
    torch.testing.assert_close(observed, baseline, rtol=0, atol=0)
    for handle in handles:
        handle.remove()
    for index, layer in scores.finalize()["layers"].items():
        for name, values in layer["sums"].items():
            # Different chunk sizes can select different GEMM rounding paths.
            torch.testing.assert_close(torch.tensor(values), torch.tensor(reference[index][name]), rtol=0.02 if dtype == torch.bfloat16 else 5e-5, atol=1e-10)


def test_missing_invalid_and_empty_statistics_fail_closed(model, inputs):
    score_collector = collector(model)
    with pytest.raises(ValueError, match="No observations"):
        score_collector.finalize()
    score_collector.collect_batch("a", input_ids=inputs)
    state = score_collector.state_dict()
    missing = copy.deepcopy(state)
    del missing["layers"]["3"]
    with pytest.raises(ValueError, match="every sparse layer"):
        build_pruning_masks(model, missing, "reap", 0.25, expected_provenance=PROVENANCE)
    corrupt = copy.deepcopy(state)
    corrupt["layers"]["2"]["sums"]["reap"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        collector(model).load_state_dict(corrupt)
    with pytest.raises(ValueError, match="Too few"):
        build_pruning_masks(model, score_collector.finalize(), "reap", 0.9, expected_provenance=PROVENANCE)
    block = model.model.layers[2].feed_forward
    original = block.route_tokens_to_experts
    with pytest.raises(ValueError, match="Invalid/duplicate"):
        apply_lfm_pruning(model, {2: (0,), 3: (1, 1)})
    assert original == block.route_tokens_to_experts
    assert not hasattr(block, "_mixed_domain_pruning_mask")


def test_zero_selected_experts_are_explicit_not_nan(model, inputs):
    for layer in model.model.layers[2:]:
        with torch.no_grad():
            layer.feed_forward.expert_bias.copy_(torch.tensor([100.0, 90, 0, 0, 0, 0, 0, 0]))
    score_collector = collector(model)
    score_collector.collect_batch("a", input_ids=inputs)
    for layer in score_collector.finalize()["layers"].values():
        assert layer["unobserved_experts"] == [2, 3, 4, 5, 6, 7]
        assert layer["means"]["replaceability_only"][2:] == [0.0] * 6


def test_failure_rolls_back_partial_batch_and_removes_hooks(model, inputs):
    score_collector = collector(model)
    before = score_collector.state_dict()
    def fail(module, args):
        raise RuntimeError("test interrupted batch")
    handle = model.model.layers[3].feed_forward.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        score_collector.collect_batch("a", input_ids=inputs)
    handle.remove()
    assert score_collector.state_dict() == before
    assert all(not block.experts._forward_hooks for block in score_collector.blocks.values())
    score_collector.collect_batch("a", input_ids=inputs)
    assert score_collector.completed_batches == ["a"]


def test_padding_and_training_are_rejected(model, inputs):
    score_collector = collector(model)
    mask = torch.ones_like(inputs)
    mask[0, -1] = 0
    with pytest.raises(ValueError, match="unpadded"):
        score_collector.collect_batch("a", input_ids=inputs, attention_mask=mask)
    model.train()
    with pytest.raises(ValueError, match="eval-mode"):
        score_collector.collect_batch("a", input_ids=inputs)


def test_finite_tampering_and_wrong_model_revision_are_rejected(model, inputs):
    score_collector = collector(model)
    score_collector.collect_batch("a", input_ids=inputs)
    stats = score_collector.finalize()
    changed = copy.deepcopy(stats)
    changed["layers"]["2"]["sums"]["energy"] = [x * 2 for x in changed["layers"]["2"]["sums"]["energy"]]
    with pytest.raises(ValueError, match="digest"):
        build_pruning_masks(model, changed, "energy", 0.25, expected_provenance=PROVENANCE)
    with pytest.raises(ValueError, match="intended run"):
        build_pruning_masks(model, stats, "energy", 0.25, expected_provenance={"model_revision": "other"})
    model.config._commit_hash = "different-weights-same-config"
    with pytest.raises(ValueError, match="model weight revision"):
        build_pruning_masks(model, stats, "energy", 0.25, expected_provenance=PROVENANCE)
    with pytest.raises(ValueError, match="loaded model revision"):
        collector(model)


@pytest.mark.parametrize("strategy", ["reap", "replaceability_only"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_pruned_cached_generation_excludes_removed_experts_and_restores_exactly(model, inputs, strategy, batch_size):
    """Exercise both convolution-state and attention-KV cached decode paths."""
    prompt = inputs[:batch_size]
    score_collector = collector(model)
    score_collector.collect_batch("calibration", input_ids=inputs)
    masks = build_pruning_masks(model, score_collector.finalize(), strategy, 0.5, expected_provenance=PROVENANCE)
    assert all(len(removed) == 4 for removed in masks.values())
    blocks = {index: model.model.layers[index].feed_forward for index in masks}
    native_routers = {index: block.route_tokens_to_experts for index, block in blocks.items()}
    config_before = copy.deepcopy(model.config.to_dict())
    generation_config_before = copy.deepcopy(model.generation_config.to_dict())
    weights_before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    generation_args = dict(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        use_cache=True,
        do_sample=False,
        max_new_tokens=4,
        # Explicitly disable early EOS so every test exercises cached decoding.
        eos_token_id=None,
        pad_token_id=0,
        return_dict_in_generate=True,
        output_logits=True,
    )
    with torch.inference_mode():
        native = model.generate(**generation_args)
    assert native.sequences.shape == (batch_size, prompt.shape[1] + 4)
    assert len(native.logits) == 4
    assert model.config.to_dict() == config_before
    assert model.generation_config.to_dict() == generation_config_before

    observed_expert_rows = {index: [] for index in blocks}
    observed_sequence_lengths = []
    observed_cache_lengths = []
    handles = []

    def expert_check(index):
        def observe(experts, args):
            hidden, selected, routing_weights = args
            assert selected.shape == (hidden.shape[0], model.config.num_experts_per_tok)
            assert routing_weights.shape == selected.shape
            assert torch.isfinite(hidden).all()
            assert torch.isfinite(routing_weights).all()
            assert (routing_weights >= 0).all()
            assert not any((selected == expert).any() for expert in masks[index])
            observed_expert_rows[index].append(hidden.shape[0])
        return observe

    def model_check(module, args, kwargs, output):
        token_ids = kwargs.get("input_ids", args[0] if args else None)
        assert token_ids is not None
        assert torch.isfinite(output.logits).all()
        assert output.past_key_values is not None
        observed_sequence_lengths.append(token_ids.shape[1])
        # Layer1 is a real attention layer; its KV cache must grow each step.
        observed_cache_lengths.append(output.past_key_values.get_seq_length(1))

    try:
        with apply_lfm_pruning(model, masks):
            for index, block in blocks.items():
                handles.append(block.experts.register_forward_pre_hook(expert_check(index)))
            handles.append(model.register_forward_hook(model_check, with_kwargs=True))
            with torch.inference_mode():
                pruned = model.generate(**generation_args)
            assert pruned.sequences.shape == native.sequences.shape
            assert len(pruned.logits) == 4
            assert all(torch.isfinite(logits).all() for logits in pruned.logits)
            assert observed_sequence_lengths == [prompt.shape[1], 1, 1, 1]
            assert observed_cache_lengths == list(range(prompt.shape[1], prompt.shape[1] + 4))
            for rows in observed_expert_rows.values():
                assert rows == [prompt.numel(), batch_size, batch_size, batch_size]
            assert model.config.to_dict() == config_before
            assert model.generation_config.to_dict() == generation_config_before
    finally:
        for handle in handles:
            handle.remove()

    assert all(block.route_tokens_to_experts == native_routers[index] for index, block in blocks.items())
    assert all(not hasattr(block, "_mixed_domain_pruning_mask") for block in blocks.values())
    assert model.config.to_dict() == config_before
    assert model.generation_config.to_dict() == generation_config_before
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, weights_before[name], rtol=0, atol=0)
    with torch.inference_mode():
        restored = model.generate(**generation_args)
    torch.testing.assert_close(restored.sequences, native.sequences, rtol=0, atol=0)
    for original, restored_logits in zip(native.logits, restored.logits):
        torch.testing.assert_close(restored_logits, original, rtol=0, atol=0)
