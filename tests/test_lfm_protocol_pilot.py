"""Dependency-injected pilot tests: no pretrained weights, GPU or cloud calls."""

from contextlib import contextmanager
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.lfm_protocol_pilot import (
    Deadline, DeadlineReached, capture_stream_tokens, execute_pilot, fresh_generation_config,
    isolated_generation_defaults, mask_artifact, render_prompts, result_factory,
    verify_model_configuration,
)
from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.pilot_records import PilotRecords, pair_key
from test_pilot_records import Committer, make_setup, score


def test_model_configuration_matches_json_roundtrip_without_ignoring_fields():
    from transformers import Lfm2MoeConfig
    actual = Lfm2MoeConfig().to_dict()
    saved = json.loads(json.dumps(actual))
    assert actual != saved  # integer label keys become JSON string keys
    verify_model_configuration(actual, saved)
    changed = copy.deepcopy(saved)
    changed["num_experts"] += 1
    with pytest.raises(ValueError, match="num_experts"):
        verify_model_configuration(actual, changed)
    changed = copy.deepcopy(saved)
    changed["id2label"]["0"] = "DIFFERENT"
    with pytest.raises(ValueError, match="id2label"):
        verify_model_configuration(actual, changed)


def test_import_has_no_heavy_or_cloud_side_effects():
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; import scripts.lfm_protocol_pilot; "
        "assert all(k not in sys.modules for k in ('torch','transformers','datasets','modal'))"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_generation_configuration_cannot_inherit_checkpoint_sampling_defaults():
    native = SimpleNamespace(eos_token_id=[2, 7], bos_token_id=1, pad_token_id=None,
                             temperature=0.7, top_p=0.8, do_sample=True, repetition_penalty=1.2,
                             stop_strings=["</think>"], forced_eos_token_id=7)
    actual = fresh_generation_config(native, lambda **kwargs: kwargs)
    assert actual["do_sample"] is False and actual["max_new_tokens"] == 2048
    assert actual["temperature"] == 1.0 and actual["top_p"] == 1.0 and actual["repetition_penalty"] == 1.0
    assert actual["stop_strings"] is None and actual["forced_eos_token_id"] is None
    assert actual["eos_token_id"] == [2, 7] and actual["pad_token_id"] == 2
    assert native.do_sample is True


def test_streamer_records_generated_tokens_only_and_rejects_batch_or_limit_changes():
    partial = {"generated_token_ids": []}
    with pytest.raises(ValueError, match="prefill"):
        capture_stream_tokens(partial, [[8, 9]], [1, 3])
    capture_stream_tokens(partial, [[1, 3]], [1, 3])
    capture_stream_tokens(partial, [4], [1, 3])
    capture_stream_tokens(partial, [[5]], [1, 3])
    assert partial["generated_token_ids"] == [4, 5]
    with pytest.raises(ValueError, match="batch-one"):
        capture_stream_tokens(partial, [[6], [7]], [1, 3])
    with pytest.raises(ValueError, match="oversized"):
        capture_stream_tokens(partial, [6] * 2047, [1, 3])


def test_real_tiny_lfm_accepts_fresh_greedy_config_and_streamer():
    import torch
    from transformers import GenerationConfig, Lfm2MoeConfig, Lfm2MoeForCausalLM
    from transformers.generation.streamers import BaseStreamer
    torch.manual_seed(127)
    model = Lfm2MoeForCausalLM(Lfm2MoeConfig(
        vocab_size=48, hidden_size=24, intermediate_size=40, moe_intermediate_size=16,
        num_hidden_layers=4, num_dense_layers=2, num_attention_heads=3, num_key_value_heads=1,
        num_experts=8, num_experts_per_tok=2, layer_types=["conv", "full_attention", "conv", "full_attention"],
        conv_L_cache=3, use_expert_bias=True, norm_topk_prob=True, routed_scaling_factor=1.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )).eval()
    model.generation_config.do_sample = True
    model.generation_config.temperature = 0.6
    model.generation_config.top_p = 0.8
    model.generation_config.stop_strings = ["</think>"]
    model.generation_config.forced_eos_token_id = 7
    model.generation_config.min_new_tokens = 30
    frozen = copy.deepcopy(model.generation_config.to_dict())
    config = fresh_generation_config(model.generation_config, GenerationConfig)
    assert config.max_new_tokens == 2048 and not config.do_sample
    # The production policy remains2048; this random CPU integration probe is
    # deliberately shortened to two tokens, not run as a real pilot question.
    config.max_new_tokens = 2
    ids, partial = [1, 4, 7, 9], {"generated_token_ids": []}
    class Capture(BaseStreamer):
        def put(self, value):
            capture_stream_tokens(partial, value.cpu().tolist(), ids)
        def end(self):
            pass
    # In the pinned framework None-valued config fields would otherwise inherit
    # model defaults, even when generation_config is explicitly supplied.
    with isolated_generation_defaults(model, config), torch.inference_mode():
        effective, _ = model._prepare_generation_config(copy.deepcopy(config))
        assert effective.stop_strings is None and effective.forced_eos_token_id is None
        assert effective.min_new_tokens is None
        first = model.generate(input_ids=torch.tensor([ids]), generation_config=copy.deepcopy(config), streamer=Capture())
        second = model.generate(input_ids=torch.tensor([ids]), generation_config=copy.deepcopy(config))
    assert torch.equal(first, second)
    assert partial["generated_token_ids"] == first[0, len(ids):].tolist()
    assert model.generation_config.to_dict() == frozen
    with pytest.raises(RuntimeError, match="interrupted"):
        with isolated_generation_defaults(model, config):
            raise RuntimeError("interrupted")
    assert model.generation_config.to_dict() == frozen


def test_prompts_are_native_single_user_and_tokenized_without_duplicate_specials():
    class Tokenizer:
        chat_template = "native template"
        def apply_chat_template(self, messages, **kwargs):
            assert len(messages) == 1 and messages[0]["role"] == "user"
            assert kwargs == {"tokenize": False, "add_generation_prompt": True}
            return messages[0]["content"] + "<think>"
        def __call__(self, rendered, **kwargs):
            assert kwargs == {"add_special_tokens": False}
            return {"input_ids": list(rendered.encode())}
    items, *_ = make_setup()
    artifact = render_prompts(Tokenizer(), items)
    assert len(artifact["prompts"]) == 8
    assert all(prompt["system_prompt"] is None for prompt in artifact["prompts"].values())


def test_all_masks_are_complete_and_canonical_native_mask_is_distinct():
    def builder(model, stats, strategy, ratio, **kwargs):
        assert ratio == 0.5 and kwargs["reduction"] == "mean"
        return {i: tuple(range(32)) for i in range(2, 40)}
    artifact = mask_artifact(None, {"statistics_sha256": "a" * 64}, {"model_id": "model", "model_revision": "b" * 40}, builder=builder)
    masks = artifact["conditions"]
    assert masks["reap"]["mask_sha256"] == masks["frequency"]["mask_sha256"]
    assert masks["unpruned"]["mask_sha256"] != masks["reap"]["mask_sha256"]
    with pytest.raises(ValueError, match="38 layers"):
        mask_artifact(None, {}, {"model_id": "model", "model_revision": "b" * 40}, builder=lambda *args, **kwargs: {2: tuple(range(32))})


def test_full_loop_persists_before_each_generation_and_resumes_without_any_replay(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store, called = PilotRecords(tmp_path, metadata, Committer()), []
    def generate(prompt, partial, deadline):
        disk = read_checkpoint(tmp_path / "records.json")[0]
        assert sum(record["state"] == "inflight" for record in disk["records"].values()) == 1
        called.append(prompt["item_id"])
        return {"generated_token_ids": [4, 2], "raw_text": "</think>42", "finish_reason": "eos"}
    result = execute_pilot(items, prompts, masks, config, store, Deadline(5000, clock=lambda: 100),
                          generate=generate, decode=lambda ids: "partial", score=score, invocation_id=store.invocation({}))
    assert len(called) == 32 and result["complete_answers_including_aliases"] == 32
    resumed = PilotRecords(tmp_path, metadata, Committer(), resume=True)
    result = execute_pilot(items, prompts, masks, config, resumed, Deadline(5000, clock=lambda: 100),
                          generate=lambda *args: pytest.fail("must never replay"), decode=str, score=score, invocation_id=resumed.invocation({}))
    assert result["all_pairs_terminal"]


def test_interruption_saves_partial_restores_masks_and_resumes_untouched_pairs(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    active, calls = [], []
    @contextmanager
    def masking(mask):
        active.append(mask)
        try:
            yield
        finally:
            active.pop()
    def interrupted(prompt, partial, deadline):
        assert active
        partial["generated_token_ids"] = [11, 12]
        raise DeadlineReached("time limit")
    with pytest.raises(DeadlineReached):
        execute_pilot(items, prompts, masks, config, store, Deadline(5000, clock=lambda: 100),
                      generate=interrupted, decode=lambda ids: "partial thought", score=score,
                      invocation_id=store.invocation({}), mask_context=masking)
    assert active == []
    first = next(iter(store.document["records"].values()))
    assert first["result"]["generated_token_ids"] == [11, 12]
    assert first["result"]["finish_reason"] == "time_cutoff"
    def complete(prompt, partial, deadline):
        calls.append(prompt["item_id"])
        return {"generated_token_ids": [4, 2], "raw_text": "</think>42", "finish_reason": "eos"}
    resumed = PilotRecords(tmp_path, metadata, Committer(), resume=True)
    summary = execute_pilot(items, prompts, masks, config, resumed, Deadline(5000, clock=lambda: 100),
                            generate=complete, decode=str, score=score, invocation_id=resumed.invocation({}))
    assert len(calls) == 31 and summary["attempted_generations"] == 32
    assert summary["complete_answers_including_aliases"] == 31 and len(summary["matched_complete_items"]) == 7


def test_changed_prompt_mask_or_config_is_rejected_before_any_new_generation(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    store = PilotRecords(tmp_path, metadata, Committer())
    record = store.begin(items[0], "unpruned", prompts[items[0]["item_id"]], masks["unpruned"], config, store.invocation({}))
    store.finish(record["pair_id"], score(items[0]))
    for changed_part in ("prompt", "mask", "config"):
        p, m, c = copy.deepcopy(prompts), copy.deepcopy(masks), copy.deepcopy(config)
        if changed_part == "prompt":
            p[items[0]["item_id"]]["rendered_prompt"] += " altered"
        elif changed_part == "mask":
            m["unpruned"]["mask_sha256"] = "f" * 64
        else:
            c["max_new_tokens"] = 1024
        with pytest.raises(ValueError, match="semantics differ"):
            execute_pilot(items, p, m, c, store, Deadline(5000, clock=lambda: 100),
                          generate=lambda *args: pytest.fail("cannot generate"), decode=str, score=score, invocation_id=1)


def test_identical_masks_reduce_physical_generations_with_explicit_alias_provenance(tmp_path):
    items, prompts, masks, config, metadata = make_setup()
    masks["frequency"] = copy.deepcopy(masks["reap"])
    store, calls = PilotRecords(tmp_path, metadata, Committer()), []
    def generate(prompt, partial, deadline):
        calls.append(prompt["item_id"])
        return {"generated_token_ids": [4, 2], "raw_text": "</think>42", "finish_reason": "eos"}
    summary = execute_pilot(items, prompts, masks, config, store, Deadline(5000, clock=lambda: 100),
                           generate=generate, decode=str, score=score, invocation_id=store.invocation({}))
    assert len(calls) == 24 and summary["aliases"] == 8
    assert summary["complete_answers_including_aliases"] == 32 and len(summary["matched_complete_items"]) == 8


def test_deadline_keeps_sixty_second_save_margin():
    deadline = Deadline(200, clock=lambda: 140)
    assert deadline.remaining() == 0
    with pytest.raises(DeadlineReached):
        deadline.require()
    with pytest.raises(ValueError, match="90-minute"):
        Deadline(5401, clock=lambda: 0)


def test_actual_protocol_coding_results_are_extracted_never_executed():
    manifest = json.loads((Path(__file__).parents[1] / "configs/lfm_protocol_pilot_manifest.json").read_text())
    item = next(item for item in manifest["items"] if item["domain"] == "coding")
    source = "import os\nos.remove('/do-not-execute')\ndef has_close_elements(numbers, threshold):\n    return False"
    result = result_factory(item, "</think>" + source, [11, 2], "eos", 1)
    assert result["generated_code_executed"] is False and result["coding"]["executed"] is False
    assert result["grading"]["correct"] is None
