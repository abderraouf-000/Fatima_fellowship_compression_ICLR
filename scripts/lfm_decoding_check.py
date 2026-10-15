"""One HumanEval/0 question, four conditions, checkpoint-recommended decoding.

Separate artifacts from the immutable greedy pilot. No code execution, retries,
or calibration. Run only inside a budget-reserved 30-minute Sandbox.
"""
import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.lfm_protocol_pilot import (render_prompts, mask_artifact, fresh_generation_config,
    isolated_generation_defaults, capture_stream_tokens, result_factory, verify_model_configuration)
from scripts.lfm_mixed_calibration import Deadline, DeadlineReached, EXPECTED_RUNTIME, resolve_output
from scripts.lfm_bounded_canary import VolumeV2Committer
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash
from src.mixed_domain_pruning.calibration_validation import validate_calibration_bundle
from src.mixed_domain_pruning.pilot_protocol import validate_manifest

CONDITIONS = ('unpruned', 'reap', 'replaceability_only', 'frequency')
NATIVE = {'do_sample': True, 'temperature': 0.1, 'top_k': 50, 'repetition_penalty': 1.05,
          'bos_token_id': 124894, 'eos_token_id': [124900], 'pad_token_id': 124893}
FULL_MANIFEST_HASH = '45e3c62670ef16ed8570d9daaea1426ec3bf03134d4e6855b5b8282066665a94'


def full_items(manifest):
    payload = dict(manifest)
    digest = payload.pop('manifest_sha256', None)
    if digest != FULL_MANIFEST_HASH or canonical_hash(payload) != digest:
        raise ValueError('Full HumanEval manifest changed')
    if [i['item_id'] for i in manifest['items']] != [f'humaneval_{i}' for i in range(164)]:
        raise ValueError('Full HumanEval task set changed')
    return manifest['items']


def skip_thinking_prompt(tokenizer, prompt):
    """Explicit input prefill, never relabel a generated reasoning trace."""
    original = prompt['rendered_prompt']
    if not original.rstrip().endswith('<think>') or '</think>' in original:
        raise ValueError('Expected original open reasoning prompt')
    result = copy.deepcopy(prompt)
    result['rendered_prompt'] = original + '</think>\n'
    result['input_token_ids'] = tokenizer(result['rendered_prompt'], add_special_tokens=False)['input_ids']
    if not result['input_token_ids'] or result['input_token_ids'] == prompt['input_token_ids']:
        raise ValueError('Reasoning prefill must change tokenized input')
    result['input_tokens_sha256'] = token_hash(result['input_token_ids'])
    result['original_prompt_sha256'] = canonical_hash(prompt)
    result['reasoning_end_prefilled'] = True
    return result


def check_result(item, text, tokens, reason, elapsed, skip_thinking=False):
    # Reuse strict special-token validation with the boundary explicitly supplied
    # by the input. The generated raw text and token hash remain untouched.
    result = result_factory(item, ('</think>' if skip_thinking else '') + text,
                            tokens, reason, elapsed)
    result['raw_text'] = text
    result['reasoning_end_prefilled'] = skip_thinking
    result['extraction_boundary_source'] = 'input_prefill' if skip_thinking else 'generated_text'
    return result


def generation_config(native, factory):
    for key, expected in NATIVE.items():
        if getattr(native, key) != expected:
            raise ValueError(f'Checkpoint generation setting changed: {key}')
    clean = fresh_generation_config(native, factory)
    for key, value in NATIVE.items():
        setattr(clean, key, copy.deepcopy(value))
    return clean


def selected_item(manifest):
    validate_manifest(manifest)
    return next(item for item in manifest['items'] if item['item_id'] == 'humaneval_0')


def main(args):
    skip_thinking = getattr(args, 'skip_thinking', False)
    full = getattr(args, 'full_humaneval', False)
    if full and not skip_thinking:
        raise ValueError('Full comparison requires the approved reasoning prefill')
    deadline = Deadline(args.deadline, max_lifetime_seconds=21600 if full else 1800)
    deadline.require(120)
    _, output = resolve_output(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing output: never repeat or overwrite this check')
    commit = VolumeV2Committer('/results', verified_version=2)
    hashes = {}
    def save(name, data):
        if len(json.dumps(data)) > 4 * 1024**2:
            raise ValueError('Artifact size limit')
        total = sum(p.stat().st_size for p in output.glob('*') if p.is_file()) if output.exists() else 0
        if total + len(json.dumps(data)) > 64 * 1024**2:
            raise ValueError('Total result size limit')
        hashes[name] = save_checkpoint(output / name, data, expected_previous_sha256=hashes.get(name))
        commit.commit()
    state = {'status': 'running', 'phase': 'validation', 'records': {}, 'maximum_attempts': 656 if full else 4,
             'deadline_epoch': args.deadline, 'generated_code_executed': False}
    def status(phase, **extra):
        state.update(phase=phase, updated_epoch=time.time(), **extra)
        save('status.json', state)
        print(json.dumps({'phase': phase, 'records': len(state['records']), 'status': state['status']}), flush=True)
    current, partial, started = None, None, None
    def stop(signum, frame):
        raise DeadlineReached('Deadline or termination signal')
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    signal.setitimer(signal.ITIMER_REAL, deadline.require())
    try:
        status('validation')
        anchor = json.loads(Path(args.anchor).read_text())
        valid = validate_calibration_bundle(args.calibration, expected_metadata=anchor)
        if not valid['valid'] or not valid['mask_ready']:
            raise ValueError('Calibration not ready')
        manifest = json.loads((ROOT/('configs/lfm_humaneval_manifest.json' if full else 'configs/lfm_protocol_pilot_manifest.json')).read_text())
        items = full_items(manifest) if full else [selected_item(manifest)]
        item = items[0]
        old_prompts, _ = read_checkpoint('/experiment/check_prompts.json')
        old_masks, _ = read_checkpoint('/experiment/check_masks.json')
        save('protocol.json', {'item': item, 'items': items, 'conditions': CONDITIONS, 'native_settings': NATIVE,
             'max_new_tokens': 2048, 'seed': 1234, 'pruned_ratio': 0.5,
             'purpose': 'full_humaneval_forced_reasoning_skip' if full else ('forced_reasoning_skip_diagnostic' if skip_thinking else 'decoding_feasibility_not_accuracy_or_causal_ablation'),
             'reasoning_end_prefilled': skip_thinking, 'calibration': valid,
             'source': json.loads(Path('/experiment/check_launch_config.json').read_text())})
        import torch
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList, LogitsProcessor, LogitsProcessorList
        from transformers.generation.streamers import BaseStreamer
        from src.mixed_domain_pruning.lfm_scoring import apply_lfm_pruning
        actual = {**EXPECTED_RUNTIME, 'torch': torch.__version__, 'transformers': transformers.__version__,
                  'cuda_runtime': torch.version.cuda, 'datasets': importlib.metadata.version('datasets'),
                  'accelerate': importlib.metadata.version('accelerate')}
        if actual != EXPECTED_RUNTIME or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError('Runtime/device mismatch')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        status('model_loading')
        tokenizer = AutoTokenizer.from_pretrained(manifest['model_id'], revision=manifest['model_revision'], token=False, trust_remote_code=False)
        prompts = render_prompts(tokenizer, items)
        for candidate in items:
            key = candidate['item_id']
            prompt = prompts['prompts'][key]
            if (key in old_prompts['prompts'] and prompt != old_prompts['prompts'][key]) or prompts['chat_template'] != old_prompts['chat_template']:
                raise ValueError('Prompt differs from original pilot')
            if skip_thinking:
                prompts['prompts'][key] = skip_thinking_prompt(tokenizer, prompt)
        save('prompts.json', prompts)
        model = AutoModelForCausalLM.from_pretrained(manifest['model_id'], revision=manifest['model_revision'],
            token=False, trust_remote_code=False, dtype=torch.bfloat16, device_map='cuda:0',
            attn_implementation='sdpa', experts_implementation='eager').eval()
        if model.config._commit_hash != manifest['model_revision'] or {p.dtype for p in model.parameters()} != {torch.bfloat16}:
            raise ValueError('Model revision/precision mismatch')
        root = Path(args.calibration)
        verify_model_configuration(model.config.to_dict(), read_checkpoint(root/'model_config.json')[0]['model'])
        masks = mask_artifact(model.model, read_checkpoint(root/'statistics.json')[0], read_checkpoint(root/'provenance.json')[0])
        if masks != old_masks:
            raise ValueError('Masks differ from original pilot')
        save('masks.json', masks)
        generation = generation_config(model.generation_config, GenerationConfig)
        save('runtime.json', {'runtime': actual, 'generation': generation.to_dict(),
            'native_generation': model.generation_config.to_dict(), 'model': model.config.to_dict(),
            'gpu': torch.cuda.get_device_name(0)})
        original = {i: model.model.layers[i].feed_forward.route_tokens_to_experts for i in range(2,40)}
        class Stop(StoppingCriteria):
            def __call__(self, ids, scores, **kwargs):
                return torch.full((ids.shape[0],), deadline.remaining() <= 0, device=ids.device, dtype=torch.bool)
        class Finite(LogitsProcessor):
            def __call__(self, ids, scores):
                if not torch.isfinite(scores).all():
                    raise ValueError('Non-finite generation logits')
                return scores
        for item, condition in [(item, condition) for item in items for condition in CONDITIONS]:
            deadline.require(30)
            prompt = prompts['prompts'][item['item_id']]
            current = item['item_id']+'__'+condition if full else condition
            partial, started = {'generated_token_ids': []}, time.time()
            if current in state['records']:
                raise ValueError('Duplicate attempt')
            state['records'][current] = {'state': 'inflight', 'started_epoch': started}
            status('generation', current_condition=condition, current_item=item['item_id'])
            class Capture(BaseStreamer):
                def put(self, value):
                    capture_stream_tokens(partial, value.detach().cpu().tolist(), prompt['input_token_ids'])
                def end(self):
                    pass
            torch.manual_seed(1234)
            torch.cuda.manual_seed_all(1234)
            ids = torch.tensor([prompt['input_token_ids']], device='cuda')
            removed = {int(i): tuple(v) for i,v in masks['conditions'][condition]['removed_ids'].items()}
            with apply_lfm_pruning(model.model, removed), isolated_generation_defaults(model, generation), torch.inference_mode():
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=copy.deepcopy(generation),
                    streamer=Capture(), stopping_criteria=StoppingCriteriaList([Stop()]),
                    logits_processor=LogitsProcessorList([Finite()]))
            torch.cuda.synchronize()
            if any(model.model.layers[i].feed_forward.route_tokens_to_experts != fn for i,fn in original.items()):
                raise ValueError('Native routing not restored')
            tokens = out[0,ids.shape[1]:].tolist()
            if tokens != partial['generated_token_ids']:
                raise ValueError('Stream/return token mismatch')
            reason = 'eos' if tokens and tokens[-1] == 124900 else ('time_cutoff' if deadline.remaining() <= 0 else 'token_limit')
            if reason == 'token_limit' and len(tokens) != 2048:
                raise ValueError('Unexpected stop')
            result = check_result(item, tokenizer.decode(tokens, skip_special_tokens=False), tokens, reason, time.time()-started, skip_thinking)
            result.update(condition=condition, item_id=item['item_id'],
                          mask_sha256=canonical_hash(masks['conditions'][condition]),
                          prompt_sha256=canonical_hash(prompt))
            save(current+'.json', result)
            state['records'][current] = {'state': 'finished', 'finish_reason': reason,
                'tokens': len(tokens), 'seconds': result['elapsed_seconds'], 'final_answer': result['extraction']['complete']}
            current = None
            status('response_saved')
        status('complete', status='complete')
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if current is not None and partial is not None:
            tokens = partial['generated_token_ids']
            result = check_result(item, tokenizer.decode(tokens, skip_special_tokens=False), tokens,
                'time_cutoff' if isinstance(error, DeadlineReached) else 'error', time.time()-started, skip_thinking)
            save(current+'.json', result)
            state['records'][current] = {'state': 'interrupted', 'tokens': len(tokens)}
        status('stopped', status='failed_or_deadline', error=str(error)[:1500])
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ('calibration','anchor','output'): p.add_argument('--'+name, required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--skip-thinking', action='store_true')
    p.add_argument('--full-humaneval', action='store_true')
    main(p.parse_args())
