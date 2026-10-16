"""Offline full-study admission; immutable original launch and calibration anchors.

No cloud launch and no generated program execution. Tokenizer must be loaded
from the pinned model revision by the caller, never from candidate artifacts.
"""
from pathlib import Path
import hashlib
from types import SimpleNamespace
from scripts.lfm_decoding_check import full_items, render_prompts, skip_thinking_prompt, generation_config
from scripts.lfm_mixed_calibration import EXPECTED_RUNTIME
from scripts.lfm_protocol_pilot import verify_model_configuration
from scripts.lfm_full_grading_records import prepare_case, validate_attempt_schedule, verify_record_summary
from scripts.lfm_full_code_grader import KIND, REVISION, validate_job
from scripts.lfm_pilot_code_grader import digest
from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


def build_job(directory, manifest, reservation, launch, calibration_model,
              original_masks_path, *, tokenizer, generation_factory):
    items = full_items(manifest)
    if reservation.get('status') != 'complete' or reservation.get('resources_terminated') is not True:
        raise ValueError('Generation must be terminated and reconciled')
    config = reservation['config']
    if canonical_hash(config) != launch['configuration']:
        raise ValueError('Launch and permanent reservation disagree')
    if reservation.get('app_id') != launch['app_id'] or reservation.get('call_id') != launch['sandbox_id']:
        raise ValueError('Wrong cloud run identity')
    root = Path(directory)
    documents = {p.name: read_checkpoint(p) for p in root.glob('*.json')}
    def get(name):
        return documents[name][0]
    protocol = get('protocol.json')
    source = protocol['source']
    if (source.get('schema_version') != 1 or source.get('payload') != config
            or source.get('payload_sha256') != canonical_hash(config)):
        raise ValueError('Saved source differs from launch configuration')
    for key, value in {'items':items, 'conditions':manifest['conditions'], 'max_new_tokens':2048,
                       'seed':1234, 'pruned_ratio':0.5, 'reasoning_end_prefilled':True,
                       'purpose':'full_humaneval_forced_reasoning_skip'}.items():
        if protocol.get(key) != value:
            raise ValueError('Saved full-study protocol changed: '+key)
    if protocol['native_settings'] != config['native_generation']:
        raise ValueError('Native generation policy changed')
    runtime = get('runtime.json')
    if runtime['runtime'] != EXPECTED_RUNTIME:
        raise ValueError('Runtime differs from pinned environment')
    verify_model_configuration(runtime['model'], calibration_model)
    # Transformers omits _commit_hash from config.to_dict(). The runner checked
    # it before saving; bind revision to the pre-launch ledger readiness anchor
    # and compare the entire serialized model config to verified calibration.
    if config['readiness']['model_revision'] != manifest['model_revision']:
        raise ValueError('Model revision differs')
    generation = generation_config(SimpleNamespace(**runtime['native_generation']), generation_factory)
    if canonical_hash(generation.to_dict()) != canonical_hash(runtime['generation']):
        raise ValueError('Effective generation settings differ')
    prompts = render_prompts(tokenizer, items)
    for item in items:
        key = item['item_id']
        prompts['prompts'][key] = skip_thinking_prompt(tokenizer, prompts['prompts'][key])
    if prompts != get('prompts.json'):
        raise ValueError('Saved prompts/token IDs differ from pinned tokenizer')
    masks = get('masks.json')
    original_masks = read_checkpoint(original_masks_path)[0]
    original_file_hash = hashlib.sha256(Path(original_masks_path).read_bytes()).hexdigest()
    if masks != original_masks or original_file_hash != config['old_artifacts']['masks.json']:
        raise ValueError('Pruning masks differ from launch anchor')
    status = get('status.json')
    if status.get('deadline_epoch') != launch['deadline_epoch']:
        raise ValueError('Status deadline differs from launch')
    names = set(documents) - {'protocol.json','runtime.json','prompts.json','masks.json','status.json'}
    attempted, missing = validate_attempt_schedule(manifest, status, [n.removesuffix('.json') for n in names])
    cases, omissions = [], []
    for key in attempted:
        item_id, condition = key.split('__')
        result = get(key+'.json')
        record = status['records'][key]
        verify_record_summary(record, result)
        case, reason = prepare_case(manifest, item_id, condition, result,
            prompts['prompts'][item_id], masks['conditions'][condition],
            interrupted=record['state']=='interrupted')
        if case is None:
            omissions.append({'pair':key, 'reason':reason})
        else:
            cases.append(case)
    omissions.extend({'pair':key,'reason':'never_attempted'} for key in missing)
    hashes = {name:digest for name,(_,digest) in documents.items()}
    payload = {'schema_version':1, 'kind':KIND, 'evaluator_revision':REVISION,
               'study_bundle_sha256':canonical_hash(hashes), 'cases':cases}
    payload['job_sha256'] = digest(payload)
    validate_job(payload)
    return payload, {'artifact_hashes':hashes, 'omissions':omissions,
                     'attempted':len(attempted), 'never_attempted':len(missing),
                     'correctness_evaluated':False}
