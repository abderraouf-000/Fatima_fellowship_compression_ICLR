"""Strict offline admission for the new 32-question domain study; never executes answers.

Partial artifacts are recoverable but are not admitted as a complete benchmark.
The caller supplies the pinned tokenizer and launch-time source manifest.
"""
from pathlib import Path
import math

from scripts.lfm_bounded_canary import extract_final_answer
from scripts.lfm_domain_worker import verify_prepared
from src.mixed_domain_pruning.artifacts import read_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash, token_hash

SKIP_PHASE_SHA256 = 'ab0db15eebbf4d74c524448f158155e9b30bd7c247c51566b03367b9fc08ce5b'


def verify_scoring(model, statistics, masks, prepared, config):
    """Independently recompute removed rankings from sealed calibration sums."""
    provenance = {'model_revision':config['model_revision'], 'domain':prepared['domain'],
                  'prepared_sha256':canonical_hash(prepared), 'protocol_sha256':canonical_hash(config)}
    payload = dict(statistics)
    digest = payload.pop('statistics_sha256')
    if canonical_hash(payload) != digest or masks['statistics_sha256'] != digest:
        raise ValueError('Statistics checksum mismatch')
    if statistics['provenance'] != provenance or statistics['config_sha256'] != canonical_hash(model):
        raise ValueError('Statistics provenance/model mismatch')
    if statistics['completed_batches'] != [f'{i}:{h}' for i,h in enumerate(prepared['block_sha256'])]:
        raise ValueError('Calibration batches mismatch')
    layers = {str(i) for i in range(model['num_dense_layers'], model['num_hidden_layers'])}
    if set(statistics['layers']) != layers or set(masks['masks']) != {'replaceability','reap','least_frequency'}:
        raise ValueError('Wrong layer/method coverage')
    experts = model['num_experts']
    if (experts, model['num_experts_per_tok'], len(layers)) != (64,4,38):
        raise ValueError('Unexpected pinned model shape')
    for condition, strategy in [('replaceability','replaceability_only'),('reap','reap'),('least_frequency',None)]:
        if set(masks['masks'][condition]) != layers: raise ValueError('Missing mask layer')
        for index, layer in statistics['layers'].items():
            counts = layer['counts']
            if (layer['calls'] != 512 or layer['tokens'] != 526336 or len(counts) != experts
                    or any(type(n) is not int or not 0 <= n <= 526336 for n in counts)
                    or sum(counts) != 526336*4):
                raise ValueError('Invalid calibration observation counts')
            values = counts if strategy is None else layer['sums'][strategy]
            if len(values) != experts or any(not isinstance(v,(int,float)) or not math.isfinite(v) or v < 0 for v in values):
                raise ValueError('Invalid calibration scores')
            scores = values if strategy is None else [v/n if n else 0. for v,n in zip(values,counts)]
            expected = sorted(range(experts),key=lambda i:(scores[i],i))[:32]
            if masks['masks'][condition][index] != expected:
                raise ValueError('Removed mask/ranking mismatch')


def build_bundle(directory, prepared, config, launch, tokenizer, *, skip_manifest=None, audit_indices=None, continuation=None, partial_terminal=None):
    directory = Path(directory)
    domain = prepared['domain']
    verify_prepared(prepared, config, domain)
    prepared_hash = canonical_hash(prepared)
    protocol_hash = canonical_hash(config)
    expected_conditions = ['unpruned', 'replaceability', 'reap', 'least_frequency']
    pending = None
    if continuation is not None:
        from scripts.lfm_missing_admission import validate_manifest
        if skip_manifest is None or audit_indices is not None:
            raise ValueError('Continuation requires its original phase, not a prefix override')
        pending = set(validate_manifest(continuation, domain))
    if partial_terminal is not None:
        from scripts.lfm_missing_admission import partial_pairs
        if continuation is None:
            raise ValueError('Partial terminal admission requires continuation')
        pending = partial_pairs(continuation, domain, partial_terminal)
    if audit_indices is not None:
        if (skip_manifest is None or not isinstance(audit_indices,list) or not audit_indices
                or any(type(i) is not int or not 0 <= i < 32 for i in audit_indices)
                or audit_indices != list(range(len(audit_indices)))):
            raise ValueError('Saved-answer audit requires a matched frozen prefix')
    if config['conditions'] != expected_conditions:
        raise ValueError('Unexpected conditions')
    if launch['config']['domain'] != domain or launch['config']['protocol_sha256'] != protocol_hash:
        raise ValueError('Launch identity mismatch')
    files = {}

    def read(name):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
            raise ValueError('Missing, linked or oversized artifact: ' + name)
        value, digest = read_checkpoint(path)
        files[name] = digest
        return value

    if skip_manifest is not None:
        # This is a distinct, frozen phase, not permission to relax native admission.
        if canonical_hash(skip_manifest) != SKIP_PHASE_SHA256:
            raise ValueError('Unrecognized skip phase manifest')
        if read('phase_manifest.json') != skip_manifest:
            raise ValueError('Skip phase manifest changed')
        phase_frozen = skip_manifest['domains'][domain]
        if (phase_frozen['prepared_sha256'] != prepared_hash
                or skip_manifest['original_protocol_sha256'] != protocol_hash
                or skip_manifest['conditions'] != expected_conditions
                or skip_manifest['generation_prompt_override'] != 'skip_thinking_input_prefill'):
            raise ValueError('Skip phase identity mismatch')

    if continuation is not None:
        if read('continuation_manifest.json') != continuation:
            raise ValueError('Continuation manifest changed')

    status = read('status.json')
    if (status['domain'] != domain or status['prepared_sha256'] != prepared_hash
            or status['protocol_sha256'] != protocol_hash
            or status['completed_blocks'] != 512
            or (audit_indices is None and (status['status'] != ('stopped_deadline' if partial_terminal else 'generation_complete')
                                          or status['completed_responses'] != (len(pending) if pending is not None else 128)))):
        raise ValueError('Not a complete, matching domain run')
    if read('protocol.json') != config:
        raise ValueError('Protocol changed')
    if read('data_identity.json') != {k:v for k,v in prepared.items() if k != 'blocks'}:
        raise ValueError('Frozen data changed')
    runtime = read('runtime.json')
    expected_sources = {k:v for k,v in launch['config']['source_files'].items()
                        if k.endswith('.py') and k.startswith(('scripts/', 'src/'))}
    if skip_manifest is not None and continuation is None:
        # Explicitly audited packaging discrepancy, identical in all seven workers.
        # Only this exact read-only helper from pushed e61128d is permitted.
        expected_sources['scripts/check_lfm_seven_skip.py'] = 'aa262c581065ee97ce44c71fc266047893ccaf37ce73e94cec01601182850254'
    if runtime['source_files'] != expected_sources:
        raise ValueError('Runtime source differs from launch manifest')
    if runtime['torch'] != '2.14.1+cu130' or runtime['transformers'] != '5.12.1':
        raise ValueError('Unexpected runtime')
    verify_scoring(read('model.json')['config'], read('statistics.json'), read('masks.json'), prepared, config)
    if skip_manifest is not None and any(files[n+'.json'] != phase_frozen[n+'_sha256'] for n in ('statistics','masks')):
        raise ValueError('Saved calibration or masks changed')
    if continuation is not None:
        frozen_continuation = continuation['domains'][domain]
        if prepared_hash != frozen_continuation['prepared_sha256'] or any(
                files[n+'.json'] != frozen_continuation[n+'_sha256'] for n in ('model','statistics','masks')):
            raise ValueError('Continuation reuse identity mismatch')
    generation = read('generation.json')
    for key in ('max_new_tokens','do_sample','temperature','top_k','top_p','repetition_penalty'):
        if generation[key] != config['generation'][key]:
            raise ValueError('Generation configuration changed')
    if canonical_hash(tokenizer.chat_template) != prepared['chat_template_sha256']:
        raise ValueError('Wrong tokenizer template')
    eos = generation['eos_token_id']
    eos = eos if isinstance(eos, list) else [eos]
    cases = []
    expected_names = set()
    for index, frozen in enumerate(prepared['evaluation']):
        if audit_indices is not None and index not in audit_indices:continue
        if pending is not None and not any((index,m) in pending for m in expected_conditions):continue
        example = frozen['example']
        prompt = read(f'prompt_{index:02d}.json')
        rendered = tokenizer.apply_chat_template([{'role':'user','content':example['prompt']}],
                                                tokenize=False, add_generation_prompt=True)
        if skip_manifest is not None:
            from scripts.lfm_skip_matched import skip_prompt
            _, rendered = skip_prompt(tokenizer, example)
        prompt_ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
        if prompt != {'item_id': example['id'], 'rendered': rendered, 'input_ids': prompt_ids}:
            raise ValueError('Prompt/token identity mismatch')
        for condition in expected_conditions:
            if pending is not None and (index,condition) not in pending:continue
            name = f'response_{index:02d}_{condition}.json'
            expected_names.add(name)
            response = read(name)
            identity = {'domain':domain, 'question_index':index, 'item_id':example['id'],
                        'condition':condition, 'seed':1234+index, 'prepared_sha256':prepared_hash,
                        'evaluation_content_sha256':frozen['content_sha256'],
                        'input_token_sha256':token_hash(prompt_ids)}
            if skip_manifest is not None:
                identity.update(reasoning_end_prefilled=True, extraction_boundary_source='input_prefill',
                                phase_manifest_sha256=canonical_hash(skip_manifest), masks_sha256=phase_frozen['masks_sha256'])
            if any(response.get(k) != v for k,v in identity.items()):
                raise ValueError('Response identity mismatch')
            ids = response['output_ids']
            if not isinstance(ids,list) or not ids or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError('Invalid output tokens')
            if len(ids) != response['output_tokens'] or len(ids) > generation['max_new_tokens']:
                raise ValueError('Output length mismatch')
            stop = response['stop_reason']
            if stop not in ('eos','length','time') or (stop == 'eos') != (ids[-1] in eos):
                raise ValueError('Invalid stop reason')
            if stop == 'length' and len(ids) != generation['max_new_tokens']:
                raise ValueError('Premature length stop')
            if tokenizer.decode(ids, skip_special_tokens=False) != response['raw_text']:
                raise ValueError('Raw text/token mismatch')
            if skip_manifest is None:
                expected_parse = extract_final_answer(response['raw_text'], truncated=stop != 'eos')
            else:
                from scripts.lfm_skip_matched import parse_skipped
                expected_parse = parse_skipped(response['raw_text'], stop)
            if response['parsed'] != expected_parse:
                raise ValueError('Parsed answer mismatch')
            cases.append({'example':example, 'response':response,
                          'response_sha256':files[name], 'example_sha256':canonical_hash(example)})
    if audit_indices is None and {p.name for p in directory.glob('response_*.json')} != expected_names:
        raise ValueError('Unexpected or missing response files')
    bundle = {'schema':'lfm_domain_grading_v1', 'domain':domain, 'protocol_sha256':protocol_hash,
              'prepared_sha256':prepared_hash, 'sandbox_id':launch['sandbox_id'],
              'launch_source_commit':launch['config']['source_commit'],
              'source_artifacts':files, 'cases':cases,
              'scope':'32 frozen questions; exploratory; incomplete responses count as failures'}
    if skip_manifest is not None:
        bundle.update(schema='lfm_seven_skip_grading_v1', phase_manifest_sha256=canonical_hash(skip_manifest),
                      limitations=['Thinking-end prefill does not guarantee suppression of reasoning'])
        if continuation is None:
            bundle['source_exception']={'path':'scripts/check_lfm_seven_skip.py',
                'sha256':expected_sources['scripts/check_lfm_seven_skip.py'],
                'commit':'e61128d','reason':'Audited extra read-only recovery helper'}
    if audit_indices is not None:
        bundle.update(schema='lfm_saved_matched_audit_v1',audit_indices=audit_indices,
                      scope='Post-hoc saved matched prefix, not complete benchmark; cutoffs count as failures')
    if continuation is not None:
        bundle.pop('source_exception', None)
        bundle.update(schema='lfm_missing_only_grading_v1', continuation_manifest=continuation,
                      continuation_manifest_sha256=canonical_hash(continuation),
                      scope='Only newly generated exact complement; old answers and grades are immutable')
    if partial_terminal is not None:
        bundle.update(partial_terminal=partial_terminal,
                      scope='Terminal incomplete continuation; grade saved prefix only; missing answers are not failures')
    bundle['bundle_sha256'] = canonical_hash(bundle)
    return bundle
