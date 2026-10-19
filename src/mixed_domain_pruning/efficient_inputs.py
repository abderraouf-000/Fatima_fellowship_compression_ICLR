"""Offline input export and hash-bound old-answer import. No dataset download."""
from .calibration import canonical_hash, token_hash
from .efficient_eval import identity, METHODS, MODES, HARNESS_COMMIT, freeze_full_items


def render_request(tokenizer, family, row, template_sha256):
    if canonical_hash(tokenizer.chat_template) != template_sha256:
        raise ValueError('Wrong tokenizer template')
    example = row['example']
    messages = [{'role':'user','content':example['prompt']}]
    if family == 'lfm':
        native = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not native.endswith('<think>') or '</think>' in native:
            raise ValueError('Expected LFM native reasoning template')
        rendered = native + '</think>\n'
    elif family == 'gemma4':
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if not rendered.endswith('<|turn>model\n<|channel>thought\n<channel|>'):
            raise ValueError('Expected pinned Gemma thinking-off template')
    else: raise ValueError('Unknown model family')
    ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
    return dict(id=example['id'], index=row['index'], seed=row['seed'], input_ids=ids,
                decoded_input=tokenizer.decode(ids,skip_special_tokens=False), rendered=rendered,
                example=example, example_sha256=row['example_sha256'])


def prepare_domain(*, domain, family, model_id, revision, tokenizer, template_sha256,
                   model_config_sha256, calibration_sha256, masks, generation,
                   old_items, full_items, dataset_revision, seconds_per_request):
    """Full rows must be locally exported from the pinned evaluation dataset.

    MC items require their original upstream dataset_index. Generation extends
    old selected order so per-question RNG seeds do not change.
    """
    rows = freeze_full_items(old_items,full_items)
    if set(masks) != set(METHODS)-{'unpruned'}: raise ValueError('All three pruning masks required')
    if domain not in MODES: raise ValueError('Unknown domain')
    if len(dataset_revision)!=40: raise ValueError('Pin dataset revision')
    if MODES[domain]=='generation':
        requests=[render_request(tokenizer,family,r,template_sha256) for r in rows]
    else:
        requests=[dict(id=r['example']['id'], dataset_index=r['example']['dataset_index'],
                       example_sha256=r['example_sha256']) for r in rows]
        if len({r['dataset_index'] for r in requests})!=len(requests): raise ValueError('Duplicate upstream indices')
    protocol={'family':family,'domain':domain,'mode':MODES[domain],'harness_commit':HARNESS_COMMIT if MODES[domain]=='likelihood' else None,'generation':generation if MODES[domain]=='generation' else None,
              'dataset_revision':dataset_revision,'chat_template_sha256':template_sha256,
              'grading':'completed_correct_final_passes_cutoffs_fail_missing_separate_v1'}
    jobs=[]
    for method in METHODS:
        removed={} if method=='unpruned' else masks[method]
        jobs.append(dict(binding=identity(model_id=model_id,revision=revision,domain=domain,method=method,
                         mask_sha256=canonical_hash(removed),calibration_sha256=calibration_sha256,
                         protocol_sha256=canonical_hash(protocol)),
                         family=family,calibration_model_id=model_id,removed=removed,requests=requests,
                         model_config_sha256=model_config_sha256,chat_template_sha256=template_sha256,
                         generation=generation,dataset_revision=dataset_revision,batch_size=4,
                         estimated_seconds_per_request=seconds_per_request))
    return jobs


def import_lfm_response(store, request, response, *, expected_metadata, old_generation, new_generation):
    """Call only after existing strict bundle admission. Does not repair an answer.

    expected_metadata must come from the original verified phase manifest, not
    fields copied blindly from the response. Original response is retained intact.
    """
    required={'phase_manifest_sha256','masks_sha256','prepared_sha256','evaluation_content_sha256'}
    if set(expected_metadata)!=required or any(response.get(k)!=v for k,v in expected_metadata.items()):
        raise ValueError('Original phase evidence mismatch')
    if store.binding['mode']!='generation' or old_generation!=new_generation:
        raise ValueError('Changed generation protocol')
    if response['condition']!=store.binding['method'] or response['domain']!=store.binding['domain']:
        raise ValueError('Wrong condition/domain')
    if response['item_id']!=request['id'] or response['question_index']!=request['index'] or response['seed']!=request['seed']:
        raise ValueError('Changed item or seed')
    if response['input_token_sha256']!=token_hash(request['input_ids']): raise ValueError('Changed prompt tokens')
    if response['stop_reason'] not in ('eos','length','time'): raise ValueError('Invalid stop reason')
    store.put(request,response)
