"""Pure saved-response admission; never executes code or starts resources.

Caller must separately authenticate the bundle, runtime, source, masks and
rendered prompts against launch evidence. This module binds each admitted
program to its frozen original test and recomputes extraction from saved text.
"""
import math
from scripts.lfm_decoding_check import check_result, full_items
from src.mixed_domain_pruning.calibration import canonical_hash


def validate_attempt_schedule(manifest, status, response_names):
    """Require an exact attempted prefix; retain every never-attempted pair."""
    items = full_items(manifest)
    schedule = [f"{item['item_id']}__{condition}" for item in items
                for condition in manifest['conditions']]
    records = status.get('records')
    if (status.get('maximum_attempts') != len(schedule)
            or status.get('generated_code_executed') is not False
            or status.get('status') not in ('complete', 'failed_or_deadline')
            or not isinstance(records, dict)):
        raise ValueError('Missing terminal study status')
    n = len(records)
    if set(records) != set(schedule[:n]) or set(response_names) != set(records):
        raise ValueError('Missing/extra response or non-prefix attempted schedule')
    interrupted = []
    for key in schedule[:n]:
        state = records[key].get('state')
        if state not in ('finished', 'interrupted'):
            raise ValueError('Unresolved inflight record')
        if state == 'interrupted':
            interrupted.append(key)
    if interrupted and interrupted != schedule[n-1:n]:
        raise ValueError('Only the last attempted pair may be interrupted')
    if status['status'] == 'complete' and (n != len(schedule) or interrupted):
        raise ValueError('Complete status contradicts coverage')
    return schedule[:n], schedule[n:]


def verify_record_summary(summary, result):
    """Reconcile status against saved text; no inference of correctness."""
    if summary.get('tokens') != len(result['generated_token_ids']):
        raise ValueError('Status token count differs')
    if summary.get('state') == 'finished':
        expected = dict(state='finished', finish_reason=result['finish_reason'],
                        tokens=len(result['generated_token_ids']),
                        seconds=result['elapsed_seconds'],
                        final_answer=result['extraction']['complete'])
    elif summary.get('state') == 'interrupted':
        expected = dict(state='interrupted', tokens=len(result['generated_token_ids']))
    else:
        raise ValueError('Unresolved record')
    if summary != expected:
        raise ValueError('Status summary differs from saved response')


def prepare_case(manifest, item_id, condition, result, prompt, mask, *, interrupted=False):
    items = {item['item_id']: item for item in full_items(manifest)}
    if item_id not in items or condition not in manifest['conditions']:
        raise ValueError('Unknown frozen question/condition')
    item = items[item_id]
    elapsed = result.get('elapsed_seconds')
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid response timing')
    tokens = result.get('generated_token_ids')
    if not isinstance(tokens, list) or len(tokens) > 2048 or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError('Invalid saved tokens')
    if result.get('finish_reason') not in ('eos', 'token_limit', 'time_cutoff', 'error'):
        raise ValueError('Unknown stop reason')
    if not isinstance(result.get('raw_text'), str):
        raise ValueError('Missing raw response')
    expected = check_result(item, result['raw_text'], tokens, result['finish_reason'], elapsed, True)
    if not interrupted:
        expected.update(condition=condition, item_id=item_id,
                        mask_sha256=canonical_hash(mask), prompt_sha256=canonical_hash(prompt))
    if expected != result:
        raise ValueError('Response identities or extraction differ from saved evidence')
    if interrupted:
        return None, 'interrupted'
    if not result['extraction']['complete']:
        return None, result['extraction']['status']
    if result.get('coding', {}).get('status') != 'ready_for_sandbox':
        return None, 'invalid_code_format'
    return {
        'case_id': f'{item_id}__{condition}', 'item_id': item_id,
        'response_sha256': canonical_hash(result), 'code': result['coding']['code'],
        'test': item['grader']['reference'], 'entry_point': item['grader']['entry_point']
    }, 'ready_for_isolated_grading'
