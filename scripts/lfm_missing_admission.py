"""Admission for the sealed missing-only continuation; never executes answers."""
from pathlib import Path
from src.mixed_domain_pruning.calibration import canonical_hash
from src.mixed_domain_pruning.artifacts import read_checkpoint

MANIFEST_SHA256 = '8430f6aac0e496c8ea4ae364b46994d10a94ada05efc00115857ce7d51e96219'


def partial_pairs(manifest, domain, evidence):
    """Admit only a terminal saved prefix, never a completed benchmark."""
    schedule = list(validate_manifest(manifest, domain))
    if evidence.get('exit_code') != 1 or evidence.get('status') != 'stopped_deadline':
        raise ValueError('Partial admission requires verified terminal deadline stop')
    pairs = [tuple(x) for x in evidence['saved_pairs']]
    if not pairs or len(pairs) >= len(schedule) or pairs != schedule[:len(pairs)]:
        raise ValueError('Partial coverage is not the exact saved schedule prefix')
    if evidence['missing_pairs'] != [list(x) for x in schedule[len(pairs):]]:
        raise ValueError('Incorrect missing identities')
    return set(pairs)


def validate_manifest(manifest, domain):
    from scripts.lfm_seven_skip_worker import continuation_schedule
    from scripts.lfm_domain_bundle import SKIP_PHASE_SHA256
    if canonical_hash(manifest) != MANIFEST_SHA256:
        raise ValueError('Unrecognized continuation manifest')
    if manifest['original_phase_manifest_sha256'] != SKIP_PHASE_SHA256:
        raise ValueError('Wrong original phase')
    return continuation_schedule(manifest['conditions'], manifest, domain)


def verify_saved(manifest, domain):
    """Verify every old identity and checksum, including unmatched answers/cutoffs."""
    validate_manifest(manifest, domain)
    directory = Path(manifest['snapshot']) / domain
    expected = set()
    for item in manifest['domains'][domain]['saved']:
        name = f"response_{item['question_index']:02d}_{item['condition']}.json"
        if item['file'] != name:
            raise ValueError('Changed old filename')
        value, digest = read_checkpoint(directory / name)
        if digest != item['sha256'] or (value['question_index'], value['condition']) != (item['question_index'], item['condition']):
            raise ValueError('Changed old answer')
        expected.add(name)
    if {p.name for p in directory.glob('response_*.json')} != expected:
        raise ValueError('Old snapshot coverage changed')


def validate_cases(bundle):
    from scripts.lfm_domain_bundle import SKIP_PHASE_SHA256
    manifest = bundle['continuation_manifest']
    pending = set(validate_manifest(manifest, bundle['domain']))
    if 'partial_terminal' in bundle:
        pending = partial_pairs(manifest, bundle['domain'], bundle['partial_terminal'])
    if bundle['continuation_manifest_sha256'] != MANIFEST_SHA256 or bundle['phase_manifest_sha256'] != SKIP_PHASE_SHA256:
        raise ValueError('Changed phase binding')
    if bundle['prepared_sha256'] != manifest['domains'][bundle['domain']]['prepared_sha256']:
        raise ValueError('Changed prepared data')
    seen = set()
    for case in bundle['cases']:
        r, e = case['response'], case['example']
        pair = (r['question_index'], r['condition'])
        if pair not in pending or pair in seen:
            raise ValueError('Unexpected or duplicate continuation pair')
        seen.add(pair)
        if canonical_hash(r) != case['response_sha256'] or canonical_hash(e) != case['example_sha256']:
            raise ValueError('Changed case')
        if (r['item_id'] != e['id'] or r['domain'] != bundle['domain']
                or r['prepared_sha256'] != bundle['prepared_sha256']
                or r['phase_manifest_sha256'] != SKIP_PHASE_SHA256
                or r['masks_sha256'] != manifest['domains'][bundle['domain']]['masks_sha256']):
            raise ValueError('Wrong case identity')
    if seen != pending:
        raise ValueError('Incomplete continuation bundle')
    return bundle['cases']
