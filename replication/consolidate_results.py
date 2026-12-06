"""Consolidate the complete Qwen study locally, without cloud calls or grading.

This reads immutable recovered outputs and existing isolated-CPU grades. It
reuses report_results' verification in a temporary evidence view, leaving the
live score_snapshot.json untouched. Publication requires all 90 evaluations.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

from replication import report_results
from replication.frozen_tasks import TASK_SETTINGS
from replication.grade_saved import normalized
from replication.protocol import COMMIT, DATASETS, METHODS, MODEL, MODEL_REVISION, SEEDS, TASKS, digest, inventory


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / 'replication_evidence'
METRIC_COLUMNS = (
    ('HumanEval pass@1 (%)', 'humaneval', 'pass@1'),
    ('MBPP pass@1 (%)', 'mbpp', 'pass_at_1'),
    ('GSM8K strict (%)', 'gsm8k', 'exact_match,strict-match'),
    ('GSM8K flexible (%)', 'gsm8k', 'exact_match,flexible-extract'),
    ('Math500 exact (%)', 'minerva_math500', 'exact_match,none'),
    ('Math500 math_verify (%)', 'minerva_math500', 'math_verify,none'),
    ('MathQA accuracy (%)', 'mathqa', 'acc,none'),
    ('MathQA normalized accuracy (%)', 'mathqa', 'acc_norm,none'),
)
METHOD_LABELS = {'replaceablity_only_score': 'Replaceability', 'reap_score': 'REAP', 'least_frequency': 'Frequency'}
CALIBRATION_LABELS = {'codealpaca': 'CodeAlpaca', 'tulu_math': 'Tulu math', 'mixture': 'Mixture (30/35/35)'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def finite_score(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Official metric must be a finite fraction in [0, 1]')
    return float(value)


def validate_complete_report(report, rows):
    expected = {row['identity']: row for row in rows if row['kind'] == 'evaluation'}
    results = report.get('results', [])
    actual = [result.get('identity') for result in results]
    if (len(expected) != 90 or report.get('expected_evaluations') != 90
            or report.get('graded') != 90 or len(actual) != 90
            or len(set(actual)) != 90 or set(actual) != set(expected)):
        raise ValueError('Final consolidation requires all 90 exact inventory evaluations graded')
    for result in results:
        row = expected[result['identity']]
        task = row['config']['eval_task']
        fields = {'calibration': row['calibration'], 'seed': row['seed'],
                  'method': row['config']['pruning_strategy'], 'task': task,
                  'status': 'graded', 'questions': TASK_SETTINGS[task]['count']}
        if any(result.get(key) != value for key, value in fields.items()):
            raise ValueError('Final result configuration or coverage mismatch')
        metrics = {key for _, name, key in METRIC_COLUMNS if name == task}
        if set(result['metrics']) != metrics:
            raise ValueError('Unexpected or missing official metric variants: ' + task)
        for value in result['metrics'].values():
            finite_score(value)
    return {result['identity']: result for result in results}


def validated_layers(mask, identity):
    if mask.get('identity') != identity or set(mask.get('layers', {})) != {str(i) for i in range(48)}:
        raise ValueError('Mask identity or 48-layer coverage mismatch')
    layers = mask['layers']
    for dropped in layers.values():
        if (not isinstance(dropped, list) or len(dropped) != 64
                or any(type(expert) is not int or not 0 <= expert < 128 for expert in dropped)
                or len(set(dropped)) != 64):
            raise ValueError('Each layer must drop 64 unique experts from the 128 original experts')
    return {str(i): sorted(layers[str(i)]) for i in range(48)}


def verify_coding_binding(bundle, saved, identity, task, source_sha256):
    filter_name = 'create_test' if task == 'humaneval' else 'none'
    expected = {'identity': identity, 'task': task, 'filter': filter_name,
                'task_config': saved['replication_original_configs'][task],
                'source_sha256': source_sha256,
                'samples': [sample for sample in saved['samples'][task] if sample['filter'] == filter_name]}
    if bundle != expected:
        raise ValueError('Coding bundle differs from the exact saved answers, original tests or task settings')


def record_configuration_mask(masks_by_configuration, configuration, task, mask):
    entry = masks_by_configuration.setdefault(configuration, {'layers': mask, 'tasks': []})
    if entry['layers'] != mask:
        raise ValueError('Pruning mask differs across benchmarks in one configuration')
    if task in entry['tasks']:
        raise ValueError('Duplicate benchmark mask in one configuration')
    entry['tasks'].append(task)


def verify_aggregation(result, saved, grade=None):
    """Check arithmetic only; never execute an answer or invoke a task checker."""
    task = result['task']
    for metric, aggregate in result['metrics'].items():
        if task in ('humaneval', 'mbpp'):
            values = [sample['metrics'][metric] for sample in grade['samples']]
        else:
            name, filter_name = metric.split(',', 1)
            values = [sample[name] for sample in saved['samples'][task] if sample['filter'] == filter_name]
        if len(values) != TASK_SETTINGS[task]['count']:
            raise ValueError('Official metric aggregation coverage mismatch')
        calculated = math.fsum(finite_score(value) for value in values) / len(values)
        if not math.isclose(calculated, finite_score(aggregate), rel_tol=0, abs_tol=1e-12):
            raise ValueError('Saved aggregate disagrees with per-question official metrics')


def verify_original_receipt(identity, expected_hash, original_raw, verified):
    if sha(original_raw) != expected_hash or verified.get('receipt_sha256') != expected_hash:
        raise ValueError('An original completed receipt hash changed: ' + identity)
    if json.loads(original_raw) != verified.get('receipt'):
        raise ValueError('An original completed receipt changed: ' + identity)


def run_verified_report(evidence):
    """Reuse the existing verifier without rewriting its live snapshot."""
    with tempfile.TemporaryDirectory(prefix='qwen-final-verification-') as temporary:
        view = Path(temporary)
        (view / 'recovered').symlink_to(evidence / 'recovered', target_is_directory=True)
        for path in evidence.glob('grade_*.results.json'):
            (view / path.name).symlink_to(path)
        original = report_results.EVIDENCE
        try:
            report_results.EVIDENCE = view
            with contextlib.redirect_stdout(io.StringIO()):
                report_results.main()
        finally:
            report_results.EVIDENCE = original
        return json.loads((view / 'score_snapshot.json').read_text())


def configuration_table(results):
    lookup = {(r['calibration'], r['seed'], r['method'], r['task']): r for r in results}
    if len(lookup) != 90:
        raise ValueError('Duplicate or missing configuration/task rows')
    table = []
    for calibration in DATASETS:
        for seed in SEEDS:
            for method in METHODS:
                row = {'Calibration': CALIBRATION_LABELS[calibration], 'Seed': seed,
                       'Method': METHOD_LABELS[method], 'Pruning (%)': 50}
                for column, task, metric in METRIC_COLUMNS:
                    row[column] = 100 * finite_score(lookup[(calibration, seed, method, task)]['metrics'][metric])
                table.append(row)
    if len(table) != 18:
        raise ValueError('Expected exactly 18 pruned configurations')
    return table


def validate_evidence(evidence):
    evidence = Path(evidence).resolve()
    rows = inventory()
    report = run_verified_report(evidence)
    results = validate_complete_report(report, rows)
    evaluations = [row for row in rows if row['kind'] == 'evaluation']
    inputs = {}

    def read(path):
        path = Path(path)
        relative = str(path.relative_to(evidence))
        raw = path.read_bytes()
        record = {'bytes': len(raw), 'sha256': sha(raw)}
        if relative in inputs and inputs[relative] != record:
            raise ValueError('Input changed during consolidation: ' + relative)
        inputs[relative] = record
        return raw

    grades = {}
    for path in sorted(evidence.glob('grade_*.results.json')):
        value = json.loads(read(path))
        identity = value['identity']
        if identity in grades:
            raise ValueError('More than one final grade file for an evaluation')
        grades[identity] = (path, value)
    expected_coding = {row['identity'] for row in evaluations if row['config']['eval_task'] in ('humaneval', 'mbpp')}
    if len(expected_coding) != 36 or set(grades) != expected_coding:
        raise ValueError('Expected exactly 36 hash-bound coding grades')

    masks_by_configuration = {}
    verified_by_identity = {}
    artifact_checks = []
    for row in evaluations:
        identity = row['identity']
        folder = evidence / 'recovered' / identity
        verified = json.loads(read(folder / 'verified.json'))
        verified_by_identity[identity] = verified
        if verified['operation'] != row or verified['receipt'].get('identity') != identity or verified['receipt'].get('status') != 'complete':
            raise ValueError('Recovered receipt or operation identity mismatch')
        artifacts = verified['receipt']['artifacts']
        expected_names = {identity + '.samples.json', identity + '.masks.json'}
        if len(artifacts) != 2 or {Path(a['path']).name for a in artifacts} != expected_names:
            raise ValueError('Expected exactly one saved-answer file and one mask file')
        loaded = {}
        for artifact in artifacts:
            expected_prefix = '/outputs/qwen-two-seed-20261206/receipts/' + identity
            if not artifact['path'].startswith(expected_prefix):
                raise ValueError('Unexpected recovered artifact path')
            name = Path(artifact['path']).name
            raw = read(folder / name)
            if len(raw) != artifact['bytes'] or sha(raw) != artifact['sha256']:
                raise ValueError('Recovered artifact integrity mismatch')
            loaded[name] = json.loads(raw)
        mask = validated_layers(loaded[identity + '.masks.json'], identity)
        configuration = (row['calibration'], row['seed'], row['config']['pruning_strategy'])
        record_configuration_mask(masks_by_configuration, configuration, row['config']['eval_task'], mask)
        task = row['config']['eval_task']
        saved = loaded[identity + '.samples.json']
        if normalized(saved['replication_original_configs'][task]) != normalized(TASK_SETTINGS[task]['config']):
            raise ValueError('Saved task settings differ from the frozen scientific protocol')
        if saved['n-samples'][task]['effective'] != TASK_SETTINGS[task]['count']:
            raise ValueError('Saved task effective split count changed')
        grade = None
        if task in ('humaneval', 'mbpp'):
            bundle_raw = read(folder / 'grading_bundle.json')
            bundle = json.loads(bundle_raw)
            grade_path, grade = grades[identity]
            if grade['bundle_sha256'] != sha(bundle_raw):
                raise ValueError('Coding grade belongs to another bundle')
            verify_coding_binding(bundle, saved, identity, task, inputs[str((folder / (identity + '.samples.json')).relative_to(evidence))]['sha256'])
            if grade['metrics'] != results[identity]['metrics']:
                raise ValueError('Grade changed after report verification')
        verify_aggregation(results[identity], saved, grade)
        artifact_checks.append({'identity': identity, 'receipt_sha256': verified['receipt_sha256'],
                                'sample_sha256': inputs[str((folder / (identity + '.samples.json')).relative_to(evidence))]['sha256'],
                                'mask_file_sha256': inputs[str((folder / (identity + '.masks.json')).relative_to(evidence))]['sha256']})

    if len(masks_by_configuration) != 18:
        raise ValueError('Expected 18 distinct calibration/seed/method configurations')
    mask_checks = []
    for (calibration, seed, method), entry in masks_by_configuration.items():
        if len(entry['tasks']) != 5 or set(entry['tasks']) != set(TASKS):
            raise ValueError('Each configuration must cover all five benchmarks')
        mask_checks.append({'calibration': calibration, 'seed': seed, 'method': method,
                            'layers': 48, 'dropped_experts_per_layer': 64,
                            'mask_sha256': digest(entry['layers']), 'benchmarks_with_identical_mask': 5})

    original_raw = read(evidence / 'continuation_02_manifest.json')
    original = json.loads(original_raw)
    revised_raw = read(evidence / 'continuation_02_manifest_v2.json')
    revised = json.loads(revised_raw)
    launch = json.loads(read(evidence / 'gpu_continuation_02.json'))
    if revised['parent_manifest_sha256'] != sha(original_raw) or launch['manifest_sha256'] != sha(revised_raw):
        raise ValueError('Original stopped-study manifest chain changed')
    original_launch_raw = read(evidence / 'gpu_launch_01.json')
    if original['original_ledger_sha256'] != sha(original_launch_raw):
        raise ValueError('Original launch ledger changed')
    original_completed = [item for group in original['groups'].values() for item in group['completed'] if item['identity'] in results]
    if len(original_completed) != 66 or len({item['identity'] for item in original_completed}) != 66:
        raise ValueError('Expected exactly 66 original completed evaluations')
    for item in original_completed:
        identity = item['identity']
        raw = read(evidence / 'continuation_02_receipt_snapshot' / (identity + '.complete.json'))
        verify_original_receipt(identity, item['receipt_sha256'], raw, verified_by_identity[identity])

    # All source bytes are rechecked before writing any final artifact.
    for relative, record in inputs.items():
        path = evidence / relative
        if path.stat().st_size != record['bytes'] or sha(path.read_bytes()) != record['sha256']:
            raise ValueError('Evidence changed during final verification: ' + relative)
    now = datetime.now(timezone.utc)
    return {
        'schema_version': 1, 'status': 'complete_verified',
        'verified_at_utc': now.isoformat(), 'verified_at_ist': now.astimezone(ZoneInfo('Asia/Kolkata')).isoformat(),
        'scope': {'model': MODEL, 'model_revision': MODEL_REVISION, 'scientific_source_commit': COMMIT,
                  'calibrations': list(DATASETS), 'seeds': list(SEEDS), 'methods': list(METHODS),
                  'pruning_ratio': 0.5, 'configurations': 18, 'evaluations': 90,
                  'questions_per_benchmark': {task: TASK_SETTINGS[task]['count'] for task in TASKS}},
        'policy': report['policy'],
        'validation': {'recovered_evaluations_verified': 90, 'saved_answer_files_verified': 90,
                       'mask_files_verified': 90, 'coding_grade_bundles_verified': 36,
                       'unchanged_original_completed_receipts': 66,
                       'official_metric_aggregations_verified': 90,
                       'mask_consistency': mask_checks},
        'results': report['results'], 'configuration_table_percent': configuration_table(report['results']),
        'artifact_checks': artifact_checks, 'input_root': str(evidence), 'input_files': inputs,
        'limitations': ['This package contains the 50% pruning, seeds 1005 and 1006 study only.',
                        'No unpruned baseline or 25% pruning results are added.',
                        'Official metric variants are retained separately; no cross-benchmark average or winner is inferred.',
                        'Consolidation performs local integrity and arithmetic checks only; it does not rerun generation or execute generated programs.'],
    }


def publish(evidence, output_dir):
    evidence = Path(evidence).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError('Final output directory already exists; refusing overwrite: ' + str(output_dir))
    if not output_dir.is_relative_to(evidence):
        raise ValueError('Final output must be a new directory under the evidence root')
    final = validate_evidence(evidence)
    output_dir.mkdir(parents=False, exist_ok=False)
    json_path = output_dir / 'final_results.json'
    with json_path.open('x') as handle:
        json.dump(final, handle, indent=2, allow_nan=False)
        handle.write('\n')
    csv_path = output_dir / 'results.csv'
    table = final['configuration_table_percent']
    with csv_path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        for row in table:
            writer.writerow({key: f'{value:.4f}' if key in {c[0] for c in METRIC_COLUMNS} else value for key, value in row.items()})
    checksums = {'algorithm': 'sha256', 'files': {path.name: {'sha256': sha(path.read_bytes()), 'bytes': path.stat().st_size} for path in (json_path, csv_path)}}
    with (output_dir / 'SHA256SUMS.json').open('x') as handle:
        json.dump(checksums, handle, indent=2)
        handle.write('\n')
    return {'status': 'complete_verified', 'evaluations': 90, 'configurations': 18, 'output_dir': str(output_dir), 'files': list(checksums['files']) + ['SHA256SUMS.json']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.evidence, args.output_dir), indent=2))


if __name__ == '__main__':
    main()
