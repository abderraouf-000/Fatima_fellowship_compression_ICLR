"""Build a local score snapshot from verified outputs; never run model programs."""
import hashlib
import json
import time
from pathlib import Path

from replication.frozen_tasks import TASK_SETTINGS
from replication.protocol import atomic_json, inventory

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'replication_evidence'


def main():
    grades = {}
    for path in EVIDENCE.glob('grade_*.results.json'):
        value = json.loads(path.read_text())
        identity = value['identity']
        if identity in grades and grades[identity] != value:
            raise ValueError('Conflicting grades')
        grades[identity] = value
    output = []
    for row in inventory():
        if row['kind'] != 'evaluation':
            continue
        identity = row['identity']
        folder = EVIDENCE / 'recovered' / identity
        result = dict(identity=identity, calibration=row['calibration'], seed=row['seed'],
                      method=row['config']['pruning_strategy'], task=row['config']['eval_task'],
                      status='not_recovered', metrics=None)
        output.append(result)
        if not (folder / 'verified.json').exists():
            continue
        verified = json.loads((folder / 'verified.json').read_text())
        if verified['operation'] != row:
            raise ValueError('Operation mismatch')
        for artifact in verified['receipt']['artifacts']:
            data = (folder / Path(artifact['path']).name).read_bytes()
            if len(data) != artifact['bytes'] or hashlib.sha256(data).hexdigest() != artifact['sha256']:
                raise ValueError('Artifact changed')
        task = result['task']
        saved = json.loads((folder / (identity + '.samples.json')).read_text())
        samples = saved['samples'][task]
        count = TASK_SETTINGS[task]['count']
        expected_filters = {'strict-match', 'flexible-extract'} if task == 'gsm8k' else ({'create_test'} if task == 'humaneval' else {'none'})
        if {x['filter'] for x in samples} != expected_filters:
            raise ValueError('Unexpected result filters')
        for name in expected_filters:
            filtered = [x for x in samples if x['filter'] == name]
            if len(filtered) != count or {x['doc_id'] for x in filtered} != set(range(count)):
                raise ValueError('Incomplete or duplicate sample coverage')
        result.update(status='grading_pending', questions=count)
        if task in ('humaneval', 'mbpp'):
            if identity not in grades:
                continue
            grade = grades[identity]
            bundle = folder / 'grading_bundle.json'
            if hashlib.sha256(bundle.read_bytes()).hexdigest() != grade['bundle_sha256']:
                raise ValueError('Grade belongs to another bundle')
            if {x['doc_id'] for x in grade['samples']} != {x['doc_id'] for x in samples} or len(grade['samples']) != count:
                raise ValueError('Grade coverage mismatch')
            metrics = grade['metrics']
        else:
            metrics = {key: value for key, value in saved['results'][task].items()
                       if ',' in key and 'stderr' not in key}
            if not metrics:
                raise ValueError('Missing official metrics')
        result.update(status='graded', metrics=metrics)
    report = dict(checked_at=time.time(), expected_evaluations=90, results=output,
                  graded=sum(x['status'] == 'graded' for x in output),
                  policy='Official frozen task metrics; missing/pending results are not zero scores.')
    atomic_json(EVIDENCE / 'score_snapshot.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'results'}))


if __name__ == '__main__':
    main()
