"""Prepare the codealpaca coding repeat from verified local records. Read-only, no Modal."""
import csv
import json
from pathlib import Path

from replication import protocol, ratio25_protocol
from replication.frozen_tasks import TASK_SETTINGS
from replication.ratio25_results import sha
from replication.squared_grading import bundles, FENCE
from replication.squared_reap import (ROOT, SOURCE_TREE, PHASE, GRADER, CACHE, STRATEGY,
    MASKS, inventory, verify_masks, verify_samples)

EVIDENCE = ROOT/'replication_evidence'
PAPER = ROOT.parent/'dap_paper_2026-12-16'
AUDIT = PAPER/'direction_audit_2026-12-17'
REPLAY = PAPER/'humaneval_regrade_2026-12-17'
ARCHIVE = {
    25: ('ratio25_20261207/final_results_20261207/final_results.json',
         'd15d6bd2442c70ac6821f8514e1c8a604c3feda1cdaca21a2c415a6957991179'),
    50: ('final_20261206_two_seed_50pct/final_results.json',
         '8ae9cdf496c48ecc0268cbe64e2f4d076ee45037351769ca164358c78c78f175'),
}


def checked(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError('Changed evidence: ' + str(path))
    return raw


def require(flag, message):
    if not flag:
        raise ValueError(message)


def preflight():
    tree = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (ROOT/'src').rglob('*.py')}
    require(protocol.digest(tree) == SOURCE_TREE, 'Scientific source changed')
    checked(ROOT/'replication/grade_saved.py', GRADER)
    checked(EVIDENCE/'grader/coding_grader_cache.tar.gz', CACHE)
    audit = json.loads(checked(AUDIT/'evidence.json',
        '9d2e82c833aa1387ea75d3d7595acf3292a984044e952bff1fa59ab2dc3e68b5'))
    regrades = list(csv.DictReader(checked(REPLAY/'by_seed_and_recipe.csv',
        '05f7d9b393e72d0d78bd2a0bc658b7f40c61c32476d5a14e13c634b8c75f6b2c').decode().splitlines()))
    refs = ratio25_protocol.calibration_refs()
    rows = inventory()
    old = {r['identity']:r for r in protocol.inventory()+ratio25_protocol.inventory()}
    require(len(rows)==len({r['identity'] for r in rows})==8 and
            not any(r['identity'] in old for r in rows), 'Inventory collision')
    require(len({r['config']['output_dir'] for r in rows}) == 8, 'Output collision')
    durations = {'DAP':0., 'REAP':0.}
    reuse = {}
    for pct, (name, checksum) in ARCHIVE.items():
        path = EVIDENCE/name
        archive = json.loads(checked(path, checksum))
        require(archive['status']=='complete_verified' and archive['scope']['pruning_ratio']==pct/100,
                'Wrong historical run')
        def read(relative):
            return checked(path.parent.parent/relative, archive['input_files'][relative]['sha256'])
        grades = {}
        for item in archive['input_files']:
            if item.endswith('.results.json'):
                grade = json.loads(read(item))
                require(grade['identity'] not in grades, 'Duplicate grade')
                grades[grade['identity']] = grade
        for row in rows:
            if row['pruning_ratio'] != pct/100:
                continue
            seed, task = row['seed'], row['config']['eval_task']
            key = 'codealpaca_' + str(seed)
            ref = refs[key]
            receipt = json.loads(checked(EVIDENCE/'calibration_receipts'/Path(ref['receipt_path']).name,
                                         ref['receipt_sha256']))
            require(receipt['identity']==row['calibration_identity'] and receipt['status']=='complete'
                    and receipt['artifacts']==ref['artifacts'], 'Calibration mismatch')
            file = f'{key}_{pct}.json'
            source, = [s for s in audit['sources'] if s['file']==file]
            require(source['calibration']==ref['identity'], 'Summary from wrong calibration')
            summary = json.loads(checked(AUDIT/'saved'/file,source['sha256']))
            require(summary['compression_ratio']==pct/100 and not summary['exclude_hitters'], 'Mask settings changed')
            def layers(strategy):
                return {k:sorted(v['pruned_sets'][strategy]) for k,v in summary['layers'].items()}
            verify_masks(row, layers(STRATEGY))
            matched = {}
            for label, strategy in [('DAP','replaceablity_only_score'),('REAP','reap_score'),('Frequency','least_frequency')]:
                prior, = [r for r in archive['results'] if (r['calibration'],r['seed'],r['task'],r['method'])
                          == ('codealpaca',seed,task,strategy)]
                i = prior['identity']
                directory = f'recovered/{i}/'
                verified = json.loads(read(directory+'verified.json'))
                cfg = dict(old[i]['config'], output_dir=row['config']['output_dir'], pruning_strategy=STRATEGY)
                require(verified['operation']==old[i] and cfg==row['config'], 'Configuration drift')
                mask = json.loads(read(directory+i+'.masks.json'))
                require(mask['identity']==i, 'Historical mask identity')
                if label!='Frequency':
                    require(layers(strategy)=={k:sorted(v) for k,v in mask['layers'].items()}, 'Unmatched summary')
                    durations[label] += verified['receipt']['finished'] - verified['receipt']['started']
                raw = read(directory+i+'.samples.json')
                verify_samples(row,json.loads(raw))
                old_bundle = read(directory+'grading_bundle.json')
                derived = bundles(dict(row,identity=i),raw)
                require(derived['raw']==json.loads(old_bundle) and grades[i]['bundle_sha256']==sha(old_bundle)
                        and grades[i]['metrics']==prior['metrics'], 'Saved grading mismatch')
                info = dict(identity=i, pass_at_1=next(iter(prior['metrics'].values())))
                if task=='humaneval':
                    stat, = [x for x in regrades if (x['recipe'],int(x['seed']),int(x['ratio']),x['method'])
                            == ('codealpaca',seed,pct,label)]
                    require(int(stat['n'])==164 and int(stat['before'])==round(info['pass_at_1']*164)
                            and FENCE in derived, 'Regrade mismatch')
                    info['first_fence_pass_at_1'] = int(stat['after'])/164
                matched[label] = info
            reuse[row['identity']] = matched
    return dict(phase=PHASE,status='offline_checked_no_launch',evaluations=len(rows),
                answers=sum(TASK_SETTINGS[r['config']['eval_task']]['count'] for r in rows),
                calibration_passes=0, baseline_passes=0, grading_bundles=sum(len(r['grading']) for r in rows),
                archived_worker_hours={k:round(s/3600,4) for k,s in durations.items()},
                inventory=rows, comparisons=reuse)


if __name__=='__main__':
    print(json.dumps(preflight(),indent=2))
