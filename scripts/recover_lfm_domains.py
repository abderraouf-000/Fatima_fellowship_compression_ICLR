"""Preserve bounded checksummed snapshots from domain volumes. No cloud writes."""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.launch_lfm_domains import PREP
from src.mixed_domain_pruning.artifacts import read_checkpoint, save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


def main():
    import modal
    ledger = read_checkpoint(PREP/'new_study_ledger.json')[0]
    stamp = str(time.time_ns())
    destination = PREP/'recovered'/stamp
    def recover(pair):
        _, record = pair
        domain = record['config']['domain']
        volume = modal.Volume.from_name(f'lfm-domain-{domain}-20261018', version=2)
        files = {}
        total = 0
        for entry in volume.iterdir('/run', recursive=False):
            name = Path(entry.path).name
            if not name.endswith('.json') or name == 'accumulators.json':
                continue
            if entry.size > 16*1024**2 or len(files) >= 180:
                raise ValueError('Remote snapshot exceeds bound')
            data = bytearray()
            for chunk in volume.read_file(entry.path):
                data.extend(chunk)
                if len(data) > 16*1024**2:
                    raise ValueError('Remote file exceeds bound')
            total += len(data)
            if total > 128*1024**2:
                raise ValueError('Remote domain exceeds bound')
            envelope = json.loads(data)
            if (set(envelope) != {'schema_version','payload','payload_sha256'}
                    or envelope['schema_version'] != 1
                    or canonical_hash(envelope['payload']) != envelope['payload_sha256']):
                raise ValueError('Corrupt remote artifact')
            save_checkpoint(destination/domain/name, envelope['payload'])
            files[name] = envelope['payload_sha256']
        return domain, {'files':files,'bytes':total,'sandbox_id':record['sandbox_id'],
                        'note':'Non-atomic live snapshot; completion admission required before grading'}
    records = [(k,v) for k,v in ledger['reservations'].items() if k.startswith('generate:')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        results = dict(pool.map(recover, records))
    save_checkpoint(destination/'manifest.json', {'recovered_epoch':time.time(),'domains':results})
    print(json.dumps({'directory':str(destination), 'domains':{k:len(v['files']) for k,v in results.items()}}))


if __name__ == '__main__': main()
