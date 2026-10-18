"""Trusted CPU-only dependency preparation; never receives model answers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

PACKAGES = ['math-verify==0.8.0', 'nltk==3.9.1', 'langdetect==1.0.9',
            'absl-py==2.1.0', 'immutabledict==4.2.1']

def main():
    target = Path('/tmp/audit_dependencies')
    target.mkdir(exist_ok=False)
    subprocess.run(['/.uv/uv','pip','install','--python',sys.executable,'--target',str(target),
                    '--no-cache',*PACKAGES], check=True, timeout=360)
    sys.path.insert(0,str(target))
    import nltk
    nltk.download('punkt_tab',download_dir=str(target/'nltk_data'),raise_on_error=True,quiet=True)
    files={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in target.rglob('*') if p.is_file() and '__pycache__' not in str(p)}
    (target/'manifest.json').write_text(json.dumps({'python':sys.version,'requested':PACKAGES,'files':files}))
    with tarfile.open('/tmp/audit_dependencies.tar.gz','w:gz') as archive:
        archive.add(target,arcname='deps',filter=lambda info: None if '__pycache__' in info.name else info)
    archive=Path('/tmp/audit_dependencies.tar.gz')
    if archive.stat().st_size>64*1024**2:raise ValueError('Dependency bundle oversized')
    print(json.dumps({'dependency_archive':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'bytes':archive.stat().st_size}),flush=True)

if __name__=='__main__':main()
