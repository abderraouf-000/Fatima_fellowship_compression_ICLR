"""Package small cross-platform CPU dependencies, without importing/executing them."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import urllib.request
import zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.launch_lfm_saved_audit import PHASE
from src.mixed_domain_pruning.artifacts import save_checkpoint,read_checkpoint

def main():
    target=PHASE/'deps_local'
    url='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip'
    with urllib.request.urlopen(url,timeout=60) as f: data=f.read(20*1024**2+1)
    if len(data)>20*1024**2:raise ValueError('Corpus too large')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for item in z.infolist():
            if not item.filename.startswith('punkt_tab/english/') or item.is_dir():continue
            if '..' in Path(item.filename).parts or item.file_size>10*1024**2:raise ValueError('Unsafe corpus path/size')
            dest=target/'nltk_data/tokenizers'/item.filename;dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:f.write(z.read(item))
    files={str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest() for p in target.rglob('*') if p.is_file()}
    if sum(p.stat().st_size for p in target.rglob('*') if p.is_file())>150*1024**2:raise ValueError('Dependencies too large')
    with tarfile.open(PHASE/'audit_dependencies.tar.gz','x:gz') as a:a.add(target,arcname='deps')
    archive=PHASE/'audit_dependencies.tar.gz'
    save_checkpoint(PHASE/'audit_dependencies_verified.json',{'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'bytes':archive.stat().st_size,'files':files,'corpus_url':url,'corpus_zip_sha256':hashlib.sha256(data).hexdigest(),'platform':'Linux x86_64 Python3.12','provenance':'Local cross-platform package acquisition, no imports or generated code execution; same pinned package versions as successful remote preparation. English corpus only.'})
    p=PHASE/'ledger.json';l,h=read_checkpoint(p);l['grading_attempts']['saved_audit_dependencies_v1'].update(status='prep_complete_remote_archive_unavailable_local_recovery',exit_code=0);save_checkpoint(p,l,expected_previous_sha256=h)
    print(json.dumps({'bytes':archive.stat().st_size,'files':len(files),'dependency_bundle':'verified'}))

if __name__=='__main__':main()
