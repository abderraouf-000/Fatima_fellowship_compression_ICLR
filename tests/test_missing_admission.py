import copy
from contextlib import ExitStack
from unittest.mock import patch
import pytest
from tests.test_seven_skip_bundle import SkipBundleTests, Tokenizer
from scripts.lfm_domain_bundle import build_bundle
from scripts.lfm_missing_admission import validate_cases
from scripts.lfm_seven_skip_worker import schedule
from src.mixed_domain_pruning.artifacts import save_checkpoint
from src.mixed_domain_pruning.calibration import canonical_hash


@pytest.fixture
def fixture():
    f=SkipBundleTests();f.setUp()
    full=list(schedule(f.config['conditions'])); pending=full[-3:]
    f.continuation={'original_phase_manifest_sha256':f.manifest_hash,'conditions':f.config['conditions'],
        'domains':{'science':{'pending':[list(x) for x in pending],
        'saved':[{'question_index':i,'condition':m} for i,m in full[:-3]],
        'prepared_sha256':canonical_hash(f.prepared), 'model_sha256':canonical_hash(f.artifacts['model.json']),
        'statistics_sha256':canonical_hash({}),'masks_sha256':canonical_hash({})}}}
    f.artifacts['continuation_manifest.json']=copy.deepcopy(f.continuation)
    f.artifacts['status.json']['completed_responses']=3
    f.artifacts['runtime.json']['source_files']={}
    f.artifacts={n:v for n,v in f.artifacts.items() if not n.startswith('response_') or (v['question_index'],v['condition']) in pending}
    yield f
    f.doCleanups()


def build(f, partial=None):
    for n,v in f.artifacts.items():save_checkpoint(f.root/n,v)
    with ExitStack() as s:
        for name in ('verify_prepared','verify_scoring'):s.enter_context(patch('scripts.lfm_domain_bundle.'+name))
        s.enter_context(patch('scripts.lfm_domain_bundle.SKIP_PHASE_SHA256',f.manifest_hash))
        s.enter_context(patch('scripts.lfm_missing_admission.MANIFEST_SHA256',canonical_hash(f.continuation)))
        b=build_bundle(f.root,f.prepared,f.config,f.launch,Tokenizer(),skip_manifest=f.manifest,continuation=f.continuation,partial_terminal=partial)
        validate_cases(b)
        return b


def test_terminal_partial_prefix(fixture):
    f=fixture
    pairs=f.continuation['domains']['science']['pending']
    i,m=pairs[-1];del f.artifacts[f'response_{i:02d}_{m}.json']
    f.artifacts['status.json'].update(status='stopped_deadline',completed_responses=2)
    evidence={'exit_code':1,'status':'stopped_deadline','saved_pairs':pairs[:2],'missing_pairs':pairs[2:]}
    b=build(f,evidence)
    assert len(b['cases'])==2 and b['partial_terminal']['missing_pairs']==pairs[2:]
    with pytest.raises(ValueError):build(f)


@pytest.mark.parametrize('mutation',['running','missing','gap','extra'])
def test_partial_evidence_rejected(fixture,mutation):
    from scripts.lfm_missing_admission import partial_pairs
    f=fixture;pairs=f.continuation['domains']['science']['pending']
    evidence={'exit_code':1,'status':'stopped_deadline','saved_pairs':pairs[:2],'missing_pairs':pairs[2:]}
    if mutation=='running':evidence['exit_code']=None
    if mutation=='missing':evidence['missing_pairs']=[]
    if mutation=='gap':evidence['saved_pairs']=pairs[1:]
    if mutation=='extra':evidence['saved_pairs']=pairs
    with patch('scripts.lfm_missing_admission.MANIFEST_SHA256',canonical_hash(f.continuation)),patch('scripts.lfm_domain_bundle.SKIP_PHASE_SHA256',f.manifest_hash),pytest.raises(ValueError):
        partial_pairs(f.continuation,'science',evidence)


def test_complement_only(fixture):
    b=build(fixture)
    assert len(b['cases'])==3
    assert b['schema']=='lfm_missing_only_grading_v1'
    assert 'source_exception' not in b


@pytest.mark.parametrize('mutation',['source','prompt','tokens','status','manifest','model','missing','overlap'])
def test_refuses_changed_evidence(fixture,mutation):
    f=fixture
    response=next(n for n in f.artifacts if n.startswith('response_'))
    if mutation=='source':f.artifacts['runtime.json']['source_files']={'scripts/unexpected.py':'bad'}
    elif mutation=='prompt':f.artifacts['prompt_31.json']['rendered']='wrong'
    elif mutation=='tokens':f.artifacts[response]['raw_text']='wrong'
    elif mutation=='status':f.artifacts['status.json']['completed_responses']=2
    elif mutation=='manifest':f.artifacts['continuation_manifest.json']['settings_change']=True
    elif mutation=='model':f.artifacts['model.json']={'config':{'changed':True}}
    elif mutation=='missing':del f.artifacts[response]
    elif mutation=='overlap':
        f.continuation['domains']['science']['pending'].append([0,'unpruned'])
        f.artifacts['continuation_manifest.json']=copy.deepcopy(f.continuation)
    with pytest.raises(ValueError):build(f)


def test_cpu_hold_never_refunded():
    from decimal import Decimal
    from scripts.launch_lfm_missing_grader import allowance
    ledger={'cpu_grading_ancillary_hold_usd':'15','total_reserved_usd':'117.013564','cap_usd':'120',
            'grading_attempts':{'failed':{'reserved_usd':'14.5','status':'failed'}}}
    allowance(ledger,Decimal('.5'))
    with pytest.raises(ValueError):allowance(ledger,Decimal('.500001'))
    ledger['total_reserved_usd']='120.01'
    with pytest.raises(ValueError):allowance(ledger,Decimal('.1'))
