import copy
from unittest.mock import patch
import pytest
from scripts.merge_lfm_missing_grades import bound_rows


def fixture():
    return ({'bundle_sha256':'bundle','cases':[{'response_sha256':'answer','example_sha256':'test'}]},
            {'bundle_sha256':'bundle','rows':[{'response_sha256':'answer','example_sha256':'test','strict':{'passed':False},'recovered':{'passed':True}}]})


def test_preserves_existing_grades():
    b,r=fixture()
    with patch('scripts.merge_lfm_missing_grades.validate'):
        assert bound_rows(b,r)['answer']['recovered']['passed'] is True


@pytest.mark.parametrize('mutation',['missing','duplicate','test','response','bundle','error'])
def test_bad_merge_refused(mutation):
    b,r=fixture()
    if mutation=='missing':r['rows']=[]
    elif mutation=='duplicate':r['rows']*=2
    elif mutation=='test':r['rows'][0]['example_sha256']='changed'
    elif mutation=='response':r['rows'][0]['response_sha256']='changed'
    elif mutation=='bundle':r['bundle_sha256']='changed'
    elif mutation=='error':r['rows'][0]['recovered']['passed']=None
    with patch('scripts.merge_lfm_missing_grades.validate'),pytest.raises(ValueError):bound_rows(b,r)
