import copy
from unittest.mock import patch
import pytest
from scripts.merge_lfm_missing_grades import bound_rows
from scripts.merge_lfm_missing_grades import apply_choice_review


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


def test_choice_review_keeps_strict_and_original():
    b={'bundle_sha256':'bundle','cases':[{'response_sha256':'h','example_sha256':'e',
       'response':{'question_index':1,'condition':'reap','stop_reason':'eos'},'example':{'answer':'B'}}]}
    rows={'h':{'strict':{'passed':False},'recovered':{'passed':False}}}
    review={'bundle_sha256':'bundle','rows':[{'response_sha256':'h','example_sha256':'e',
       'question_index':1,'condition':'reap','choice':'B','basis':'Explicit B'}]}
    result=apply_choice_review(b,rows,review)
    assert result['h']['recovered']['passed'] is True
    assert result['h']['strict']['passed'] is False
    assert rows['h']['recovered']['passed'] is False
    b['cases'][0]['response']['stop_reason']='length'
    with pytest.raises(ValueError):apply_choice_review(b,rows,review)
