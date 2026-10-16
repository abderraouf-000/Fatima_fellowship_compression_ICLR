"""No cloud calls: admission, resource bounds, and source contract checks."""
import ast
from decimal import Decimal
from pathlib import Path
import pytest
from scripts import launch_lfm_full_code_grader as launch


def test_no_duplicate_or_unreconciled_launch():
    launch.admission({'reservations':{}})
    for record in [dict(status='active',resources_terminated=False,config={}),
                   dict(status='complete',resources_terminated=True,config={'stage':launch.STAGE})]:
        with pytest.raises(ValueError): launch.admission({'reservations':{'x':record}})


def test_cost_and_limits():
    q=launch.quote(launch.old.VERIFIED_RATES)
    assert q.max_runtime_seconds==4000 and q.gpu_count==0
    assert q.cpu_cores==1 and q.memory_gib==1 and q.max_attempts==1
    assert q.worst_case_usd()<Decimal('8.731744')


def test_provider_sandbox_constraints_in_source():
    tree=ast.parse(Path(launch.__file__).read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
           and n.func.attr=='create']
    assert len(calls)==1
    kw={k.arg:k.value for k in calls[0].keywords}
    for key,value in [('cpu',(1,1)),('memory',(1024,1024)),('gpu',None),
                      ('block_network',True),('include_oidc_identity_token',False),
                      ('secrets',[]),('volumes',{}),('network_file_systems',{})]:
        assert ast.literal_eval(kw[key])==value
    assert ast.unparse(kw['timeout'])=='grader.MAX_LIFETIME_SECONDS'
