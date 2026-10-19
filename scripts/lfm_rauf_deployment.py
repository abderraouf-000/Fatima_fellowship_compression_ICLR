"""Approval-gated Function option. Importing this module cannot launch anything.

The SDK decorator can be constructed only after exact-plan approval and a
permanent reservation. No image building, model downloading, retries or children.
"""
import math
from src.mixed_domain_pruning.calibration import canonical_hash

def function_spec(execution_seconds=3600, startup_seconds=600):
    if type(execution_seconds) is not int or not 1<=execution_seconds<=86400:
        raise ValueError('Bound execution duration')
    if type(startup_seconds) is not int or not 1<=startup_seconds<=600:
        raise ValueError('Bound startup duration')
    return dict(gpu='A100-80GB',cpu=(4,4),memory=(65536,65536),
        timeout=execution_seconds,startup_timeout=startup_seconds,
        retries=0,min_containers=0,max_containers=1,buffer_containers=0,
        scaledown_window=2,single_use_containers=True,max_inputs=1,
        restrict_modal_access=True,block_network=True,include_source=False,
        enable_memory_snapshot=False)

def validate_approval(plan, approval, spec, rate, ancillary_cap):
    """This is not a reservation writer and never spends against old ledgers."""
    if approval.get('approved') is not True or approval.get('plan_sha256')!=canonical_hash(plan):
        raise PermissionError('Explicit approval for this plan required')
    if not approval.get('reservation_id') or approval.get('reservation_recorded') is not True:
        raise PermissionError('Permanent whole-attempt reservation required')
    for flag in ('tested_pushed_source','image_preexisting_verified','provider_limits_verified','live_state_checked'):
        if approval.get(flag) is not True:raise PermissionError('Unverified '+flag)
    if canonical_hash(spec)!=canonical_hash(function_spec(spec['timeout'],spec['startup_timeout'])):raise ValueError('Changed worker bounds')
    if approval.get('spec_sha256')!=canonical_hash(spec):raise PermissionError('Approval does not bind worker limits')
    if not math.isfinite(rate) or rate<=0 or ancillary_cap<0:raise ValueError('Invalid costs')
    maximum=(spec['timeout']+spec['startup_timeout']+spec['scaledown_window'])*rate/3600+ancillary_cap
    if approval.get('reserved_usd',0)<maximum:raise PermissionError('Insufficient whole-attempt reservation')
    if approval.get('approved_max_usd',0)<maximum:raise PermissionError('Exceeds approved cap')
    return maximum

def register_approved_function(app, worker, *, image, volumes, plan, approval, spec, rate, ancillary_cap):
    """Registration only, never app.run/.remote/.spawn; caller owns dispatch.

    Each approved worker receives one immutable shard list and single-use lease.
    Provider infrastructure restart behavior must be verified before approval.
    """
    validate_approval(plan,approval,spec,rate,ancillary_cap)
    options=dict(spec,cpu=tuple(spec['cpu']),memory=tuple(spec['memory']))
    return app.function(image=image,volumes=volumes,secrets=[],**options)(worker)
