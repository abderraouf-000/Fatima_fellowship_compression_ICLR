"""Bound new calibration tensor storage without touching any old study volume."""
from pathlib import Path

class StorageBudget:
    def __init__(self, root, limit_bytes):
        self.root=Path(root).resolve();self.limit_bytes=limit_bytes
    def used(self):
        return sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file()) if self.root.exists() else 0
    def check(self,path,estimated_bytes):
        path=Path(path).resolve()
        if not path.is_relative_to(self.root):raise ValueError('Output outside this calibration group')
        previous=path.stat().st_size if path.exists() else 0
        if self.used()-previous+estimated_bytes>self.limit_bytes:
            raise RuntimeError('Study storage allowance reached; stop and preserve partials')


def tensor_upper_bound(value):
    import torch
    if isinstance(value,torch.Tensor):return value.numel()*value.element_size()+4096
    if isinstance(value,dict):return 4096+sum(tensor_upper_bound(v) for v in value.values())
    if isinstance(value,(tuple,list)):return 4096+sum(tensor_upper_bound(v) for v in value)
    return 4096


def install(root,limit_bytes):
    import torch
    budget=StorageBudget(root,limit_bytes);original=torch.save
    def save(value,path,*args,**kwargs):
        if isinstance(path,(str,Path)) and Path(path).resolve().is_relative_to(budget.root):
            budget.check(path,tensor_upper_bound(value))
        return original(value,path,*args,**kwargs)
    torch.save=save
    return budget
