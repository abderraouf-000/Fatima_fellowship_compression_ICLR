"""Read-only progress extraction from upstream logs; no monitoring automation."""
import re


def summarize(text, elapsed_seconds):
    batches=re.findall(r'Calibrating batch (\d+)/(\d+)',text)
    layers=re.findall(r'Computing expert contribution scores:.*?layer=(\d+)',text)
    # Upstream announces a batch before it finishes: do not count it completed.
    result={'stage':'loading','completed_batches':0,'total_batches':512,'eta_seconds':None}
    if batches:
        current,total=map(int,batches[-1]); completed=max(0,current-1)
        result.update(stage='calibration',completed_batches=completed,total_batches=total)
        if completed>=10 and elapsed_seconds>0:
            result['eta_seconds']=(total-completed)*elapsed_seconds/completed
            result['eta_scope']='calibration forward pass only; excludes scoring and saving'
    if layers:
        result.update(stage='scoring_and_saving',last_announced_layer=int(layers[-1]),eta_seconds=None)
    return result
