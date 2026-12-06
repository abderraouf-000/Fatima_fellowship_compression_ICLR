"""Read-only progress extraction from upstream logs; no monitoring automation."""
import re
import json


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
    evaluation=re.findall(r'Running (generate_until|loglikelihood) requests:[^\r\n]*?\|\s*(\d+)/(\d+)\s*\[([^\]]*)\]',text)
    if evaluation:
        kind,completed,total,timing=evaluation[-1]
        eta=None
        match=re.search(r'<([0-9:]+)',timing)
        if match:
            eta=0
            for part in match.group(1).split(':'):eta=eta*60+int(part)
        result={'stage':'evaluation','request_type':kind,'completed_requests':int(completed),'total_requests':int(total),'eta_seconds':eta,'eta_scope':'current benchmark generation/scoring only; excludes remaining benchmarks and isolated coding grading'}
    checkpoints=re.findall(r'QWEN_BATCH_CHECKPOINT=(\{[^\r\n]+\})',text)
    if checkpoints:
        checkpoint=json.loads(checkpoints[-1])
        result['durable_answers']=checkpoint['durable_rows_this_process']
        result['saved_batches']=checkpoint['saved_batches']
        result['replayed_batches']=checkpoint['replayed_batches']
    return result
