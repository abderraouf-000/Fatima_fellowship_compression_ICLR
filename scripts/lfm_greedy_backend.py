"""Bounded greedy batching for already-loaded models. No provider/model downloads.

Every row records its first terminal event. Pad tokens after that event are not
counted as generated tokens. Task stop text is trimmed, never answer-repaired.
"""
import time
import torch
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
from src.mixed_domain_pruning.efficient_eval import require_time
from scripts.efficient_harness_backend import context_limit


class GreedyBatchBackend:
    greedy_batch_safe = True

    def __init__(self, model, tokenizer, settings, lease, *, clock=time.time, on_result=None, allow_budget_tail=False):
        if settings.get('do_sample') is not False:
            raise ValueError('Matched batching requires explicit greedy decoding')
        if type(settings.get('max_new_tokens')) is not int or settings['max_new_tokens'] <= 0:
            raise ValueError('Explicit output limit required')
        if not isinstance(settings.get('until'), list) or any(not isinstance(s,str) or not s for s in settings['until']):
            raise ValueError('Explicit nonempty stop strings required (list may be empty)')
        if not 0 < settings.get('per_answer_seconds', 900) <= 900:
            raise ValueError('Bound response time')
        self.model, self.tokenizer, self.settings, self.lease, self.clock = model, tokenizer, settings, lease, clock
        self.on_result=on_result
        self.allow_budget_tail=allow_budget_tail

    def __call__(self, requests):
        if not requests or len(requests) > 8: raise ValueError('Batch must contain 1..8 rows')
        if self.model.training: raise ValueError('Model must be in eval mode')
        bound = self.settings.get('per_answer_seconds',900)
        if self.allow_budget_tail:require_time(self.lease,0,now=self.clock())
        else:require_time(self.lease,bound)
        ids = [r['input_ids'] for r in requests]
        if any(not x or any(type(t) is not int or t < 0 for t in x) for x in ids):
            raise ValueError('Invalid frozen prompt tokens')
        if any(self.tokenizer.decode(x,skip_special_tokens=False) != r['decoded_input'] for x,r in zip(ids,requests)):
            raise ValueError('Frozen prompt mismatch')
        width = max(map(len,ids)); maximum = self.settings['max_new_tokens']
        if width + maximum > context_limit(self.model.config): raise ValueError('No silent prompt truncation')
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos,list) else [eos]) - {None}
        if not eos_ids: raise ValueError('Explicit native EOS required')
        pad = self.tokenizer.pad_token_id
        if pad is None: pad = min(eos_ids)
        device = next(self.model.parameters()).device
        tokens = torch.tensor([[pad]*(width-len(x))+x for x in ids],device=device)
        attention = torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in ids],device=device)
        endings = [None]*len(ids)
        start = self.clock()
        tokenizer, stops, clock = self.tokenizer, self.settings['until'], self.clock

        def record(i,generated,reason,elapsed):
            raw=tokenizer.decode(generated,skip_special_tokens=False)
            text=tokenizer.decode(generated,skip_special_tokens=True)
            positions=[text.index(s) for s in stops if s in text]
            if positions:text=text[:min(positions)]
            return dict(raw_output_ids=generated,raw_output_text=raw,final_text=text,
                generated_tokens=len(generated),stop_reason=reason,elapsed_seconds=elapsed,
                batch_size=len(ids),prompt_tokens=len(ids[i]),do_sample=False)
        callback=self.on_result
        budget_deadline=self.lease['provider_hard_deadline_epoch']-60 if self.allow_budget_tail else None

        class Terminal(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                now=clock();elapsed = now-start
                for i in range(len(ids)):
                    if endings[i] is not None: continue
                    generated = input_ids[i,width:].tolist()
                    reason = None
                    if budget_deadline is not None and now>=budget_deadline: reason = 'budget_deadline'
                    elif elapsed >= bound: reason = 'time'
                    elif generated and generated[-1] in eos_ids: reason = 'eos'
                    elif any(s in tokenizer.decode(generated,skip_special_tokens=False) for s in stops): reason = 'stop_sequence'
                    elif len(generated)>=maximum:reason='length'
                    if reason:
                        endings[i] = (len(generated),reason,elapsed)
                        if callback:callback(requests[i],record(i,generated,reason,elapsed))
                return torch.tensor([e is not None for e in endings],dtype=torch.bool,device=input_ids.device)

        # A fresh configuration prevents inherited sampling, penalties or beams.
        config = GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=maximum,
            eos_token_id=eos,pad_token_id=pad,use_cache=True,repetition_penalty=1.0)
        with torch.inference_mode():
            output = self.model.generate(input_ids=tokens,attention_mask=attention,
                generation_config=config,stopping_criteria=StoppingCriteriaList([Terminal()]))
        results=[]
        for i in range(len(ids)):
            generated=output[i,width:].tolist()
            count,reason,elapsed=endings[i] or (len(generated),'length',clock()-start)
            generated=generated[:count]
            result=record(i,generated,reason,elapsed)
            if callback:callback(requests[i],result)
            results.append(result)
        return results
