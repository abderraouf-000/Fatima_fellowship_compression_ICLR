"""Optional memory-bounded capture: upstream data and expert scoring stay unchanged.

Collect the exact FP32 router logits required by frequency/masks. Full attention
and MLP activation traces are unused by the non-iterative score/eval path and are
not retained. This option requires equivalence validation before deployment.
"""

def load_calibs(adapter,n_samples,batch_size,dataset='wikitext',include_answers=False,
                load_calibs_from='',calibs_save_path='',target_layers=None,seed=1234):
    import torch
    from src.eval import load_calibration_texts
    layers=list(range(adapter.n_layers)) if not target_layers else target_layers
    if adapter.calibs is None:
        adapter.calibs=load_calibration_texts(calib_size=n_samples,model=adapter.model,
            tokenizer=adapter.tokenizer,batch_size=batch_size,dataset=dataset,
            include_answers=adapter.config.include_answers,seed=seed)
    gates=[[] for _ in range(adapter.n_layers)]
    activations=[[] for _ in range(adapter.n_layers)]
    attention=[[] for _ in range(adapter.n_layers)]
    handles=[]
    blocks=adapter.get_transformer_blocks()
    for i in layers:
        def hook(module,inp,out,index=i):
            # Same out[0] selection and FP32 storage as upstream gate hook.
            gates[index].append(out[0].detach().float().cpu())
        handles.append(blocks[i].mlp.gate.register_forward_hook(hook))
        activations[i].append(torch.empty((0,adapter.model.config.hidden_size),dtype=torch.float32))
    previous=adapter.model.config.output_hidden_states
    adapter.model.config.output_hidden_states=False
    try:
        adapter.model.eval()
        with torch.no_grad():
            for count,batch in enumerate(adapter.calibs):
                print(f'Calibrating batch {count+1}/{len(adapter.calibs)} with {len(batch)} samples.',flush=True)
                outputs=adapter.model(batch)
                del outputs
                # These histories are never read by upstream score accumulation or
                # get_reap_statistics; retain all actual score/norm/cosine arrays.
                for layer in layers:
                    experts=blocks[layer].mlp.experts
                    for name in ('mlp_input_history','top_k_index_history','routing_weights_history'):
                        getattr(experts,name).clear()
    finally:
        for handle in handles:handle.remove()
        adapter.model.config.output_hidden_states=previous
    return gates,activations,attention
