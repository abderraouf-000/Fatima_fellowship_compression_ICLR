import numpy as np
import random
import logging

import torch
from torch.types import Tensor

from src.eval import load_calibration_texts
from src.model_utils import dtype_p, calib_device
from src.adapters.model_adapter import ModelAdapter

logger = logging.getLogger("MoDeGPT")

np.random.seed(1234)
random.seed(1234)


def load_calibs(
    adapter: ModelAdapter,
    n_samples: int,
    batch_size: int,
    dataset: str = "wikitext",
    include_answers: bool = False,
    load_calibs_from="",
    calibs_save_path="",
    target_layers: list[int] = [],  # optional param for compressing target layers

):


    gate_logits, experts_activations, attention_activations  = __calibrate_model(
        adapter,
        n_samples=n_samples,
        batch_size=batch_size,
        dataset=dataset,
        include_answers=include_answers,
        target_layers=target_layers,
    );


    return gate_logits, experts_activations, attention_activations






@torch.no_grad()
def __calibrate_model(
    adapter: ModelAdapter,
    n_samples: int,
    batch_size: int,
    target_layers: list[int] = [],
    dataset="wikitext",
    include_answers: bool = False,
):

    model, tokenizer = adapter.model, adapter.tokenizer
    print(f'------------- Adapter : {adapter}')
    
    n_layers = adapter.n_layers
    n_experts = adapter.n_experts
    n_heads = adapter.n_heads

    print(f"Adapter architecture : {adapter.arch}")

    print(f"Adapter n_layers : {adapter.n_layers}")

    print(f"Adapter n_experts : {adapter.n_experts}")


    ################ Problematic code #######
    head_dim = adapter.head_dim

    ## Architecture printing information and properties for bug hunting

    try:
        print(f"Adapter head_dim : {adapter.head_dim}")
    except Exception as e:
        print(f"Error accessing head_dim: {e}")
        print("Adapter may not have head_dim attribute. Please check the adapter implementation.")

    ## What is the adapter
    print(f"Adapter : {adapter}")





    arch = adapter.arch;


    transformer_blocks = adapter.get_transformer_blocks();
    ## In expert models, we get layers, so it should be indexed.



    

    if not target_layers:
        target_layers = [i for i in range(n_layers)];

    

    calc_bi_scores = True

    model.config.output_hidden_states = calc_bi_scores



    if adapter.calibs is None:


        adapter.calibs = load_calibration_texts(
            calib_size=n_samples,
            model=adapter.model,
            tokenizer=adapter.tokenizer,
            batch_size=batch_size,
            dataset=dataset,
            include_answers = adapter.config.include_answers if hasattr(adapter.config, 'include_answers') else False
        )


    logger.info(f"Detected architecture: {arch}")

    logger.info(f"target_layers = {target_layers}")

    logger.info("Calibrating model")

    # bi_scores = [0.0 for _ in range(n_layers)]

    # cov_mlp_list = [None for i in range(n_layers)]
    
    # cov_k_list = [None for i in range(n_layers)]
    
    # cov_q_list = [None for i in range(n_layers)]

    # cov_x_list = [None for i in range(n_layers)]

    # mlp_activations = [[] for _ in range(n_layers)];

    gate_logits = [[] for _ in range(n_layers)]

    experts_activations = [[] for _ in range(n_layers)]

    attention_activations = [[] for _ in range(n_layers)]


    # for i in target_layers:
        
    #     # mlp_activations[i] = torch.zeros(
    #     #     2048*batch_size, adapter.get_n_inner(), dtype=dtype_p, device=calib_device
    #     # );
    #     # gate_logits[i] = torch.zeros(batch_size*2048, n_experts, dtype=dtype_p, device=calib_device);
    #     # experts_activations[i] = torch.zeros(batch_size*2048, adapter.get_n_inner(), dtype=dtype_p, device=calib_device);

 

    handles = []


    for layer_idx in target_layers:

        adapter.register_hooks(
            layer_idx,
            transformer_blocks[layer_idx],
            gate_logits=gate_logits,
            experts_activations=experts_activations,
            attention_activations = attention_activations,
            handles=handles,
            logger=logger,
        );


    model.eval();

    n_texts = 0
    
    for count, batch in enumerate(adapter.calibs):

        n_texts += len(batch)

        print(f"Calibrating batch {count + 1}/{len(adapter.calibs)} with {len(batch)} samples.")

        print(f"batch.shape: {batch.shape}")

        print(f"Total texts processed: {n_texts}")

        outputs = model(batch)

        # hidden_states = outputs.hidden_states;

        # for layer_idx in range(n_layers):

        #     x_in: Tensor = hidden_states[layer_idx].to(dtype_p)  # [B, T, D]

        #     x_out = hidden_states[layer_idx + 1].to(dtype_p)  # [B, T, D]

        #     del x_in, x_out

        del outputs


    for h in handles:
        h.remove()

    total_tokens = n_texts * 2048;

    for layer_idx in target_layers:
        print(f"Layer {layer_idx}: gate_logits shape: {len(gate_logits[layer_idx])}, experts_activations shape: {len(experts_activations[layer_idx])}, attention_activations length : {len(attention_activations[layer_idx])}");
        print(f"Layer {layer_idx}: gate_logits[0] shape: {gate_logits[layer_idx][0].shape}, experts_activations[0] shape: {experts_activations[layer_idx][0].shape}, attention_activations[0] shape: {attention_activations[layer_idx][0].shape}");
        # cov_mlp_list[layer_idx] /= total_tokens
        # cov_x_list[layer_idx] /= total_tokens
        # cov_k_list[layer_idx] /= total_tokens
        # cov_q_list[layer_idx] /= total_tokens
        # if isinstance(mlp_activations[layer_idx], list):
        #     if len(mlp_activations[layer_idx]) > 0:
        #         mlp_activations[layer_idx] = torch.cat(mlp_activations[layer_idx], dim=0)
        #     else:
        #         mlp_activations[layer_idx] = torch.zeros(0, adapter.get_n_inner())

    if logger:
        logger.info("Finished calibration.")

    return gate_logits, experts_activations, attention_activations

