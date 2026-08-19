# Copyright (c) 2026. Samsung Electronics Co., Ltd.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""

Evaluation on 8 MC tasks:

    python eval_mc.py --model allenai/OLMoE-1B-7B-0924-Instruct

"""

import os
import time
import numpy as np
import torch
import lm_eval
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from src.config import init_config




logging.getLogger('lm_eval').setLevel(logging.ERROR)




def evaluate_model(args, model=None, tokenizer=None):

    if model is None:
        
        assert args.model is not None, (
            "Either provide a model or specify args.model."
        )

        tokenizer = AutoTokenizer.from_pretrained(args.model)

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype="auto",
            device_map="auto",
            low_cpu_mem_usage=True,
        ).eval()

    if tokenizer.pad_token_id is None:
        print("Setting pad_token_id to eos_token_id", flush=True)
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        trust_remote_code=True,
    )

    scores = []

    for task in args.tasks:

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        start = time.time()

        print(f"Evaluating {task}...", flush=True)

        results = evaluator.simple_evaluate(
            model=lm,
            tasks=task,
            num_fewshot=None,
            batch_size=args.batch_size,
            random_seed=0,
            numpy_random_seed=1234,
            torch_random_seed=1234,
            limit=args.limit if args.limit is not None else None,
            confirm_run_unsafe_code=True,

        )

        print(make_table(results))

        if "groups" in results:
            print(make_table(results, "groups"))

        acc = results["results"][task]["acc,none"]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        else:
            peak_mem = -1

        elapsed = time.time() - start

        print(
            f"Task={task}, acc={acc:.4f}, "
            f"time: {elapsed:.2f} seconds, "
            f"Peak GPU memory: {peak_mem:.2f} GB",
            flush=True,
        )

        scores.append(acc)

    print("\nResults:")
    for task, score in zip(args.tasks, scores):
        print(f"{task}: {score:.4f}")

    print(
        f"\nAvg +- std score over {len(args.tasks)} tasks: "
        f"{np.mean(scores):.4f} +- {np.std(scores):.4f}",
        flush=True,
    )

    return scores