import logging
import math


import numpy as np
import torch
from datasets import load_dataset, concatenate_datasets



import random
from collections.abc import Sequence

logger = logging.getLogger("UnluckyExpert")


def parse_calibration_mixture(spec: str) -> list[tuple[str, float]]:
    """Parse ``dataset:percentage`` entries used for mixed calibration."""
    entries = [entry.strip() for entry in spec.split(",") if entry.strip()]
    if len(entries) < 2:
        raise ValueError(
            "A calibration mixture must contain at least two entries, "
            "for example 'alpaca:20,gsm8k:30'."
        )

    mixture: list[tuple[str, float]] = []
    for entry in entries:
        try:
            dataset, ratio_text = entry.rsplit(":", 1)
            ratio = float(ratio_text.rstrip("%"))
        except ValueError as error:
            raise ValueError(
                f"Invalid calibration mixture entry {entry!r}; "
                "expected dataset:percentage."
            ) from error
        dataset = dataset.strip()
        if not dataset or ratio <= 0:
            raise ValueError(
                f"Calibration mixture entries must have a non-empty dataset "
                f"and a positive percentage: {entry!r}"
            )
        mixture.append((dataset, ratio))

    total = sum(ratio for _, ratio in mixture)
    if not math.isclose(total, 100.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"Calibration mixture percentages must sum to 100, got {total:g}."
        )
    return mixture


def calibration_mixture_name(spec: str) -> str:
    """Return a filesystem-safe, deterministic name for a calibration mixture."""
    mixture = parse_calibration_mixture(spec)
    return "__".join(
        f"{dataset}_{ratio:g}".replace("%", "pct") for dataset, ratio in mixture
    )


def _mixture_sample_counts(
    calib_size: int, mixture: Sequence[tuple[str, float]]
) -> list[int]:
    if calib_size <= 0:
        raise ValueError(f"calib_size must be positive, got {calib_size}")
    exact_counts = [calib_size * ratio / 100.0 for _, ratio in mixture]
    counts = [math.floor(count) for count in exact_counts]
    for index in sorted(
        range(len(counts)),
        key=lambda i: exact_counts[i] - counts[i],
        reverse=True,
    )[: calib_size - sum(counts)]:
        counts[index] += 1
    return counts


def load_c4(tokenizer, texts, n_samples):
    random.seed(1234)
    seqlen = 1028
    calib_samples = []
    while len(calib_samples) < n_samples:
        while True:
            i = random.randint(0, len(texts) - 1)
            tok = tokenizer(texts[i], return_tensors="pt")
            if tok.input_ids.shape[1] > seqlen:
                break
        start = random.randint(0, tok.input_ids.shape[1] - seqlen - 1)
        calib_samples.append(tok.input_ids[:, start : start + seqlen].to(device="cuda"))

    return calib_samples


def load_calibration_texts(
    calib_size,
    model,
    tokenizer,
    batch_size: int,
    dataset="wikitext",
    include_answers=False,
    include_question=True,
    seed=1234,
):
    if "," in dataset:
        mixture = parse_calibration_mixture(dataset)
        sample_counts = _mixture_sample_counts(calib_size, mixture)
        mixed_batches = []
        for (mixture_dataset, _), sample_count in zip(mixture, sample_counts):
            if sample_count == 0:
                continue
            mixed_batches.extend(
                load_calibration_texts(
                    calib_size=sample_count,
                    model=model,
                    tokenizer=tokenizer,
                    batch_size=batch_size,
                    dataset=mixture_dataset,
                    include_answers=include_answers,
                    include_question=include_question,
                    seed=seed,
                )
            )
        if not mixed_batches:
            raise ValueError("Calibration mixture produced no samples.")
        return mixed_batches

    ## MATHEMATICAL REASONING

    if dataset == "GSM8K":
        return load_GMS8K_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            include_answers=include_answers,
            seed=seed,
        )

    elif dataset == "alpaca":
        return load_alpaca_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            include_answers=include_answers,
            seed=seed,
        )

    elif dataset == "CodeAlpaca":
        return load_alpaca_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            include_answers=include_answers,
            dataset_type="codealpaca",
            seed=seed,
        )

    elif dataset == "codealpaca_prose":
        return load_alpaca_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            include_answers=include_answers,
            dataset_type="codealpaca_prose",
            seed=seed,
        )

    elif dataset.startswith("alpaca_reformulated"):
        reformulation_rate = float(dataset.split("_")[-1]) / 100.0
        return load_alpaca_reformulated_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            reformulation_rate=reformulation_rate,
            seed=seed,
        )

    elif dataset == "gsm8k_prose":
        return load_prose_gsm8k_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            include_answers=include_answers,
            include_question=include_question,
            seed=seed,
        )

    elif dataset == "allenai/tulu-3-sft-personas-math":
        return load_tulu_3_sft_personas_math_texts(
            calib_size=calib_size,
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            include_answers=include_answers,
            include_question=include_question,
            seed=seed,
        )

    elif dataset == "wikitext":
        dataset_obj = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        joined_texts = "\n\n".join(dataset_obj["text"])

    elif dataset == "c4":
        dataset_obj = load_dataset(
            "json",
            data_files={
                "train": "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz"
            },
        )
        texts = [t for t in dataset_obj["train"]["text"] if len(t.strip()) > 0]
        joined_texts = "\n\n".join(texts[:10000])  # Limit to avoid memory issues
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Must be 'wikitext' or 'c4'")

    chunked = chunk_text(
        model=model, tokenizer=tokenizer, long_texts=joined_texts, min_threshold=512
    )

    np.random.seed(seed)
    num_chunks = chunked.shape[0]
    indices = np.random.choice(
        num_chunks, size=min(int(calib_size), num_chunks), replace=False
    )

    batches = []
    for i in range(0, len(indices), batch_size):
        batch_ind = indices[i : i + batch_size]
        batch_tensor = chunked[batch_ind]
        batches.append(batch_tensor.to("cuda"))

    return batches


def load_GMS8K_prose_reformulated_texts(
    calib_size, model, tokenizer, batch_size: int, seed=1234
):
    def format_sample(sample):
        if tokenizer.chat_template is not None:
            messages = [{"role": "user", "content": sample["question"]}]
            text = (
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                + tokenizer.eos_token
            )
            return text
        else:
            ## Check if tokenizer has a chat template, if so, use it to format the sample
            return (
                f"Below is an instruction that describes a task, paired with an input that provides further context. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{sample['question']}\n\n"
                f"### Response:\n"
            ) + tokenizer.eos_token

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    max_length = min(1028, model.config.max_position_embeddings)
    dataset = dataset.shuffle(seed=seed)

    n_tokens = max_length * calib_size
    tokens = []

    for sample in dataset:
        text = format_sample(sample)
        # ids of shape [num_tokens of text]
        ids = tokenizer(text, return_tensors=None, add_special_tokens=False)[
            "input_ids"
        ]
        tokens.extend(ids)
        if len(tokens) >= n_tokens:
            print(f"Reached n_tokens: {n_tokens}, breaking loop.")
            break

    tokens = tokens[:n_tokens]

    tokens = torch.tensor(tokens, dtype=torch.long)
    tokens = tokens.view(calib_size, max_length)

    batches = []
    for i in range(0, calib_size, batch_size):
        batch_tensor = tokens[i : i + batch_size]
        batches.append(batch_tensor.to(device="cuda"))

    # batched_tokens = tokens.view(-1, batch_size, max_length).to(device="cuda")

    return batches


def load_prose_gsm8k_texts(
    calib_size,
    model,
    tokenizer,
    batch_size: int,
    seed=1234,
    include_answers=False,
    answer_field="prose_answer",
    include_question=True,
):


    def format_sample(sample, answer_field="prose_answer"):
        if tokenizer.chat_template is not None:
            messages = [
                {"role": "user", "content": sample["question"]},
                {
                    "role": "assistant",
                    "content": sample[answer_field] if include_answers else "",
                },
            ]

            if not include_question:
                messages = [
                    {
                        "role": "assistant",
                        "content": sample[answer_field] if include_answers else "",
                    }
                ]

            elif not include_answers:
                print("Answers are not included in the calibration texts")
                messages = [{"role": "user", "content": sample["question"]}]

            text = (
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                + tokenizer.eos_token
            )

            return text

        else:
            ## Check if tokenizer has a chat template, if so, use it to format the sample
            return (
                f"Below is an instruction that describes a task, paired with an input that provides further context. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{sample['question']}\n\n"
                f"### Response:\n"
            ) + tokenizer.eos_token


    
    dataset = load_dataset(
        "json",
        data_files={
            "train": "src/calibration_datasets/custom_calibrations/gsm8k_prose_answers.json"
        },
        split="train",
    )

    max_length = min(1028, model.config.max_position_embeddings);

    dataset = dataset.shuffle(seed=seed)

    n_tokens = max_length * calib_size

    tokens = []

    for sample in dataset:
        text = format_sample(sample, answer_field=answer_field)
        # ids of shape [num_tokens of text]
        ids = tokenizer(text, return_tensors=None, add_special_tokens=False)[
            "input_ids"
        ]

        tokens.extend(ids)

        if len(tokens) >= n_tokens:
            print(f"Reached n_tokens: {n_tokens}, breaking loop.")
            break

    tokens = tokens[:n_tokens]

    tokens = torch.tensor(tokens, dtype=torch.long)

    required_tokens = calib_size * max_length

    if tokens.numel() < required_tokens:
        raise ValueError(
            f"Not enough calibration tokens!\n"
            f"Requested: {required_tokens:,} "
            f"({calib_size} × {max_length})\n"
            f"Available: {tokens.numel():,}\n"
            f"Complete samples available: {tokens.numel() // max_length}"
        )


    tokens = tokens.view(calib_size, max_length)

    batches = []
    for i in range(0, calib_size, batch_size):
        batch_tensor = tokens[i : i + batch_size]
        batches.append(batch_tensor.to(device="cuda"))

    # batched_tokens = tokens.view(-1, batch_size, max_length).to(device="cuda")

    return batches





def load_GMS8K_texts(
    calib_size, model, tokenizer, batch_size: int, seed=1234, include_answers=False
):
    def format_sample(sample):
        if tokenizer.chat_template is not None:
            messages = [
                {"role": "user", "content": sample["question"]},
                {
                    "role": "assistant",
                    "content": sample["answer"] if include_answers else "",
                },
            ]
            if not include_answers:
                print("Answers are not included in the calibration texts")
                messages = [{"role": "user", "content": sample["question"]}]

            text = (
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                + tokenizer.eos_token
            )
            return text
        else:
            ## Check if tokenizer has a chat template, if so, use it to format the sample
            return (
                f"Below is an instruction that describes a task, paired with an input that provides further context. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{sample['question']}\n\n"
                f"### Response:\n"
            ) + tokenizer.eos_token

    dataset = load_dataset("openai/gsm8k", "main", split="train")
    max_length = min(1028, model.config.max_position_embeddings)
    dataset = dataset.shuffle(seed=seed)

    n_tokens = max_length * calib_size
    tokens = []

    for sample in dataset:
        text = format_sample(sample)
        # ids of shape [num_tokens of text]
        ids = tokenizer(text, return_tensors=None, add_special_tokens=False)[
            "input_ids"
        ]
        tokens.extend(ids)
        if len(tokens) >= n_tokens:
            print(f"Reached n_tokens: {n_tokens}, breaking loop.")
            break

    tokens = tokens[:n_tokens]

    tokens = torch.tensor(tokens, dtype=torch.long)
    tokens = tokens.view(calib_size, max_length)

    batches = []
    for i in range(0, calib_size, batch_size):
        batch_tensor = tokens[i : i + batch_size]
        batches.append(batch_tensor.to(device="cuda"))

    # batched_tokens = tokens.view(-1, batch_size, max_length).to(device="cuda")

    return batches


## TODO
def load_GSM8K_eval_texts(n_samples, tokenizer, seed=1234):
    pass


def load_alpaca_reformulated_texts(
    calib_size, model, tokenizer, batch_size, reformulation_rate=0.2, seed=1234
):
    def format_sample(sample):
        if sample.get("input"):
            return (
                f"Below is an instruction that describes a task, paired with an input that provides further context. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{sample['instruction']}\n\n"
                f"### Input:\n{sample['input'] if 'input' in sample else ''}\n\n"
                f"### Response:\n"
            ) + tokenizer.eos_token

        else:
            return (
                f"Below is an instruction that describes a task. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{sample['instruction']}\n\n"
                f"### Response:\n"
            ) + tokenizer.eos_token

    ## load from json file: src\calibration_datasets\perturbated_calibrations\alpaca_perturbed.jsonl

    dataset = load_dataset(
        "json",
        data_files={
            "train": f"src/calibration_datasets/perturbated_calibrations/alpaca_reformulated/reformulation_{reformulation_rate * 100:.0f}.jsonl"
        },
        split="train",
    )

    ## Let's upsample to 1000 samples if the dataset is smaller than that
    if len(dataset) < 1000:
        repeats = math.ceil(1000 / len(dataset))
        dataset = concatenate_datasets([dataset] * repeats)
        dataset = dataset.select(range(1000))
    max_length = min(1028, model.config.max_position_embeddings)
    print(f"max_length: {max_length}")
    n_tokens = max_length * calib_size
    print(f"n_tokens: {n_tokens}")
    tokens = []
    for sample in dataset:
        text = format_sample(sample)
        # ids of shape [num_tokens of text]
        ids = tokenizer(text, return_tensors=None, add_special_tokens=False)[
            "input_ids"
        ]
        tokens.extend(ids)

        if len(tokens) >= n_tokens:
            print(f"Reached n_tokens: {n_tokens}, breaking loop.")
            break
    tokens = tokens[:n_tokens]
    tokens = torch.tensor(tokens, dtype=torch.long)
    ## here tokens should have a correct shape that can be reshaped to (calib_size, max_length)
    tokens = tokens.view(calib_size, max_length)
    batches = []
    for i in range(0, calib_size, batch_size):
        batch_tensor = tokens[i : i + batch_size]
        batches.append(batch_tensor.to(device="cuda"))
    # batched_tokens = tokens.view(-1, batch_size, max_length).to(device="cuda")
    return batches


def load_tulu_3_sft_personas_math_texts(
    calib_size,
    model,
    tokenizer,
    batch_size,
    seed=1234,
    include_answers=False,
    include_question=True,
):
    dataset = load_dataset("allenai/tulu-3-sft-personas-math", split="train")
    dataset = dataset.shuffle(seed=seed)

    def format_sample(sample):
        messages = sample["messages"]
        if not include_question:
            messages = [message for message in messages if message["role"] != "user"]
        if not include_answers:
            messages = [
                message for message in messages if message["role"] != "assistant"
            ]



        if tokenizer.chat_template is not None:
            return (
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                + tokenizer.eos_token
            )

        

        prompt = sample["prompt"] if include_question else ""
        answer = next(
            (
                message["content"]
                for message in sample["messages"]
                if message["role"] == "assistant"
            ),
            "",
        )
        response = answer if include_answers else ""
        return (
            "Below is a mathematical reasoning problem. "
            "Provide a detailed solution.\n\n"
            f"### Problem:\n{prompt}\n\n"
            f"### Response:\n{response}\n"
        ) + tokenizer.eos_token

    max_length = min(1028, model.config.max_position_embeddings)
    n_tokens = max_length * calib_size
    tokens = []

    for sample in dataset:
        text = format_sample(sample)
        tokens.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        if len(tokens) >= n_tokens:
            break

    tokens = torch.tensor(tokens[:n_tokens], dtype=torch.long)
    required_tokens = calib_size * max_length
    if tokens.numel() < required_tokens:
        raise ValueError(
            f"Not enough calibration tokens for allenai/tulu-3-sft-personas-math: "
            f"requested {required_tokens:,}, available {tokens.numel():,}"
        )

    tokens = tokens.view(calib_size, max_length)
    batches = []
    for i in range(0, calib_size, batch_size):
        batches.append(tokens[i : i + batch_size].to(device="cuda"))
    return batches


def load_alpaca_texts(
    calib_size,
    model,
    tokenizer,
    batch_size,
    seed=1234,
    include_answers=False,
    dataset_type="alpaca",
):
    def format_sample(sample, output_field="output"):
        if tokenizer.chat_template is not None:
            messages = [
                {
                    "role": "user",
                    "content": sample["instruction"]
                    + (f"\n\n{sample['input']}" if sample.get("input") else ""),
                }
            ]
            if include_answers:
                messages.append({"role": "assistant", "content": sample[output_field]})
            text = (
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                + tokenizer.eos_token
            )
            return text

        else:
            ## Check if tokenizer has a chat template, if so, use it to format the sample
            return (
                f"Below is an instruction that describes a task, paired with an input that provides further context. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{sample['instruction']}\n\n"
                f"### Input:\n{sample.get('input', '')}\n\n"
                f"### Response:\n"
            ) + tokenizer.eos_token

    output_field = "output"

    if dataset_type == "alpaca":
        dataset = load_dataset("tatsu-lab/alpaca", split="train")



    elif dataset_type == "codealpaca":
        dataset = load_dataset(
"sahil2801/CodeAlpaca-20k", split="train"
        )
        # dataset = load_dataset(
        #     "json",
        #     data_files={
        #         "train": "src/calibration_datasets/custom_calibrations/alpacaCoding_prose_answers.json"
        #     },
        #     split="train",
        # )

    elif dataset_type == "codealpaca_prose":
        dataset = load_dataset(
            "json",
            data_files={
                "train": "src/calibration_datasets/custom_calibrations/alpacaCoding_prose_answers.json"
            },
            split="train",
        )
        output_field = "prose_output"

    max_length = min(1028, model.config.max_position_embeddings)

    dataset = dataset.shuffle(seed=seed)

    n_tokens = max_length * calib_size

    tokens = []

    # skip_words = ["what", "please", "provide"]

    for sample in dataset:
        # output = sample['prose_output'].lower()

        # if any(word in output for word in skip_words):
        #     continue

        text = format_sample(sample, output_field=output_field)

        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        tokens.extend(ids)

        if len(tokens) >= n_tokens:
            break
    tokens = tokens[:n_tokens]
    tokens = torch.tensor(tokens, dtype=torch.long)
    tokens = tokens.view(calib_size, max_length)
    batches = []
    for i in range(0, calib_size, batch_size):
        batch_tensor = tokens[i : i + batch_size]
        batches.append(batch_tensor.to(device="cuda"))

    # batched_tokens = tokens.view(-1, batch_size, max_length).to(device="cuda")

    return batches


def chunk_text(model, tokenizer, long_texts: str, min_threshold):
    input_ids = tokenizer(
        long_texts, truncation=False, return_tensors="pt", add_special_tokens=False
    )["input_ids"]

    max_length = min(1028, model.config.max_position_embeddings)

    n_chunks = input_ids[0].size(0) // max_length
    chunked = input_ids[0][: n_chunks * max_length].view(-1, max_length)
    return chunked


# @torch.no_grad()
# def compute_perplexity(
#     model, tokenizer, bs=16, device="cuda", dataset="wikitext", adapter: ModelAdapter = None
# ):

#     model.eval()

#     if dataset == "wikitext":
#         dataset_obj = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
#         text = "\n\n".join(dataset_obj["text"])

#     elif dataset == "c4":
#         dataset_obj = load_dataset(
#             "json",
#             data_files={
#                 "validation": "https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz"
#             },
#         )


#         texts = [t for t in dataset_obj["validation"]["text"] if len(t.strip()) > 0]
#         text = "\n\n".join(texts[:5000])


#     elif dataset == "alpaca":
#         texts = get_alpaca_eval_data()
#         text = "\n\n".join(texts)


#     elif dataset.startswith("alpaca_reformulated"):
#         ## We can evaluate with normal alpaca evaluation data
#         texts = get_alpaca_eval_data()
#         text = "\n\n".join(texts)


#     elif dataset == "GSM8K":
#         ## Just for evaluation, we can use 200 samples of the GSM8K dataset for evaluation, for now
#         texts = get_GSM8K_eval_data(n_samples=200)
#         text = "\n\n".join(texts)
#     else:
#         raise ValueError(f"Unknown dataset: {dataset}. Must be 'wikitext', 'c4', or 'alpaca'")


#     testenc = tokenizer(text, return_tensors="pt")

#     testenc = testenc.input_ids

#     seqlen = 1028

#     nsamples = min(testenc.numel() // seqlen, 1028)

#     nlls = []
#     total_tokens_processed = 0
#     print(f"nsamples {nsamples}")

#     torch.cuda.synchronize()
#     t_start = time.perf_counter()

#     for i in range(0, nsamples, bs):
#         elapsed_so_far = time.perf_counter() - t_start
#         if nlls:
#             running_ppl = torch.exp(torch.stack(nlls).sum() / (total_tokens_processed)).item()
#             tps = total_tokens_processed / elapsed_so_far if elapsed_so_far > 0 else 0
#             print(
#                 f"\rsample {i}/{nsamples} | ppl: {running_ppl:.2f} | {tps:,.0f} tok/s | {elapsed_so_far:.1f}s    ",
#                 end="",
#                 flush=True,
#             )
#         else:
#             print(f"\rsample {i}/{nsamples}", end="", flush=True)

#         j = min(i + bs, nsamples)

#         inputs = testenc[:, (i * seqlen) : (j * seqlen)].to(device)
#         inputs = inputs.reshape(j - i, seqlen)

#         lm_logits = model(inputs).logits

#         shift_logits = lm_logits[:, :-1, :].contiguous()
#         shift_labels = inputs[:, 1:]

#         loss_fct = torch.nn.CrossEntropyLoss()
#         loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))

#         neg_log_likelihood = loss.float() * (seqlen - 1) * (j - i)

#         nlls.append(neg_log_likelihood)

#         total_tokens_processed += (j - i) * seqlen

#     torch.cuda.synchronize()
#     t_end = time.perf_counter()
#     elapsed = t_end - t_start
#     tokens_per_sec = total_tokens_processed / elapsed
#     print(f"\n── Throughput ──")
#     print(f"  Total tokens : {total_tokens_processed:,}")
#     print(f"  Wall time    : {elapsed:.2f} s")
#     print(f"  Throughput   : {tokens_per_sec:,.0f} tok/s ({tokens_per_sec / 1000:.1f} ktok/s)")

#     if adapter:
#         adapter.metrics["throughput_tok/s"] = tokens_per_sec
#         adapter.metrics["throughput_ktok/s"] = tokens_per_sec / 1000

#     # Compute perplexity
#     # ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seqlen))

#     ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * (seqlen - 1)))

#     # Empty CUDA cache to save memory
#     torch.cuda.empty_cache()

#     return ppl.item()


def get_alpaca_eval_data(n_samples: int = 500):
    # tatsu-lab/alpaca only has a "train" split, so we hold out the
    # last `n_samples` examples as a pseudo-test set.
    dataset = load_dataset("tatsu-lab/alpaca", split="train")
    dataset = dataset.select(range(len(dataset) - n_samples, len(dataset)))

    formatted_texts = []
    for example in dataset:
        if example.get("input", ""):
            text = (
                f"Below is an instruction that describes a task, paired with an input that provides further context. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{example['instruction']}\n\n"
                f"### Input:\n{example['input']}\n\n"
                f"### Response:\n{example['output']}"
            )
        else:
            text = (
                f"Below is an instruction that describes a task. "
                f"Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{example['instruction']}\n\n"
                f"### Response:\n{example['output']}"
            )

        formatted_texts.append(text)

    return formatted_texts


def get_GSM8K_eval_data(n_samples: int = 200):
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    dataset = dataset.select(range(len(dataset) - n_samples, len(dataset)))

    formatted_texts = []
    for example in dataset:
        text = (
            f"Below is an instruction that describes a task, paired with an input that provides further context. "
            f"Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{example['question']}\n\n"
            f"### Response:\n{example['answer']}"
        )
        formatted_texts.append(text)

    return formatted_texts


@torch.no_grad()
def evaluate_perplexity_alpaca(model, tokenizer, device="cuda"):
    texts = get_alpaca_eval_data()

    model.eval()
    total_loss = 0.0
    total_tokens = 0

    max_length = 1028

    print(f"Evaluating Perplexity on {len(texts)} samples...")

    for text in texts:
        inputs = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(device)

        labels = inputs["input_ids"].clone()

        outputs = model(**inputs, labels=labels)
        loss = outputs.loss

        seq_len = inputs["input_ids"].size(1)

        if not torch.isfinite(loss):
            print("Warning: Non-finite loss detected")
            continue

        total_loss += loss.item() * seq_len
        total_tokens += seq_len

    if total_tokens == 0:
        return float("inf")

    avg_nll = total_loss / total_tokens
    ppl = math.exp(avg_nll)

    print(f"Alpaca Perplexity: {ppl:.2f}")
    return ppl
