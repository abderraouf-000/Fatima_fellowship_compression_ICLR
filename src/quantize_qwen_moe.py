"""Quantize Qwen MoE, then restore score-based router-only pruning.

Expert weights remain intact in the compressed checkpoint. The selected
experts are masked at runtime after loading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AWQ-quantize Qwen MoE and record router-only pruning."
    )
    parser.add_argument("--model", required=True, help="Qwen MoE model path or ID.")
    parser.add_argument("--output", required=True, help="Output directory for W4A16.")
    parser.add_argument(
        "--dataset",
        default="openai/gsm8k",
        help="Calibration dataset. GSM8K uses the 'main' configuration.",
    )
    parser.add_argument("--dataset-config", default="main")
    parser.add_argument("--split", default="train[:512]")
    parser.add_argument("--num-calibration-samples", type=int, default=512)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--scores", type=Path, help="REAP score JSON used for router pruning.")
    parser.add_argument("--pruning-strategy", default="reap")
    parser.add_argument("--compression-ratio", type=float, default=0.25)
    parser.add_argument("--exclude-hitters", action="store_true")
    return parser.parse_args()


def _format_example(example: dict[str, Any], tokenizer: Any) -> dict[str, str]:
    try:
        if "question" in example and "answer" in example:
            user_content = example["question"]
            assistant_content = example["answer"]
        else:
            user_content = example["instruction"]
            assistant_content = example["output"]
    except KeyError as exc:
        raise ValueError(
            "The calibration dataset must provide either 'question'/'answer' "
            "or 'instruction'/'output' columns."
        ) from exc

    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


def build_calibration_dataset(
    tokenizer: Any,
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    max_seq_length: int,
) -> Any:
    dataset = load_dataset(dataset_name, dataset_config, split=split)
    dataset = dataset.map(
        lambda example: _format_example(example, tokenizer),
        remove_columns=dataset.column_names,
    )
    return dataset.map(
        lambda batch: tokenizer(
            batch["text"],
            max_length=max_seq_length,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        ),
        batched=True,
        remove_columns=["text"],
    )


def _select_pruned_experts(
    scores_path: Path,
    strategy: str,
    compression_ratio: float,
    exclude_hitters: bool,
) -> dict[int, list[int]]:
    with scores_path.open(encoding="utf-8") as score_file:
        payload = json.load(score_file)

    metadata = payload.get("metadata", {})
    if metadata.get("model") and "qwen3-30b-a3b" not in metadata["model"].lower():
        raise ValueError(f"Scores were produced for {metadata['model']!r}, not Qwen3-30B-A3B.")
    if not 0 < compression_ratio < 1:
        raise ValueError("--compression-ratio must be between 0 and 1.")

    selected: dict[int, list[int]] = {}
    for layer in payload.get("layers", []):
        experts = layer.get("experts", [])
        if not experts:
            raise ValueError(f"Layer {layer.get('layer')} has no expert scores.")
        if strategy not in experts[0]:
            available = ", ".join(sorted(experts[0]))
            raise ValueError(
                f"Unknown score {strategy!r} in layer {layer.get('layer')}; "
                f"available fields: {available}"
            )
        count = int(len(experts) * compression_ratio)
        if count <= 0 or count >= len(experts) - 8:
            raise ValueError(
                f"Layer {layer.get('layer')} would prune {count} of {len(experts)} "
                "experts; leave at least eight experts."
            )
        protected = set()
        if exclude_hitters:
            protected = {
                item["expert"]
                for item in sorted(experts, key=lambda item: item["p_j"], reverse=True)[:8]
            }
        candidates = sorted(experts, key=lambda item: item[strategy])
        selected[int(layer["layer"])] = [
            item["expert"]
            for item in candidates
            if item["expert"] not in protected
        ][:count]
    if not selected:
        raise ValueError(f"No layers found in score file {scores_path}.")
    return selected


def add_unnormalized_replaceability_scores(
    scores_path: str | Path,
) -> int:
    """Add n_j-weighted replaceability scores to a Qwen score file.

    The public strategy name intentionally follows the requested spelling:
    ``replacability_only_unnormalized``.
    """
    score_path = Path(scores_path)
    with score_path.open(encoding="utf-8") as score_file:
        payload = json.load(score_file)

    updated = 0
    for layer in payload.get("layers", []):
        for expert in layer.get("experts", []):
            if "n_j" not in expert or "replaceability_only" not in expert:
                raise ValueError(
                    "Each expert must contain n_j and replaceability_only."
                )
            expert["replacability_only_unnormalized"] = (
                expert["n_j"] * expert["replaceability_only"]
            )
            updated += 1

    score_definitions = payload.setdefault("score_definitions", {})
    score_definitions[
        "replacability_only_unnormalized"
    ] = "n_j * replaceability_only"
    with score_path.open("w", encoding="utf-8") as score_file:
        json.dump(payload, score_file, indent=2)
        score_file.write("\n")
    return updated


def _masked_router_forward(self: Any, hidden_states: torch.Tensor):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = F.linear(hidden_states, self.weight)
    router_logits = router_logits.masked_fill(self._mo_de_drop_mask, float("-inf"))
    router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
    router_top_value, router_indices = torch.topk(
        router_probs, self.top_k, dim=-1
    )
    if self.norm_topk_prob:
        router_top_value = router_top_value / router_top_value.sum(
            dim=-1, keepdim=True
        )
    return router_logits, router_top_value.to(router_logits.dtype), router_indices


def apply_router_pruning(model: Any, experts_by_layer: dict[int, list[int]]) -> None:
    """Mask selected experts without touching compressed expert weights.

    The mask is runtime behavior, so the quantized checkpoint remains a normal
    compressed-tensors checkpoint. Call this after every checkpoint load.
    """
    for layer_idx, experts_to_drop in experts_by_layer.items():
        router = model.model.layers[layer_idx].mlp.gate
        mask = torch.zeros(
            router.num_experts, dtype=torch.bool, device=router.weight.device
        )
        mask[experts_to_drop] = True
        router._mo_de_drop_mask = mask
        router.forward = MethodType(_masked_router_forward, router)


def load_pruned_quantized_model(
    path: str | Path,
    scores_path: str | Path,
    strategy: str = "reap",
    compression_ratio: float = 0.25,
    exclude_hitters: bool = False,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load a compressed checkpoint and restore router-only pruning."""
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    experts_by_layer = _select_pruned_experts(
        Path(scores_path), strategy, compression_ratio, exclude_hitters
    )
    apply_router_pruning(model, experts_by_layer)
    return model, tokenizer


def load_pruned_bitsandbytes_model(
    path: str | Path,
    scores_path: str | Path,
    strategy: str = "reap",
    compression_ratio: float = 0.25,
    exclude_hitters: bool = False,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load a pruned FP16 checkpoint directly as NF4 with BitsAndBytes."""
    from transformers import BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=trust_remote_code
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["lm_head", "mlp.gate"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        path,
        quantization_config=bnb_config,
        # BitsAndBytes 4-bit validation rejects any CPU/disk entries produced
        # by auto placement. The L40S stage is reserved for this model.
        device_map={"": 0},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    experts_by_layer = _select_pruned_experts(
        Path(scores_path), strategy, compression_ratio, exclude_hitters
    )
    apply_router_pruning(model, experts_by_layer)
    return model, tokenizer


def load_pruned_bf16_model(
    path: str | Path,
    scores_path: str | Path,
    strategy: str = "reap",
    compression_ratio: float = 0.25,
    exclude_hitters: bool = False,
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load the original checkpoint in BF16 and restore router-only pruning."""
    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=trust_remote_code
    )
    model = AutoModelForCausalLM.from_pretrained(
        path,
        device_map={"": 0},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    experts_by_layer = _select_pruned_experts(
        Path(scores_path), strategy, compression_ratio, exclude_hitters
    )
    apply_router_pruning(model, experts_by_layer)
    return model, tokenizer


def quantize(
    model_name: str,
    output_dir: str,
    dataset_name: str,
    dataset_config: str | None,
    split: str,
    num_calibration_samples: int,
    max_seq_length: int,
    trust_remote_code: bool,
    scores_path: Path | None = None,
    pruning_strategy: str = "reap",
    compression_ratio: float = 0.25,
    exclude_hitters: bool = False,
) -> None:
    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from llmcompressor.modifiers.transform.awq import AWQModifier
        from llmcompressor.utils import load_context
    except ImportError as exc:
        raise RuntimeError(
            "Quantization requires llmcompressor. Install it with "
            "`uv sync --extra quantization` or `pip install llmcompressor`."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with load_context():
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=trust_remote_code,
        )

    architecture = str(getattr(model.config, "model_type", "")).lower()
    if "moe" not in architecture or "qwen" not in architecture:
        raise ValueError(
            f"--model is not a Qwen MoE checkpoint (model_type={architecture!r})."
        )

    calibration_dataset = build_calibration_dataset(
        tokenizer, dataset_name, dataset_config, split, max_seq_length
    )
    recipe = [
        AWQModifier(),
        QuantizationModifier(
            targets=["Linear"],
            scheme="W4A16",
            ignore=["lm_head", "re:.*mlp.gate$"],
        ),
    ]

    oneshot(
        model=model,
        dataset=calibration_dataset,
        recipe=recipe,
        max_seq_length=max_seq_length,
        num_calibration_samples=num_calibration_samples,
    )
    if scores_path is not None:
        experts_by_layer = _select_pruned_experts(
            scores_path, pruning_strategy, compression_ratio, exclude_hitters
        )
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "router_pruning.json").write_text(
            json.dumps(
                {
                    "strategy": pruning_strategy,
                    "compression_ratio": compression_ratio,
                    "exclude_hitters": exclude_hitters,
                    "experts_by_layer": experts_by_layer,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    model.save_pretrained(output_dir, save_compressed=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved compressed model to {output_dir}")


if __name__ == "__main__":
    args = _parse_args()
    quantize(
        model_name=args.model,
        output_dir=args.output,
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        split=args.split,
        num_calibration_samples=args.num_calibration_samples,
        max_seq_length=args.max_seq_length,
        trust_remote_code=args.trust_remote_code,
        scores_path=args.scores,
        pruning_strategy=args.pruning_strategy,
        compression_ratio=args.compression_ratio,
        exclude_hitters=args.exclude_hitters,
    )
