"""Deterministic mixed calibration packing with auditable token provenance.

No model weights, GPU allocation, network access or writes occur on import.
This deliberately preserves the received Q+A/add-generation-prompt/EOS recipe;
it does not claim that the collaborator's historical runs used these revisions.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Iterable


def canonical_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def token_hash(tokens: list[int]) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        if type(token) is not int or not 0 <= token < 2**32:
            raise ValueError("token IDs must be unsigned 32-bit integers")
        digest.update(struct.pack("<I", token))
    return digest.hexdigest()


@dataclass(frozen=True)
class Source:
    name: str
    dataset_id: str
    revision: str
    configuration: str | None
    split: str
    percent: int

    def __post_init__(self) -> None:
        if self.name not in {"alpaca", "GSM8K", "CodeAlpaca"}:
            raise ValueError("unsupported calibration source")
        if not self.dataset_id or not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("each source needs a dataset ID and immutable commit")
        if self.split != "train":
            raise ValueError("calibration must not use evaluation splits")
        if type(self.percent) is not int or not 0 < self.percent <= 100:
            raise ValueError("source percentage must be a positive integer")


def allocate_blocks(total: int, sources: list[Source]) -> list[int]:
    if type(total) is not int or total <= 0:
        raise ValueError("block count must be a positive integer")
    if not sources or len({s.name for s in sources}) != len(sources):
        raise ValueError("sources must be nonempty and unique")
    if sum(s.percent for s in sources) != 100:
        raise ValueError("mixture percentages must sum to 100")
    exact = [Fraction(total * s.percent, 100) for s in sources]
    counts = [int(n) for n in exact]
    order = sorted(range(len(counts)), key=lambda i: -(exact[i] - counts[i]))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def format_row(source: Source, row: dict, tokenizer: Any) -> str:
    if not getattr(tokenizer, "chat_template", None) or not tokenizer.eos_token:
        raise ValueError("a verified chat template and EOS token are required")
    if source.name == "GSM8K":
        question, answer = row["question"], row["answer"]
    else:
        question = row["instruction"]
        if row.get("input"):
            if not isinstance(row["input"], str):
                raise ValueError("input must be text")
            question += "\n\n" + row["input"]
        answer = row["output"]
    if not isinstance(question, str) or not isinstance(answer, str):
        raise ValueError("question and answer must be text")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=True,
    ) + tokenizer.eos_token


def pack_source(
    source: Source,
    ordered_rows: Iterable[tuple[int, dict]],
    tokenizer: Any,
    block_count: int,
    sequence_length: int,
) -> tuple[list[list[int]], dict]:
    if type(sequence_length) is not int or sequence_length <= 0:
        raise ValueError("sequence length must be a positive integer")
    if type(block_count) is not int or block_count < 0:
        raise ValueError("block count must be nonnegative")
    target = block_count * sequence_length
    tokens: list[int] = []
    rows, seen = [], set()
    if target:
        for row_index, row in ordered_rows:
            if type(row_index) is not int or row_index < 0 or row_index in seen:
                raise ValueError("source row indices must be unique nonnegative integers")
            seen.add(row_index)
            text = format_row(source, row, tokenizer)
            ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
            full_hash = token_hash(ids)
            if not ids:
                raise ValueError("empty tokenized calibration row")
            used = ids[: target - len(tokens)]
            start = len(tokens)
            tokens.extend(used)
            rows.append({
                "source_row_index": row_index,
                "source_row_sha256": canonical_hash(row),
                "formatted_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "full_token_sha256": full_hash,
                "full_token_count": len(ids),
                "used_token_count": len(used),
                "packed_start": start,
                "packed_end": len(tokens),
            })
            if len(tokens) == target:
                break
    if len(tokens) != target:
        raise ValueError(f"{source.name}: only {len(tokens)} of {target} required tokens")
    blocks = [tokens[i:i + sequence_length] for i in range(0, target, sequence_length)]
    return blocks, {
        "source": asdict(source),
        "blocks": block_count,
        "tokens": target,
        "token_sha256": token_hash(tokens),
        "block_sha256": [token_hash(block) for block in blocks],
        "rows": rows,
    }


def build_calibration(
    recipe: dict, tokenizer: Any, ordered_sources: dict[str, Iterable[tuple[int, dict]]]
) -> tuple[list[list[int]], dict]:
    """Pack pre-shuffled sources; the network loader is separate and explicit."""
    config = recipe["calibration"]
    if not re.fullmatch(r"[a-f0-9]{40}", recipe["model_revision"]):
        raise ValueError("model/tokenizer revision must be immutable")
    if any(config.get(k) is not True for k in ("include_answers", "add_generation_prompt", "append_eos")):
        raise ValueError("this packer implements only the confirmed Q+A recipe")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    sources = [Source(**s) for s in config["sources"]]
    if [s.name for s in sources] != config["source_order"]:
        raise ValueError("source order disagrees with recipe")
    if set(ordered_sources) != {s.name for s in sources}:
        raise ValueError("source provider does not exactly match recipe")
    counts = allocate_blocks(config["sequences"], sources)
    blocks, manifests = [], []
    for source, count in zip(sources, counts):
        packed, manifest = pack_source(source, ordered_sources[source.name], tokenizer, count, config["sequence_length"])
        blocks.extend(packed)
        manifests.append(manifest)
    total_tokens = sum(len(block) for block in blocks)
    if total_tokens != config["total_tokens"]:
        raise ValueError("recipe total token count mismatch")
    identity = {"model_id": recipe["model_id"], "model_revision": recipe["model_revision"], "calibration": config}
    return blocks, {
        "schema_version": 1,
        "recipe": identity,
        "recipe_sha256": canonical_hash(identity),
        "token_hash_encoding": "unsigned 32-bit little-endian token IDs; SHA-256",
        "tokenizer_chat_template_sha256": canonical_hash(tokenizer.chat_template),
        "tokenizer_eos_token": tokenizer.eos_token,
        "source_manifests": manifests,
        "total_tokens": total_tokens,
        "blocks_sha256": canonical_hash([token_hash(block) for block in blocks]),
    }


def load_pinned_sources(recipe: dict) -> dict:
    """Explicitly download ONLY datasets, not model weights, using exact commits.

    Matching datasets.shuffle(seed) reproduces the received loader's ordering.
    Original row indices are attached before the shuffle, not after it.
    """
    from datasets import load_dataset

    result = {}
    for raw in recipe["calibration"]["sources"]:
        source = Source(**raw)
        dataset = load_dataset(source.dataset_id, source.configuration, split=source.split, revision=source.revision)
        column = "_mixed_pruning_original_row_index"
        if column in dataset.column_names:
            raise ValueError("reserved provenance column already exists")
        dataset = dataset.add_column(column, list(range(len(dataset))))
        dataset = dataset.shuffle(seed=recipe["calibration"]["seed"])
        def indexed_rows(rows, provenance_column=column):
            for sample in rows:
                sample = dict(sample)
                index = sample.pop(provenance_column)
                yield index, sample
        result[source.name] = indexed_rows(dataset)
    return result
