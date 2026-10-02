"""Qwen3-MoE saliency-score variation experiment."""

from .scoring import (
    SCORE_KEYS,
    Qwen3ScoreCollector,
    clear_router_masks,
    instrument_qwen3_moe,
    pruning_sets,
    set_router_masks,
)

__all__ = [
    "SCORE_KEYS",
    "Qwen3ScoreCollector",
    "clear_router_masks",
    "instrument_qwen3_moe",
    "pruning_sets",
    "set_router_masks",
]
