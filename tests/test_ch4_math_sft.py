"""Offline tests for Ch4 math SFT spec validation and data preprocessing."""

from __future__ import annotations

from typing import Any

import pytest

from dive_llms.ch4_math_sft import (
    filter_numeric_math_examples,
    format_math_distill_messages,
    resolve_math_sft_spec,
    tokenize_math_example,
)
from dive_llms.runtime import RuntimeConfigError


class _FakeTokenizer:
    """Deterministic word-level fake tokenizer with zero external dependencies."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = True,
    ) -> dict[str, Any]:
        del add_generation_prompt, tokenize, return_dict
        tokens = [
            idx + 1
            for idx, _ in enumerate(" ".join(msg["content"] for msg in conversation).split())
        ]
        return {"input_ids": tokens, "attention_mask": [1] * len(tokens)}


def test_resolve_math_sft_spec_defaults_for_16gb_gpu() -> None:
    spec = resolve_math_sft_spec(
        preset_or_model="qwen3-0.6b-base",
        cuda_available=True,
        host_ram_gb=9.7,
    )
    assert spec.model_id == "Qwen/Qwen3-0.6B-Base"
    assert spec.per_device_train_batch_size == 1
    assert spec.gradient_checkpointing is True
    assert spec.bf16 is True


def test_resolve_math_sft_spec_rejects_out_of_bounds_seq_len() -> None:
    with pytest.raises(RuntimeConfigError, match="max_seq_len"):
        resolve_math_sft_spec(
            preset_or_model="qwen3-0.6b",
            max_seq_len=32768,
            cuda_available=True,
            host_ram_gb=9.7,
        )


def test_filter_and_tokenize_math_examples() -> None:
    raw = [
        {"question": "2+2?", "r1_solution_1": "Add two and two to get 4.", "final_answer": "4"},
        {"question": "Solve x", "r1_solution_1": "Fraction result", "final_answer": "1/2"},
        {"question": "3+5?", "r1_solution_1": "Add three and five.", "final_answer": "8"},
    ]
    filtered = filter_numeric_math_examples(raw, max_samples=5)
    assert [item["final_answer"] for item in filtered] == ["4", "8"]

    msgs = format_math_distill_messages("2+2?", "Step 1", "4")
    assert msgs[0]["role"] == "user"
    assert "<think>" in msgs[1]["content"]

    tok = _FakeTokenizer()
    encoded = tokenize_math_example(tok, filtered[0], max_seq_len=64)
    assert encoded is not None
    assert encoded["labels"] == encoded["input_ids"]
    assert tokenize_math_example(tok, filtered[0], max_seq_len=2) is None
