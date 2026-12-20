"""Ch4 math reasoning SFT helpers tailored for RTX 5070 Ti (16 GB) + Qwen3-0.6B.

Provides explicit boundary resolution for VRAM-safe TrainingArguments,
DeepMath-103K sample formatting with <think> blocks, and deterministic filtering
that can be unit-tested offline before running GPU training.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dive_llms.runtime import RuntimeConfigError, resolve_runtime_spec


class ChatTokenizer(Protocol):
    """Minimal structural protocol satisfied by HuggingFace chat tokenizers."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = True,
    ) -> dict[str, Any]:
        """Format and tokenize a chat message list into input_ids."""


@dataclass(frozen=True, slots=True)
class MathSftSpec:
    """Validated hyperparameter & memory budget specification for Ch4 math SFT."""

    model_id: str
    dataset_id: str
    output_dir: Path
    max_samples: int
    max_seq_len: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    num_train_epochs: float
    use_lora: bool
    lora_r: int
    lora_alpha: int
    gradient_checkpointing: bool
    bf16: bool


def resolve_math_sft_spec(
    *,
    preset_or_model: str = "qwen3-0.6b-base",
    dataset_id: str = "zwhe99/DeepMath-103K",
    output_dir: Path | str = Path("checkpoints/ch4-qwen3-0.6b-math"),
    max_samples: int = 1000,
    max_seq_len: int = 2048,
    per_device_train_batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-5,
    num_train_epochs: float = 1.0,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    cuda_available: bool | None = None,
    host_ram_gb: float | None = None,
) -> MathSftSpec:
    """Validate and resolve Ch4 SFT training defaults for single-GPU 16 GB VRAM."""
    runtime = resolve_runtime_spec(
        preset_or_model=preset_or_model,
        task="causal_lm",
        cuda_available=cuda_available,
        host_ram_gb=host_ram_gb,
    )

    if max_samples <= 0:
        raise RuntimeConfigError("max_samples must be positive.")
    if max_seq_len < 128 or max_seq_len > 8192:
        raise RuntimeConfigError(
            f"max_seq_len={max_seq_len} outside safe local training bounds [128, 8192]."
        )
    if per_device_train_batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise RuntimeConfigError("Batch size and gradient accumulation must be positive.")
    if learning_rate <= 0:
        raise RuntimeConfigError("learning_rate must be positive.")
    if num_train_epochs <= 0:
        raise RuntimeConfigError("num_train_epochs must be positive.")
    if use_lora and (lora_r <= 0 or lora_alpha <= 0):
        raise RuntimeConfigError("LoRA rank and alpha must be positive when use_lora=True.")

    return MathSftSpec(
        model_id=runtime.model_id,
        dataset_id=dataset_id,
        output_dir=Path(output_dir),
        max_samples=max_samples,
        max_seq_len=max_seq_len,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        gradient_checkpointing=True,
        bf16=runtime.dtype == "bfloat16",
    )


def format_math_distill_messages(
    question: str,
    reasoning_solution: str,
    final_answer: str | None = None,
) -> list[dict[str, str]]:
    """Format a DeepMath/R1 distillation record into user/assistant chat messages."""
    clean_q = question.strip()
    clean_sol = reasoning_solution.strip()
    if not clean_q or not clean_sol:
        raise ValueError("Both question and reasoning_solution must be non-empty.")

    assistant_body = f"<think>\n{clean_sol}\n</think>"
    if final_answer is not None and final_answer.strip():
        assistant_body = f"{assistant_body}\nFinal Answer: {final_answer.strip()}"

    return [
        {"role": "user", "content": clean_q},
        {"role": "assistant", "content": assistant_body},
    ]


def filter_numeric_math_examples(
    records: Iterable[Mapping[str, Any]],
    *,
    max_samples: int,
) -> list[dict[str, str]]:
    """Filter DeepMath-style records to clean integer answers up to max_samples."""
    selected: list[dict[str, str]] = []
    for item in records:
        answer = str(item.get("final_answer", "")).strip()
        question = str(item.get("question", "")).strip()
        solution = str(item.get("r1_solution_1", "")).strip()
        if not (answer.isdigit() and question and solution):
            continue
        selected.append(
            {
                "question": question,
                "r1_solution_1": solution,
                "final_answer": answer,
            }
        )
        if len(selected) >= max_samples:
            break
    return selected


def tokenize_math_example(
    tokenizer: ChatTokenizer,
    example: Mapping[str, str],
    *,
    max_seq_len: int,
) -> dict[str, Any] | None:
    """Tokenize one math record and drop samples exceeding max_seq_len."""
    messages = format_math_distill_messages(
        example["question"],
        example["r1_solution_1"],
        example.get("final_answer"),
    )
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
    )
    input_ids = list(encoded["input_ids"])
    if len(input_ids) > max_seq_len:
        return None
    encoded["input_ids"] = input_ids
    encoded["labels"] = list(input_ids)
    encoded["length"] = len(input_ids)
    return encoded
