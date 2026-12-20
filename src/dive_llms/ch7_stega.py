"""Model-agnostic Ch7 LLM text steganography (Huffman & Fixed-Length Coding).

Upgrades the original GPT-2-only tutorial implementation to support any
AutoModelForCausalLM (including Qwen/Qwen3-0.6B and gpt2), while keeping
the pure-Python Huffman and FLC bit codecs 100% offline testable.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

StegaMethod = Literal["huffman", "flc"]


class StegaError(ValueError):
    """Raised when steganography inputs or probability distributions are invalid."""


@dataclass(order=True, slots=True)
class _HuffmanNode:
    """Internal binary tree node used to construct deterministic Huffman codes."""

    weight: float
    tie_breaker: int
    symbol: int | None = None
    left: _HuffmanNode | None = None
    right: _HuffmanNode | None = None


@dataclass(frozen=True, slots=True)
class StegaRunResult:
    """Structured output of a steganographic encode + decode round-trip."""

    model_id: str
    method: StegaMethod
    prompt: str
    input_bits: str
    embedded_bits: str
    recovered_bits: str
    generated_text: str
    generated_token_ids: tuple[int, ...]

    @property
    def lossless(self) -> bool:
        """Return True when recovered bits match the embedded prefix exactly."""
        return bool(self.embedded_bits) and self.embedded_bits == self.recovered_bits


def validate_bitstream(bits: str) -> str:
    """Validate that a secret payload string contains only '0' and '1'."""
    cleaned = bits.strip()
    if not cleaned:
        raise StegaError("Secret bitstream must be non-empty.")
    if any(ch not in ("0", "1") for ch in cleaned):
        raise StegaError("Secret bitstream must contain only '0' and '1' characters.")
    return cleaned


def build_huffman_codebook(probs: Sequence[float]) -> dict[int, str]:
    """Build a deterministic prefix-free Huffman codebook over candidate indices 0..k-1."""
    if len(probs) < 2:
        raise StegaError("Huffman codebook requires at least 2 candidate tokens.")
    if any(p < 0 or math.isnan(p) for p in probs):
        raise StegaError("Candidate probabilities must be non-negative finite numbers.")

    heap: list[_HuffmanNode] = [
        _HuffmanNode(weight=float(prob), tie_breaker=idx, symbol=idx)
        for idx, prob in enumerate(probs)
    ]
    heapq.heapify(heap)
    next_id = len(probs)

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        parent = _HuffmanNode(
            weight=left.weight + right.weight,
            tie_breaker=next_id,
            symbol=None,
            left=left,
            right=right,
        )
        next_id += 1
        heapq.heappush(heap, parent)

    codebook: dict[int, str] = {}

    def _walk(node: _HuffmanNode, prefix: str) -> None:
        if node.symbol is not None:
            codebook[node.symbol] = prefix or "0"
            return
        if node.left is not None:
            _walk(node.left, prefix + "0")
        if node.right is not None:
            _walk(node.right, prefix + "1")

    _walk(heap[0], "")
    return codebook


def build_flc_codebook(num_candidates: int) -> dict[int, str]:
    """Build a Fixed-Length Coding codebook for a power-of-two candidate set."""
    if num_candidates < 2 or (num_candidates & (num_candidates - 1)) != 0:
        raise StegaError(
            f"FLC requires num_candidates to be a power of 2 >= 2, got {num_candidates}."
        )
    bit_width = int(math.log2(num_candidates))
    return {idx: format(idx, f"0{bit_width}b") for idx in range(num_candidates)}


def encode_step(
    probs: Sequence[float],
    bits: str,
    bit_cursor: int,
    method: StegaMethod = "huffman",
) -> tuple[int, str]:
    """Select one candidate index matching the bitstream prefix at bit_cursor."""
    codebook = (
        build_huffman_codebook(probs) if method == "huffman" else build_flc_codebook(len(probs))
    )
    remaining = bits[bit_cursor:]
    for idx, code in codebook.items():
        if remaining.startswith(code):
            return idx, code

    # When fewer bits remain than the shortest matching code, pad with zeros deterministically.
    max_code_len = max(len(code) for code in codebook.values())
    padded = remaining.ljust(max_code_len, "0")
    for idx, code in codebook.items():
        if padded.startswith(code):
            return idx, code[: len(remaining)]

    raise StegaError("Failed to match bitstream prefix against codebook.")


def decode_step(
    probs: Sequence[float],
    chosen_index: int,
    method: StegaMethod = "huffman",
) -> str:
    """Recover the embedded bits corresponding to chosen_index given identical probabilities."""
    codebook = (
        build_huffman_codebook(probs) if method == "huffman" else build_flc_codebook(len(probs))
    )
    if chosen_index not in codebook:
        raise StegaError(f"Chosen candidate index {chosen_index} is outside codebook range.")
    return codebook[chosen_index]


def run_offline_stega_demo(
    *,
    bits: str = "1011001010110010",
    method: StegaMethod = "huffman",
) -> StegaRunResult:
    """Execute a 100% offline deterministic steganography encode+decode verification."""
    payload = validate_bitstream(bits)
    synthetic_vocab = ("the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog")
    synthetic_probs = (0.32, 0.22, 0.16, 0.11, 0.08, 0.05, 0.04, 0.02)

    cursor = 0
    chosen_ids: list[int] = []
    embedded_chunks: list[str] = []
    recovered_chunks: list[str] = []

    while cursor < len(payload):
        idx, matched = encode_step(synthetic_probs, payload, cursor, method=method)
        chosen_ids.append(idx)
        embedded_chunks.append(matched)
        decoded = decode_step(synthetic_probs, idx, method=method)
        recovered_chunks.append(decoded[: len(matched)])
        cursor += len(matched)

    return StegaRunResult(
        model_id="offline-synthetic-distribution",
        method=method,
        prompt="<offline>",
        input_bits=payload,
        embedded_bits="".join(embedded_chunks),
        recovered_bits="".join(recovered_chunks),
        generated_text=" ".join(synthetic_vocab[i] for i in chosen_ids),
        generated_token_ids=tuple(chosen_ids),
    )


def run_model_stega(
    *,
    model_id: str,
    prompt: str,
    bits: str,
    method: StegaMethod = "huffman",
    top_k: int = 8,
    max_new_tokens: int = 64,
    device: str = "cuda:0",
    dtype_name: str = "bfloat16",
) -> StegaRunResult:
    """Embed and verify a bitstream using any HuggingFace AutoModelForCausalLM."""
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    payload = validate_bitstream(bits)
    if top_k < 2:
        raise StegaError("top_k must be >= 2.")
    if method == "flc" and (top_k & (top_k - 1)) != 0:
        raise StegaError(f"FLC requires top_k to be a power of 2, got {top_k}.")

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name, torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated_ids: list[int] = []
    embedded_chunks: list[str] = []
    recovered_chunks: list[str] = []
    cursor = 0

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if cursor >= len(payload):
                break
            outputs = model(input_ids=input_ids)
            next_logits = outputs.logits[0, -1, :].float()
            probs = functional.softmax(next_logits, dim=-1)
            top_probs, top_indices = torch.topk(probs, k=top_k)
            prob_list = [float(v) for v in top_probs.cpu().tolist()]

            chosen_rank, matched_bits = encode_step(prob_list, payload, cursor, method=method)
            decoded_bits = decode_step(prob_list, chosen_rank, method=method)
            token_id = int(top_indices[chosen_rank].item())

            generated_ids.append(token_id)
            embedded_chunks.append(matched_bits)
            recovered_chunks.append(decoded_bits[: len(matched_bits)])
            cursor += len(matched_bits)

            next_token = torch.tensor([[token_id]], dtype=input_ids.dtype, device=device)
            input_ids = torch.cat([input_ids, next_token], dim=1)

    generated_text = str(tokenizer.decode(generated_ids, skip_special_tokens=True))
    return StegaRunResult(
        model_id=model_id,
        method=method,
        prompt=prompt,
        input_bits=payload,
        embedded_bits="".join(embedded_chunks),
        recovered_bits="".join(recovered_chunks),
        generated_text=generated_text,
        generated_token_ids=tuple(generated_ids),
    )
