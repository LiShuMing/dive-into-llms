"""Explicit runtime specification, model presets, and safety checks.

Enforces fail-closed validation against incompatible model artifacts (for example,
GGUF quantization files or embedding-only checkpoints passed to causal LM tasks)
and applies memory-safe defaults for 16 GB VRAM + constrained WSL host RAM.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ModelTask = Literal["causal_lm", "vlm", "encoder_cls"]
DTypeName = Literal["bfloat16", "float16", "float32"]

LOCAL_QWEN25_VL_3B_PATH = Path(
    os.environ.get(
        "DIVE_LLMS_QWEN_VL_PATH",
        str(
            Path.home()
            / "work"
            / "LLaMA-Factory"
            / "apps"
            / "photo_rag"
            / "models"
            / "models"
            / "Qwen--Qwen2.5-VL-3B-Instruct"
            / "snapshots"
            / "master"
        ),
    )
)
HF_CACHE_HUB_DIR = Path.home() / ".cache" / "huggingface" / "hub"


class RuntimeConfigError(ValueError):
    """Raised when runtime configuration violates hardware or environment invariants."""


class UnsupportedModelError(RuntimeConfigError):
    """Raised when a model identifier or artifact is incompatible with the requested task."""


@dataclass(frozen=True, slots=True)
class ModelPreset:
    """Declarative metadata for a recommended local study model."""

    key: str
    repo_id: str
    task: ModelTask
    chapters: tuple[str, ...]
    approx_bf16_gb: float
    min_transformers_minor: tuple[int, int]
    notes: str
    local_override: Path | None = None

    def resolve_source(self) -> str:
        """Return local directory path when available, otherwise the HuggingFace repo ID."""
        if self.local_override is not None and self.local_override.is_dir():
            return str(self.local_override)
        return self.repo_id

    def is_cached_locally(self, hf_hub_dir: Path | None = None) -> bool:
        """Return whether weights exist either at local_override or in the HF hub cache."""
        if self.local_override is not None and self.local_override.is_dir():
            return True
        hub_dir = hf_hub_dir if hf_hub_dir is not None else HF_CACHE_HUB_DIR
        cache_name = f"models--{self.repo_id.replace('/', '--')}"
        snapshots_dir = hub_dir / cache_name / "snapshots"
        if not snapshots_dir.is_dir():
            return False
        return any(child.is_dir() for child in snapshots_dir.iterdir())


MODEL_PRESETS: dict[str, ModelPreset] = {
    "qwen3-0.6b": ModelPreset(
        key="qwen3-0.6b",
        repo_id="Qwen/Qwen3-0.6B",
        task="causal_lm",
        chapters=("chapter4", "chapter5", "chapter6", "chapter7"),
        approx_bf16_gb=1.2,
        min_transformers_minor=(4, 51),
        notes="Instruct model with native <think> mode; ideal for 16 GB VRAM + 9.7 GiB RAM.",
    ),
    "qwen3-0.6b-base": ModelPreset(
        key="qwen3-0.6b-base",
        repo_id="Qwen/Qwen3-0.6B-Base",
        task="causal_lm",
        chapters=("chapter4", "chapter5", "chapter7"),
        approx_bf16_gb=1.2,
        min_transformers_minor=(4, 51),
        notes="Base model recommended for Ch4 math distillation before/after comparison.",
    ),
    "qwen2.5-vl-3b": ModelPreset(
        key="qwen2.5-vl-3b",
        repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
        task="vlm",
        chapters=("chapter8", "chapter9"),
        approx_bf16_gb=6.5,
        min_transformers_minor=(4, 49),
        notes="Locally cached multimodal model for Ch8 MLLM study & Ch9 GUI Agent LoRA.",
        local_override=LOCAL_QWEN25_VL_3B_PATH,
    ),
    "gpt2": ModelPreset(
        key="gpt2",
        repo_id="gpt2",
        task="causal_lm",
        chapters=("chapter3", "chapter7", "chapter11"),
        approx_bf16_gb=0.5,
        min_transformers_minor=(4, 30),
        notes="Lightweight baseline for EasyEdit ROME, steganography, and RLHF PPO.",
    ),
    "bert-base-uncased": ModelPreset(
        key="bert-base-uncased",
        repo_id="google-bert/bert-base-uncased",
        task="encoder_cls",
        chapters=("chapter1",),
        approx_bf16_gb=0.44,
        min_transformers_minor=(4, 30),
        notes="Encoder classification model for Ch1 fine-tuning & Gradio deployment.",
    ),
}


@dataclass(frozen=True, slots=True)
class RuntimeSpec:
    """Validated runtime execution specification for local PyTorch/HF workloads."""

    model_id: str
    task: ModelTask
    device: str
    dtype: DTypeName
    low_cpu_mem_usage: bool
    device_map: str | None
    max_host_ram_gb: float | None
    use_vllm: bool


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """OpenAI-compatible API settings resolved from environment variables or ~/.env."""

    api_key: str
    base_url: str
    model: str
    timeout_seconds: float

    def redacted_summary(self) -> dict[str, str | float]:
        """Return a safe diagnostic dictionary with credentials redacted."""
        masked_key = f"{self.api_key[:4]}...({len(self.api_key)} chars)" if self.api_key else ""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "timeout_seconds": self.timeout_seconds,
            "api_key": masked_key,
        }


def validate_model_for_task(model_id: str, task: ModelTask) -> None:
    """Reject known-incompatible model artifacts (fail-closed) before loading."""
    cleaned = model_id.strip()
    if not cleaned:
        raise UnsupportedModelError("model_id must be a non-empty preset key, repo ID, or path.")

    lowered = cleaned.lower()
    if lowered.endswith(".gguf") or ".gguf" in lowered:
        raise UnsupportedModelError(
            f"GGUF model '{model_id}' is not supported by PyTorch/Transformers training or "
            "logit-level experiments. Use HuggingFace safetensors (e.g. 'Qwen/Qwen3-0.6B')."
        )

    embedding_markers = ("embedding", "bge-", "e5-", "reranker")
    if task in ("causal_lm", "vlm") and any(marker in lowered for marker in embedding_markers):
        raise UnsupportedModelError(
            f"Embedding/reranker model '{model_id}' cannot be used for task '{task}'. "
            "Use a generative checkpoint such as 'Qwen/Qwen3-0.6B' or "
            "'Qwen/Qwen2.5-VL-3B-Instruct'."
        )


def resolve_runtime_spec(
    *,
    preset_or_model: str = "qwen3-0.6b",
    task: ModelTask = "causal_lm",
    device: str | None = None,
    dtype: DTypeName | None = None,
    use_vllm: bool = False,
    cuda_available: bool | None = None,
    host_ram_gb: float | None = None,
) -> RuntimeSpec:
    """Resolve and validate a RuntimeSpec at an explicit entry boundary."""
    preset = MODEL_PRESETS.get(preset_or_model)
    if preset is not None:
        if preset.task != task:
            raise UnsupportedModelError(
                f"Preset '{preset.key}' is registered for task '{preset.task}', "
                f"not requested task '{task}'."
            )
        model_id = preset.resolve_source()
        approx_gb = preset.approx_bf16_gb
    else:
        validate_model_for_task(preset_or_model, task)
        model_id = preset_or_model.strip()
        approx_gb = None

    validate_model_for_task(model_id, task)

    has_cuda = _detect_cuda() if cuda_available is None else cuda_available
    resolved_device = device if device is not None else ("cuda:0" if has_cuda else "cpu")

    if resolved_device.startswith("cuda") and not has_cuda:
        raise RuntimeConfigError(
            f"Requested CUDA device '{resolved_device}', but CUDA is unavailable."
        )

    if use_vllm and not resolved_device.startswith("cuda"):
        raise RuntimeConfigError("vLLM inference requires a CUDA device.")

    resolved_dtype: DTypeName
    if dtype is not None:
        resolved_dtype = dtype
    elif resolved_device.startswith("cuda"):
        resolved_dtype = "bfloat16"
    else:
        resolved_dtype = "float32"

    resolved_ram = _detect_host_ram_gb() if host_ram_gb is None else host_ram_gb
    if approx_gb is not None and resolved_ram is not None and approx_gb * 1.4 > resolved_ram:
        raise RuntimeConfigError(
            f"Model '{model_id}' (~{approx_gb:.1f} GB) risks host RAM OOM on "
            f"{resolved_ram:.1f} GiB WSL RAM; use a smaller model or quantized loading."
        )

    return RuntimeSpec(
        model_id=model_id,
        task=task,
        device=resolved_device,
        dtype=resolved_dtype,
        low_cpu_mem_usage=True,
        device_map="auto" if resolved_device.startswith("cuda") else None,
        max_host_ram_gb=resolved_ram,
        use_vllm=use_vllm,
    )


def resolve_api_settings(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> ApiSettings:
    """Resolve OpenAI-compatible API settings from env and optional ~/.env without printing keys."""
    merged: dict[str, str] = {}
    candidate_env = Path.home() / ".env" if dotenv_path is None else dotenv_path
    if candidate_env.is_file():
        merged.update(_parse_simple_dotenv(candidate_env))

    source_env = os.environ if env is None else env
    for key in (
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "LLM_BASE_URL",
        "OPENAI_BASE_URL",
        "LLM_MODEL",
        "MODEL_ID",
        "LLM_TIMEOUT",
    ):
        value = source_env.get(key)
        if value:
            merged[key] = value

    api_key = merged.get("LLM_API_KEY") or merged.get("OPENAI_API_KEY") or ""
    base_url = merged.get("LLM_BASE_URL") or merged.get("OPENAI_BASE_URL") or ""
    model = merged.get("LLM_MODEL") or merged.get("MODEL_ID") or ""
    timeout_raw = merged.get("LLM_TIMEOUT", "60")

    if not api_key:
        raise RuntimeConfigError("Missing LLM_API_KEY (or OPENAI_API_KEY) in environment / ~/.env.")
    if not base_url:
        raise RuntimeConfigError(
            "Missing LLM_BASE_URL (or OPENAI_BASE_URL) in environment / ~/.env."
        )
    if not model:
        raise RuntimeConfigError("Missing LLM_MODEL (or MODEL_ID) in environment / ~/.env.")

    try:
        timeout_seconds = float(timeout_raw)
    except ValueError as exc:
        raise RuntimeConfigError(f"Invalid LLM_TIMEOUT value: {timeout_raw!r}") from exc

    if timeout_seconds <= 0:
        raise RuntimeConfigError("LLM_TIMEOUT must be a positive number.")

    return ApiSettings(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_seconds=timeout_seconds,
    )


def _parse_simple_dotenv(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a dotenv file without mutating os.environ."""
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def _detect_cuda() -> bool:
    """Check whether PyTorch reports an available CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _detect_host_ram_gb() -> float | None:
    """Read total host RAM in GiB from /proc/meminfo on Linux."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / (1024.0 * 1024.0)
    return None
