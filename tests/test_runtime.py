"""Offline tests for runtime boundary resolution, fail-closed checks, and API redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from dive_llms.runtime import (
    RuntimeConfigError,
    UnsupportedModelError,
    resolve_api_settings,
    resolve_runtime_spec,
)


def test_resolve_qwen3_preset_on_cuda() -> None:
    spec = resolve_runtime_spec(
        preset_or_model="qwen3-0.6b",
        task="causal_lm",
        cuda_available=True,
        host_ram_gb=9.7,
    )
    assert spec.model_id == "Qwen/Qwen3-0.6B"
    assert spec.device == "cuda:0"
    assert spec.dtype == "bfloat16"
    assert spec.low_cpu_mem_usage is True
    assert spec.device_map == "auto"


def test_rejects_gguf_and_embedding_models_fail_closed() -> None:
    gguf_path = "/tmp/models/hf_Qwen_Qwen3-Embedding-0.6B-Q8_0.gguf"
    with pytest.raises(UnsupportedModelError, match="GGUF"):
        resolve_runtime_spec(
            preset_or_model=gguf_path,
            task="causal_lm",
            cuda_available=False,
            host_ram_gb=16.0,
        )

    with pytest.raises(UnsupportedModelError, match="Embedding"):
        resolve_runtime_spec(
            preset_or_model="Qwen/Qwen3-Embedding-0.6B",
            task="causal_lm",
            cuda_available=False,
            host_ram_gb=16.0,
        )


def test_rejects_mismatched_preset_task() -> None:
    with pytest.raises(UnsupportedModelError, match="registered for task 'vlm'"):
        resolve_runtime_spec(
            preset_or_model="qwen2.5-vl-3b",
            task="causal_lm",
            cuda_available=True,
            host_ram_gb=16.0,
        )


def test_rejects_oversized_model_for_low_host_ram() -> None:
    with pytest.raises(RuntimeConfigError, match="host RAM OOM"):
        resolve_runtime_spec(
            preset_or_model="qwen2.5-vl-3b",
            task="vlm",
            cuda_available=True,
            host_ram_gb=6.0,
        )


def test_resolve_api_settings_from_dotenv_and_redacts_secret(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        'LLM_API_KEY="demo-placeholder-token-0000"\n'
        "LLM_BASE_URL=https://example.invalid/v1\n"
        "LLM_MODEL=qwen-turbo\n"
        "LLM_TIMEOUT=45\n",
        encoding="utf-8",
    )
    settings = resolve_api_settings(env={}, dotenv_path=dotenv)
    assert settings.model == "qwen-turbo"
    assert settings.timeout_seconds == 45.0
    summary = settings.redacted_summary()
    assert "demo-placeholder-token-0000" not in str(summary)
    assert str(summary["api_key"]).startswith("demo...")
