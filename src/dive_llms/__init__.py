"""Local runtime, Qwen3-0.6B adapters, and study utilities for Dive into LLMs."""

from dive_llms.runtime import (
    MODEL_PRESETS,
    ApiSettings,
    ModelPreset,
    RuntimeConfigError,
    RuntimeSpec,
    UnsupportedModelError,
    resolve_api_settings,
    resolve_runtime_spec,
)

__all__ = [
    "MODEL_PRESETS",
    "ApiSettings",
    "ModelPreset",
    "RuntimeConfigError",
    "RuntimeSpec",
    "UnsupportedModelError",
    "resolve_api_settings",
    "resolve_runtime_spec",
]
