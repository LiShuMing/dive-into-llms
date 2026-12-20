# AGENTS.md — Repository Engineering Guide

Canonical instruction entry point for AI coding agents working in this repository.

## Mandatory Rules

1. Read [RULES.md](RULES.md) first (and re-read before any commit, amend, rewrite, or push).
   Strict Gmail-only commit identity (`shuming.li <ming.moriarty@gmail.com>`) and
   public-content/credential safety rules apply to every agent and subagent.
2. Follow the multi-language version pins, formatter baselines, and testing discipline
   defined by Norma (`~/work/norma/STANDARDS.md` and `standards/versions.toml`).
3. Keep upstream tutorial chapters under `documents/chapter1`..`chapter11` intact; place local
   engineering adapters, runnable scripts, and tests in `src/dive_llms/` and `tests/`.

## Local ML Environment & Hardware Constraints

- **Thin venv (zero-copy ML reuse)**: Use `.venv` (`Python 3.12.3`) overlaying
  `~/.venvs/ml-cu13` (`torch 2.11+cu130`, `transformers 5.x`, `vllm 0.25`) via `_shared_ml.pth`.
  Never install duplicate copies of `torch`, `nvidia-*`, `triton`, or `vllm` into `.venv`.
- **Hardware budget**: `RTX 5070 Ti` (16 GB VRAM) + WSL host RAM (~9.7 GiB). Always load HF
  models with `low_cpu_mem_usage=True` and `dtype=torch.bfloat16` (or LoRA/4-bit) to avoid
  host RAM OOM kills.
- **Model selection**:
  - Local text experiments (Ch4/Ch5/Ch6/Ch7): use HuggingFace generative `Qwen/Qwen3-0.6B`
    or `Qwen/Qwen3-0.6B-Base` (safetensors). Do **not** pass `~/.cache/qmd/models/*Embedding*.gguf`
    to causal LM or training pipelines (embedding-only + GGUF format).
  - Multimodal / GUI Agent (Ch8/Ch9): reuse the local cached `Qwen/Qwen2.5-VL-3B-Instruct`
    and local `~/work/LLaMA-Factory` with LoRA/QLoRA.
  - API chapters (Ch2/Ch10): load OpenAI-compatible credentials from `~/.env` (`LLM_API_KEY`,
    `LLM_BASE_URL`, `LLM_MODEL`) without printing secret values.
  - Ch11 RLHF (`trl==0.9.4` + `transformers==4.51.3`): requires a dedicated `.venv-rlhf`
    thin overlay when running legacy `PPOTrainer` APIs incompatible with `transformers 5.x`.

## Engineering & Testing Discipline

- **Explicit over implicit**: validate inputs and resolve defaults at entry boundaries
  (`resolve_runtime_spec`); fail closed with typed errors rather than silently degrading.
- **Mechanism-learning exception**: self-contained pedagogical implementations (such as Ch7
  Huffman/FLC steganography) are intentionally kept dependency-light for study clarity.
- **Offline deterministic tests**: default `pytest` suites under `tests/` must run 100%
  offline without GPU or network access; report `passed`, `failed`, `skipped`, and `never-run`
  separately.
- **Never commit runtime state or secrets**: `.venv/`, `.env*`, downloaded `model/`/`dataset/`,
  `checkpoints/`, and `outputs/` are excluded via `.git/info/exclude`.

## Local Checks

```bash
make check
```
