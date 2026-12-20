# 《动手学大模型》本机运行与学习指南（RTX 5070 Ti + Norma 标准）

本指南面向当前机器环境（**RTX 5070 Ti 16 GB VRAM** + **WSL ~9.7 GiB RAM** + **`~/.venvs/ml-cu13`**），提供零拷贝环境复用、Norma 工程规范检查以及 `Qwen/Qwen3-0.6B` 适配实践。

## 1. 环境架构（Norma + 零拷贝 Thin Venv）

- **Python 版本**：`3.12.3`（位于 Norma CI 基线 `3.11 / 3.12 / 3.13` 内，且与共享 CUDA 环境 ABI 完全匹配）。
- **零拷贝复用**：项目根 `.venv` 通过 `_shared_ml.pth` 挂载 `~/.venvs/ml-cu13`（复用 `torch 2.11+cu130`、`transformers 5.13`、`vllm 0.25`），仅增量安装 `accelerate`、`peft`、`datasets`、`jupyterlab`、`ipykernel` 与 Norma 工具链（`ruff>=0.17.0`、`mypy`、`pytest`）。
- **代码质量与审计**：遵循 `~/work/norma` 基线，统一使用 `make check` 运行 `ruff` + `mypy --strict` + `pytest` + `norma_cli.py audit`。

## 2. 常用命令

```bash
# 1. 环境体检（检查 GPU / RAM / Python 栈 / 本地模型 / API 就绪度）
make doctor

# 2. 下载轻量生成模型 Qwen/Qwen3-0.6B（约 1.2 GB，支持思维链 <think>）
make download-qwen3
# 如需做 Ch4 从零蒸馏实验，推荐下载 Base 版：
make download-qwen3-base

# 3. GPU 最小推理冒烟测试（验证 Qwen3-0.6B + RTX 5070 Ti）
make smoke-qwen3

# 4. 启动 JupyterLab（Notebook 右上角选择 "Dive into LLMs (ml-cu13 / Qwen3)"）
make lab

# 5. 运行全套离线测试与 Norma 规范体检
make check
```

## 3. 模型选型与避坑说明

- **为什么不能用 `~/.cache/qmd/models/hf_Qwen_Qwen3-Embedding-0.6B-Q8_0.gguf`？**
  1. 它是 **Embedding 模型**，没有文本生成头（非 CausalLM）；
  2. 它是 **GGUF 量化格式**，无法被 `transformers`/`peft` 加载微调或读取 token logits。
  本仓库 `dive_llms.runtime` 已做 **fail-closed 校验**，传入 `.gguf` 或 Embedding 模型会直接报错拦截。
- **推荐模型分工**：
  - **Ch4 / Ch5 / Ch6 / Ch7**：使用 HuggingFace 生成版 `Qwen/Qwen3-0.6B`（或 `Qwen/Qwen3-0.6B-Base`）。
  - **Ch8 / Ch9（多模态 & GUI Agent）**：直接复用本机已缓存的 `Qwen/Qwen2.5-VL-3B-Instruct` 与本地 `~/work/LLaMA-Factory`（使用 LoRA/QLoRA 替代 7B Full SFT）。
  - **Ch2 / Ch10（API & Agent 安全）**：通过 `dive_llms.api_client` 自动读取 `~/.env` 的 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`。
  - **Ch1 / Ch3**：保留原版轻量模型 `bert-base-uncased` / `gpt2`。
  - **Ch11（RLHF PPO）**：因 `trl==0.9.4` 不兼容 `transformers 5.x`，需按需建立独立薄环境 `.venv-rlhf`（复用 `ml-cu13` 的 `torch`，仅覆盖 `transformers==4.51.3 trl==0.9.4`）。

## 4. 新增适配脚本示例

```bash
# 查看模型预设与本机缓存状态
.venv/bin/python -m dive_llms models

# Ch4 数学推理蒸馏（干跑检查参数与显存预设）
.venv/bin/python -m dive_llms math-sft --preset qwen3-0.6b-base --dry-run

# Ch7 大模型文本隐写（支持 Qwen3-0.6B，离线演示可用 --offline-demo）
.venv/bin/python -m dive_llms stega --offline-demo
.venv/bin/python -m dive_llms stega --preset qwen3-0.6b --bits 1011001010110010 --method huffman
```

## 5. WSL 内存防 OOM 提示

当前 WSL 主机内存约 **9.7 GiB**。加载模型务必保持 `low_cpu_mem_usage=True` + `bfloat16`，且切换不同章节 Notebook 时请先 **Shutdown Kernel** 释放内存和显存；若宿主机物理内存 ≥ 32 GB，建议在 Windows `%USERPROFILE%\.wslconfig` 中调高 `memory=16GB`。
