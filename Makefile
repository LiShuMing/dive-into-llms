.PHONY: help venv kernel doctor audit fmt lint typecheck test check lab download-qwen3 download-qwen3-base smoke-qwen3

VENV_PY := .venv/bin/python
ML_BASE_PY := $(HOME)/.venvs/ml-cu13/bin/python
ML_BASE_SITE := $(HOME)/.venvs/ml-cu13/lib/python3.12/site-packages
NORMA_CLI ?= $(HOME)/work/norma/tools/norma_cli.py

help:
	@echo "Dive into LLMs (Norma + ml-cu13 + Qwen3-0.6B) targets:"
	@echo "  make venv                Create/refresh thin .venv overlaying ~/.venvs/ml-cu13"
	@echo "  make kernel              Register Jupyter kernel 'dive-into-llms-cu13'"
	@echo "  make doctor              Check GPU, RAM, Python stack, local models, and Norma tools"
	@echo "  make download-qwen3      Download Qwen/Qwen3-0.6B to local HuggingFace cache"
	@echo "  make download-qwen3-base Download Qwen/Qwen3-0.6B-Base for Ch4 distillation"
	@echo "  make smoke-qwen3         Run minimal GPU generation smoke test with Qwen3-0.6B"
	@echo "  make lab                 Start JupyterLab on port 8888 (no browser)"
	@echo "  make fmt                 Format Python sources with ruff"
	@echo "  make lint                Run ruff lint + format check"
	@echo "  make typecheck           Run mypy --strict on src/ and tests/"
	@echo "  make test                Run offline deterministic pytest suite"
	@echo "  make audit               Run Norma standards audit"
	@echo "  make check               Run full gate (lint + typecheck + test + audit)"

venv:
	uv venv .venv --python $(ML_BASE_PY)
	printf "%s\n" "$(ML_BASE_SITE)" > .venv/lib/python3.12/site-packages/_shared_ml.pth
	uv pip install --python $(VENV_PY) \
		"ruff>=0.17.0" "mypy>=1.13" "pytest>=8.3" \
		ipykernel jupyterlab python-dotenv \
		pandas matplotlib scipy pyarrow dill xxhash multiprocess \
		antlr4-python3-runtime==4.11.0
	uv pip install --python $(VENV_PY) --no-deps accelerate peft "datasets>=4.0,<5"
	uv pip install --python $(VENV_PY) --no-deps -e .

kernel:
	$(VENV_PY) -m ipykernel install --user \
		--name dive-into-llms-cu13 \
		--display-name "Dive into LLMs (ml-cu13 / Qwen3)"

doctor:
	$(VENV_PY) -m dive_llms doctor

download-qwen3:
	$(VENV_PY) -m dive_llms download-model --preset qwen3-0.6b

download-qwen3-base:
	$(VENV_PY) -m dive_llms download-model --preset qwen3-0.6b-base

smoke-qwen3:
	$(VENV_PY) -m dive_llms smoke-qwen3

lab:
	.venv/bin/jupyter lab --no-browser --port 8888

fmt:
	.venv/bin/ruff format src tests

lint:
	.venv/bin/ruff check src tests
	.venv/bin/ruff format --check src tests

typecheck:
	.venv/bin/mypy src tests

test:
	.venv/bin/pytest -v

audit:
	python3 $(NORMA_CLI) audit --target . --langs python

check: lint typecheck test audit
