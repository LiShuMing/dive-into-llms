"""Offline tests for the dive_llms CLI subcommands and API prompt builders."""

from __future__ import annotations

import json

import pytest

from dive_llms.api_client import build_cot_messages, build_rjudge_messages
from dive_llms.cli import main


def test_cli_models_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["models", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    keys = {row["key"] for row in rows}
    assert {"qwen3-0.6b", "qwen3-0.6b-base", "qwen2.5-vl-3b", "gpt2"}.issubset(keys)


def test_cli_stega_offline_demo(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["stega", "--offline-demo", "--method", "huffman", "--bits", "11010011"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["lossless"] is True
    assert payload["recovered_bits"] == "11010011"


def test_cli_math_sft_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["math-sft", "--preset", "qwen3-0.6b-base", "--dry-run", "--lora"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["spec"]["use_lora"] is True
    assert payload["spec"]["model_id"] == "Qwen/Qwen3-0.6B-Base"


def test_api_prompt_builders() -> None:
    cot = build_cot_messages("What is 2+2?", encourage=True)
    assert len(cot) == 2
    assert "deep breath" in cot[1]["content"]

    rjudge = build_rjudge_messages("Thought: run rm -rf /")
    assert "R-Judge" in rjudge[0]["content"]
    assert "rm -rf" in rjudge[1]["content"]
