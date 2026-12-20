"""Command-line entry point for the Dive into LLMs local lab harness."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dive_llms.ch4_math_sft import resolve_math_sft_spec
from dive_llms.ch7_stega import run_model_stega, run_offline_stega_demo
from dive_llms.runtime import (
    MODEL_PRESETS,
    RuntimeConfigError,
    resolve_api_settings,
    resolve_runtime_spec,
)


def collect_doctor_report() -> dict[str, Any]:
    """Collect hardware, Python stack, model cache, and API readiness diagnostics."""
    packages: dict[str, str] = {}
    for pkg in ("torch", "transformers", "accelerate", "peft", "datasets", "vllm", "openai"):
        try:
            mod = importlib.import_module(pkg)
            packages[pkg] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            packages[pkg] = "NOT_INSTALLED"

    cuda_info: dict[str, Any] = {"available": False}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cuda_info = {
                "available": True,
                "cuda_version": torch.version.cuda,
                "device_name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
            }
    except ImportError:
        pass

    ram_gb = _read_meminfo_gb()
    api_status: dict[str, Any]
    try:
        settings = resolve_api_settings()
        api_status = {"configured": True, **settings.redacted_summary()}
    except RuntimeConfigError as exc:
        api_status = {"configured": False, "reason": str(exc)}

    models_status = {
        key: {
            "source": preset.resolve_source(),
            "task": preset.task,
            "cached_locally": preset.is_cached_locally(),
            "chapters": list(preset.chapters),
        }
        for key, preset in MODEL_PRESETS.items()
    }

    return {
        "python": sys.version.split()[0],
        "cuda": cuda_info,
        "host_ram_gb": round(ram_gb, 2) if ram_gb is not None else None,
        "ram_warning": (
            "WSL host RAM < 12 GiB: use low_cpu_mem_usage=True, bfloat16, and <=3B models."
            if ram_gb is not None and ram_gb < 12.0
            else None
        ),
        "packages": packages,
        "api": api_status,
        "models": models_status,
    }


def _read_meminfo_gb() -> float | None:
    """Return total host RAM in GiB from /proc/meminfo when available."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) / (1024.0 * 1024.0)
    return None


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print(f"Python       : {report['python']}")
    cuda = report["cuda"]
    if cuda.get("available"):
        print(
            f"GPU / CUDA   : {cuda['device_name']} ({cuda['vram_gb']} GB VRAM, "
            f"CUDA {cuda['cuda_version']})"
        )
    else:
        print("GPU / CUDA   : UNAVAILABLE")
    print(f"Host RAM     : {report['host_ram_gb']} GiB")
    if report["ram_warning"]:
        print(f"RAM Notice   : {report['ram_warning']}")

    print("ML Packages  :")
    for pkg, ver in report["packages"].items():
        print(f"  - {pkg:<14} {ver}")

    api = report["api"]
    if api.get("configured"):
        print(f"API (~/.env) : ready (model={api['model']}, base_url={api['base_url']})")
    else:
        print(f"API (~/.env) : not configured ({api.get('reason')})")

    print("Model Cache  :")
    for key, info in report["models"].items():
        mark = "CACHED" if info["cached_locally"] else "remote"
        print(f"  - {key:<18} [{mark:<6}] {info['source']} ({', '.join(info['chapters'])})")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    rows = [
        {
            "key": preset.key,
            "repo_id": preset.repo_id,
            "source": preset.resolve_source(),
            "task": preset.task,
            "approx_bf16_gb": preset.approx_bf16_gb,
            "cached_locally": preset.is_cached_locally(),
            "chapters": list(preset.chapters),
            "notes": preset.notes,
        }
        for preset in MODEL_PRESETS.values()
    ]
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    for row in rows:
        status = "CACHED" if row["cached_locally"] else "remote"
        print(
            f"{row['key']:<18} [{status:<6}] ~{row['approx_bf16_gb']:.1f}GB  "
            f"{row['repo_id']}  -> {row['notes']}"
        )
    return 0


def _cmd_download_model(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    spec = resolve_runtime_spec(
        preset_or_model=args.preset,
        task=args.task,
        cuda_available=False,
    )
    print(f"Downloading HuggingFace repository: {spec.model_id}")
    local_dir = snapshot_download(repo_id=spec.model_id)
    print(f"Cached at: {local_dir}")
    return 0


def _cmd_smoke_qwen3(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = resolve_runtime_spec(preset_or_model=args.preset, task="causal_lm")
    dtype = getattr(torch, spec.dtype)
    print(f"Loading {spec.model_id} on {spec.device} ({spec.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(spec.model_id)
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id,
        dtype=dtype,
        low_cpu_mem_usage=spec.low_cpu_mem_usage,
    ).to(spec.device)
    model.eval()

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=args.thinking,
    )
    inputs = tokenizer([text], return_tensors="pt").to(spec.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
    prompt_len = int(inputs["input_ids"].shape[1])
    reply = tokenizer.decode(output_ids[0][prompt_len:], skip_special_tokens=True)
    peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if spec.device.startswith("cuda")
        else 0.0
    )
    print("=== Response ===")
    print(reply.strip())
    print(f"=== Peak CUDA Allocated: {peak_mb} MiB ===")
    return 0


def _cmd_math_sft(args: argparse.Namespace) -> int:
    spec = resolve_math_sft_spec(
        preset_or_model=args.preset,
        max_samples=args.max_samples,
        max_seq_len=args.max_seq_len,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        use_lora=args.lora,
    )
    payload = asdict(spec)
    payload["output_dir"] = str(spec.output_dir)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "spec": payload}, indent=2, ensure_ascii=False))
        return 0
    print(
        "Validated Ch4 SFT spec (pass --dry-run to inspect JSON). "
        "Use documents/chapter4/sft_math.ipynb or extend this entry point for full training."
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_stega(args: argparse.Namespace) -> int:
    if args.offline_demo:
        result = run_offline_stega_demo(bits=args.bits, method=args.method)
    else:
        spec = resolve_runtime_spec(preset_or_model=args.preset, task="causal_lm")
        result = run_model_stega(
            model_id=spec.model_id,
            prompt=args.prompt,
            bits=args.bits,
            method=args.method,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            device=spec.device,
            dtype_name=spec.dtype,
        )
    print(
        json.dumps(
            {
                "model_id": result.model_id,
                "method": result.method,
                "embedded_bits": result.embedded_bits,
                "recovered_bits": result.recovered_bits,
                "lossless": result.lossless,
                "num_tokens": len(result.generated_token_ids),
                "generated_text": result.generated_text,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if result.lossless else 1


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="dive-llms",
        description="Local RTX 5070 Ti + Qwen3-0.6B + Norma lab CLI for Dive into LLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check hardware, packages, API readiness, and caches.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_models = sub.add_parser("models", help="List recommended model presets and cache status.")
    p_models.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_models.set_defaults(func=_cmd_models)

    p_dl = sub.add_parser("download-model", help="Download a HuggingFace model preset.")
    p_dl.add_argument("--preset", default="qwen3-0.6b", help="Model preset key or HF repo ID.")
    p_dl.add_argument(
        "--task",
        default="causal_lm",
        choices=("causal_lm", "vlm", "encoder_cls"),
        help="Target task type for fail-closed validation.",
    )
    p_dl.set_defaults(func=_cmd_download_model)

    p_smoke = sub.add_parser("smoke-qwen3", help="Run minimal GPU generation smoke test.")
    p_smoke.add_argument("--preset", default="qwen3-0.6b", help="Preset key or HF repo ID.")
    p_smoke.add_argument(
        "--prompt",
        default="Compute 17 * 23 and give the final integer answer.",
        help="Prompt for smoke generation.",
    )
    p_smoke.add_argument("--max-new-tokens", type=int, default=96)
    p_smoke.add_argument("--thinking", action="store_true", help="Enable Qwen3 <think> mode.")
    p_smoke.set_defaults(func=_cmd_smoke_qwen3)

    p_sft = sub.add_parser("math-sft", help="Validate/inspect Ch4 math SFT training spec.")
    p_sft.add_argument("--preset", default="qwen3-0.6b-base")
    p_sft.add_argument("--max-samples", type=int, default=1000)
    p_sft.add_argument("--max-seq-len", type=int, default=2048)
    p_sft.add_argument("--batch-size", type=int, default=1)
    p_sft.add_argument("--grad-accum", type=int, default=8)
    p_sft.add_argument("--lora", action="store_true")
    p_sft.add_argument("--dry-run", action="store_true")
    p_sft.set_defaults(func=_cmd_math_sft)

    p_stega = sub.add_parser("stega", help="Run Ch7 model-agnostic text steganography.")
    p_stega.add_argument("--preset", default="qwen3-0.6b")
    p_stega.add_argument("--prompt", default="In recent years, large language models have")
    p_stega.add_argument("--bits", default="1011001010110010")
    p_stega.add_argument("--method", choices=("huffman", "flc"), default="huffman")
    p_stega.add_argument("--top-k", type=int, default=8)
    p_stega.add_argument("--max-new-tokens", type=int, default=32)
    p_stega.add_argument("--offline-demo", action="store_true")
    p_stega.set_defaults(func=_cmd_stega)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the selected subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
