"""
Interactive CLI & compiled @TinyJit chat / inference engine for Tinyflow FLM and FMLM models.

Auto-detects model architecture, two-time flow-map support, tokenizer, and chat mode directly
from the checkpoint + *_vocab.json file.

Usage:
    # Interactive chat / story generation (auto-detects 4-NFE FMLM vs 50-NFE FLM)
    uv run scripts/chat.py --model weights/fmlm10_tinystories_bpe1024_text_dit_s.safetensors

    # One-shot prompt or throughput benchmark
    uv run scripts/chat.py --model weights/fmlm10_tinystories_bpe1024_text_dit_s.safetensors --prompt "Once upon a time"
    uv run scripts/chat.py --model weights/fmlm10_tinystories_bpe1024_text_dit_s.safetensors --bench
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import sys

# Enforce BEAM=0 before importing tinygrad (AGENTS.md: sampling & numerical safety)
os.environ.setdefault("BEAM", "0")

from loguru import logger

from tinyflow.engine import FlowTextEngine

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

DEFAULT_CHECKPOINTS = [
    "weights/chat_fmlm_tinystories_instruct_text_dit_s.safetensors",
    "weights/chat_flm_tinystories_instruct_text_dit_s.safetensors",
    "weights/fmlm10_tinystories_bpe1024_text_dit_s.safetensors",
    "weights/flm25_tinystories_bpe1024_text_dit_s.safetensors",
]


def _pick_default_model() -> str:
    for path in DEFAULT_CHECKPOINTS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "No trained TextDiT checkpoint found in weights/. Pass --model path/to/model.safetensors"
    )


def _visual_rows(text: str) -> int:
    """Count exact terminal rows occupied by text, accounting for soft line wrapping."""
    cols = max(20, shutil.get_terminal_size(fallback=(80, 24)).columns)
    plain = _ANSI_RE.sub("", text)
    # Trailing newline moves to the next line without adding a wrapped row after it
    lines = plain.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return sum(max(1, math.ceil(len(line) / cols)) for line in lines)


def _clear_lines(num_lines: int) -> None:
    if num_lines <= 0:
        return
    sys.stdout.write(f"\x1b[{num_lines}F\x1b[J")
    sys.stdout.flush()


def _run_prompt(
    engine: FlowTextEngine,
    prompt: str,
    *,
    num_steps: int,
    temperature: float,
    max_new_tokens: int | None,
    time_schedule: str,
    animate: bool,
    seed: int | None,
) -> None:
    total_tokens = 0
    total_ms = 0.0
    total_nfe = 0
    committed = ""
    prev_lines = 0

    def _on_step(step_idx: int, total_steps: int, t_val: float, preview: str, conf: float) -> None:
        nonlocal prev_lines
        if not animate:
            return
        _clear_lines(prev_lines)
        bar = f"\x1b[2m[step {step_idx}/{total_steps} | t={t_val:.2f} | conf={conf * 100:4.0f}%]\x1b[0m"
        display = f"{committed}\x1b[36m{preview}\x1b[0m\n{bar}\n"
        sys.stdout.write(display)
        sys.stdout.flush()
        prev_lines = _visual_rows(display)

    for block in engine.generate_stream(
        prompt,
        max_new_tokens=max_new_tokens,
        num_steps=num_steps,
        temperature=temperature,
        time_schedule=time_schedule,
        seed=seed,
        on_step=_on_step if animate else None,
    ):
        committed += block.text
        total_tokens += block.num_new_tokens
        total_ms += block.elapsed_ms
        total_nfe += block.nfe

    if animate:
        _clear_lines(prev_lines)
    tok_s = total_tokens / max(total_ms / 1000.0, 1e-6)
    print(committed)
    print(
        f"\x1b[2m[{total_nfe} NFE · {total_tokens} tok · {total_ms:.1f} ms · "
        f"{tok_s:.0f} tok/s · T={temperature:.2f} · {time_schedule}]\x1b[0m\n"
    )


def _run_infill(
    engine: FlowTextEngine,
    prefix: str,
    suffix: str,
    *,
    num_steps: int,
    temperature: float,
    time_schedule: str,
    seed: int | None,
) -> None:
    p_ids = engine.tokenizer.encode(prefix).tolist()
    s_ids = engine.tokenizer.encode(suffix).tolist()
    res = engine.generate_block(
        prefix_ids=p_ids,
        suffix_ids=s_ids,
        num_steps=num_steps,
        temperature=temperature,
        time_schedule=time_schedule,
        seed=seed,
    )
    print(f"\x1b[33m{prefix}\x1b[0m{res.text}\x1b[33m{suffix}\x1b[0m")
    print(
        f"\x1b[2m[infill · {res.nfe} NFE · {res.num_new_tokens} tok · "
        f"{res.elapsed_ms:.1f} ms · {res.tokens_per_sec:.0f} tok/s]\x1b[0m\n"
    )


@logger.catch(reraise=True)
def main() -> None:
    parser = argparse.ArgumentParser(description="Tinyflow Flow Language Model Chat & Engine")
    parser.add_argument("--model", type=str, default=None, help="Path to TextDiT .safetensors")
    parser.add_argument("--vocab", type=str, default=None, help="Optional *_vocab.json path")
    parser.add_argument(
        "--num-heads",
        type=int,
        default=None,
        help="Attention heads (required only for checkpoints with qk_norm=false)",
    )
    parser.add_argument(
        "--nfe", type=int, default=None, help="Denoising steps (default: 4 FMLM / 50 FLM)"
    )
    parser.add_argument("--temp", type=float, default=None, help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=None, help="Max new tokens to generate")
    parser.add_argument("--schedule", choices=["der", "uniform"], default="der")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prompt", type=str, default=None, help="Run a single prompt and exit")
    parser.add_argument(
        "--bench", action="store_true", help="Benchmark compiled @TinyJit throughput"
    )
    parser.add_argument(
        "--no-animate", action="store_true", help="Disable step crystallization animation"
    )
    parser.add_argument("--no-jit", action="store_true", help="Disable @TinyJit compilation")
    args = parser.parse_args()

    model_path = args.model or _pick_default_model()
    print(f"Loading {model_path} (BEAM={os.environ.get('BEAM')})...")
    engine = FlowTextEngine.from_checkpoint(
        model_path, args.vocab, num_heads=args.num_heads, use_jit=not args.no_jit
    )

    num_steps = args.nfe if args.nfe is not None else (4 if engine.two_time else 50)
    temperature = args.temp if args.temp is not None else (0.8 if engine.two_time else 0.55)
    max_tokens = args.max_tokens
    schedule = args.schedule
    animate = not args.no_animate and sys.stdout.isatty()

    mode = (
        "Chat FMLM"
        if (engine.is_chat_model and engine.two_time)
        else ("Chat FLM" if engine.is_chat_model else ("FMLM" if engine.two_time else "FLM"))
    )
    print(
        f"Ready: {mode} | seq_len={engine.seq_len} | vocab={engine.vocab_size} | "
        f"nfe={num_steps} | T={temperature:.2f} | jit={engine.use_jit}"
    )

    if args.bench:
        stats = engine.benchmark(num_steps=num_steps, runs=15)
        print(
            f"Benchmark ({int(stats['nfe'])}-NFE, L={int(stats['seq_len'])}): "
            f"{stats['ms_per_block']:.2f} ms/block ({stats['ms_per_step']:.2f} ms/step) -> "
            f"{stats['tokens_per_sec']:.0f} tok/s"
        )
        return

    if args.prompt is not None:
        # Warm up JIT once for accurate timing when desired
        _run_prompt(
            engine,
            args.prompt,
            num_steps=num_steps,
            temperature=temperature,
            max_new_tokens=max_tokens,
            time_schedule=schedule,
            animate=animate,
            seed=args.seed,
        )
        return

    print(
        "Commands: /nfe N | /temp T | /max N | /infill prefix | suffix | /bench | /animate | /quit\n"
    )
    while True:
        try:
            line = input("\x1b[1;32mYou>\x1b[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line.startswith("/nfe "):
            num_steps = max(1, int(line.split()[1]))
            print(f"nfe={num_steps}\n")
            continue
        if line.startswith("/temp "):
            temperature = float(line.split()[1])
            print(f"temperature={temperature:.2f}\n")
            continue
        if line.startswith("/max "):
            max_tokens = max(1, int(line.split()[1]))
            print(f"max_new_tokens={max_tokens}\n")
            continue
        if line == "/animate":
            animate = not animate
            print(f"animate={animate}\n")
            continue
        if line == "/bench":
            stats = engine.benchmark(num_steps=num_steps, runs=15)
            print(
                f"Benchmark ({int(stats['nfe'])}-NFE, L={int(stats['seq_len'])}): "
                f"{stats['ms_per_block']:.2f} ms/block ({stats['ms_per_step']:.2f} ms/step) -> "
                f"{stats['tokens_per_sec']:.0f} tok/s\n"
            )
            continue
        if line.startswith("/infill "):
            body = line[len("/infill ") :]
            if "|" not in body:
                print("Usage: /infill <prefix> | <suffix>\n")
                continue
            pre, suf = (part.strip() for part in body.split("|", 1))
            _run_infill(
                engine,
                pre + " ",
                " " + suf,
                num_steps=num_steps,
                temperature=temperature,
                time_schedule=schedule,
                seed=args.seed,
            )
            continue

        _run_prompt(
            engine,
            line,
            num_steps=num_steps,
            temperature=temperature,
            max_new_tokens=max_tokens,
            time_schedule=schedule,
            animate=animate,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
