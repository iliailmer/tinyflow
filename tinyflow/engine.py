"""
Fast compiled @TinyJit inference engine for Flow Language Models (FLM) and Flow Map Language
Models (FMLM).

Compiles a single reusable static-shape denoising kernel that supports arbitrary step counts
(1-NFE through 100-NFE), temperatures, DER/uniform schedules, clean prompt conditioning (chat
models), and bidirectional infilling without recompilation.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import Context
from tinygrad.nn.state import load_state_dict, safe_load
from tinygrad.tensor import Tensor as T

from tinyflow.language import (
    BaseTokenizer,
    BPETokenizer,
    TextDiT,
    der_time_grid,
    load_tokenizer,
)
from tinyflow.solver import uniform_time_grid


@dataclass
class GenerationResult:
    """Result of one generated block or full streamed response."""

    text: str
    token_ids: np.ndarray
    num_new_tokens: int
    nfe: int
    elapsed_ms: float
    hit_eos: bool

    @property
    def tokens_per_sec(self) -> float:
        return self.num_new_tokens / max(self.elapsed_ms / 1000.0, 1e-6)


def infer_text_dit_spec(
    weights: dict[str, T], *, num_heads: int | None = None
) -> dict[str, int | bool]:
    """Infer TextDiT architecture dimensions directly from a safetensors state dict."""
    hidden_dim, vocab_size = (int(d) for d in weights["in_proj.weight"].shape)
    seq_len = int(weights["pos_embed"].shape[1])
    time_embed_dim = int(weights["time_mlp.0.weight"].shape[1])
    mlp_dim = int(weights["blocks.0.mlp.w1.weight"].shape[0])
    block_indices = [
        int(k.split(".")[1])
        for k in weights
        if k.startswith("blocks.") and k.endswith(".wq.weight")
    ]
    depth = max(block_indices) + 1
    if "blocks.0.q_norm.weight" in weights:
        head_dim = int(weights["blocks.0.q_norm.weight"].shape[0])
        qk_norm = True
        inferred_heads = hidden_dim // head_dim
        if num_heads is not None and num_heads != inferred_heads:
            raise ValueError(
                f"Provided num_heads={num_heads} disagrees with q_norm head_dim={head_dim} "
                f"(expected {inferred_heads})"
            )
        resolved_heads = inferred_heads
    else:
        qk_norm = False
        if num_heads is None:
            raise ValueError(
                "Cannot infer num_heads from checkpoint when qk_norm=False; pass num_heads=..."
            )
        resolved_heads = num_heads
    two_time = "step_mlp.0.weight" in weights
    return {
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "depth": depth,
        "num_heads": resolved_heads,
        "mlp_dim": mlp_dim,
        "time_embed_dim": time_embed_dim,
        "qk_norm": qk_norm,
        "two_time": two_time,
    }


def _resolve_vocab_path(model_path: str, vocab_path: str | None = None) -> str:
    if vocab_path is not None:
        return vocab_path
    stem, _ = os.path.splitext(model_path)
    candidates = [f"{stem}_vocab.json"]
    # Handle checkpoint suffixes like _ep025 or _raw -> base_vocab.json
    for marker in ("_raw", "_ep"):
        if marker in stem:
            base = stem.rsplit(marker, 1)[0]
            candidates.append(f"{base}_vocab.json")
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Vocab file not found for {model_path} (tried {candidates}; pass vocab_path=...)"
    )


class FlowTextEngine:
    """
    Compiled @TinyJit blockwise inference engine for TextDiT FLM and FMLM checkpoints.

    All scalar schedule controls (s, d, t_next, ratio, inv_temp, is_final) are passed as
    realized tensors so one compiled kernel handles any NFE, temperature, or prompt mask.
    """

    def __init__(
        self,
        model: TextDiT,
        tokenizer: BaseTokenizer,
        *,
        clean_prompt: bool | None = None,
        use_jit: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.seq_len = model.seq_len
        self.vocab_size = model.vocab_size
        self.two_time = bool(getattr(model, "two_time", False))
        self.use_jit = use_jit

        self.pad_id: int | None = None
        self.user_id: int | None = None
        self.asst_id: int | None = None
        self.eos_id: int | None = None
        if isinstance(tokenizer, BPETokenizer):
            self.pad_id = tokenizer.special_token_id("<|pad|>")
            self.user_id = tokenizer.special_token_id("<|user|>")
            self.asst_id = tokenizer.special_token_id("<|assistant|>")
            self.eos_id = tokenizer.special_token_id("<|eos|>")

        self.is_chat_model = self.user_id is not None and self.asst_id is not None
        self.clean_prompt = self.is_chat_model if clean_prompt is None else clean_prompt
        self._jit_step = TinyJit(self._step_fn)

    @classmethod
    def from_checkpoint(
        cls,
        model_path: str,
        vocab_path: str | None = None,
        *,
        num_heads: int | None = None,
        clean_prompt: bool | None = None,
        use_jit: bool = True,
    ) -> FlowTextEngine:
        """Auto-detect architecture and tokenizer from checkpoint files and build an engine."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        resolved_vocab = _resolve_vocab_path(model_path, vocab_path)
        tokenizer = load_tokenizer(resolved_vocab)
        weights = safe_load(model_path)
        spec = infer_text_dit_spec(weights, num_heads=num_heads)
        model = TextDiT(
            vocab_size=int(spec["vocab_size"]),
            seq_len=int(spec["seq_len"]),
            hidden_dim=int(spec["hidden_dim"]),
            depth=int(spec["depth"]),
            num_heads=int(spec["num_heads"]),
            mlp_dim=int(spec["mlp_dim"]),
            time_embed_dim=int(spec["time_embed_dim"]),
            dropout=0.0,
            qk_norm=bool(spec["qk_norm"]),
            zero_init=True,
            two_time=bool(spec["two_time"]),
        )
        load_state_dict(model, weights, strict=True, verbose=False)
        return cls(model, tokenizer, clean_prompt=clean_prompt, use_jit=use_jit)

    def _step_fn(
        self,
        x: T,
        x_0: T,
        e_prompt: T,
        p_mask: T,
        s_t: T,
        d_t: T,
        t_next: T,
        ratio: T,
        inv_temp: T,
        is_final: T,
    ) -> tuple[T, T]:
        with Context(TRAINING=0):
            logits = self.model(x, s_t, d=d_t) if self.two_time else self.model(x, s_t)
            probs = (logits * inv_temp).softmax(axis=-1)
            x_lin = (1.0 - ratio) * x + ratio * probs
            x_next = is_final * probs + (1.0 - is_final) * x_lin
            if self.clean_prompt:
                x_next = p_mask.where(e_prompt, x_next)
            else:
                x_clamped = (1.0 - t_next) * x_0 + t_next * e_prompt
                x_next = p_mask.where(x_clamped, x_next)
            return x_next.contiguous(), probs.contiguous()

    def _decode_clean(self, ids: np.ndarray | list[int]) -> tuple[str, bool]:
        """Decode token IDs, stopping at <|eos|>/<|pad|>/<|endoftext|>."""
        stop_ids = {i for i in (self.eos_id, self.pad_id) if i is not None}
        kept: list[int] = []
        hit_eos = False
        for raw_id in ids:
            tok_id = int(raw_id)
            if tok_id in stop_ids:
                hit_eos = True
                break
            kept.append(tok_id)
        if isinstance(self.tokenizer, BPETokenizer):
            text = self.tokenizer.decode(kept, skip_special_tokens=True)
        else:
            text = self.tokenizer.decode(kept)
        if "<|endoftext|>" in text:
            text = text.split("<|endoftext|>", 1)[0]
            hit_eos = True
        return text, hit_eos

    def generate_block(
        self,
        prefix_ids: list[int] | np.ndarray | None = None,
        *,
        suffix_ids: list[int] | np.ndarray | None = None,
        num_steps: int | None = None,
        temperature: float | None = None,
        time_schedule: str = "der",
        seed: int | None = None,
        on_step: Callable[[int, int, float, str, float], None] | None = None,
    ) -> GenerationResult:
        """
        Denoise one fixed-length block of self.seq_len tokens with optional prefix/suffix clamping.

        If on_step is provided, invokes on_step(step_idx, total_steps, t_next, reply_text, avg_conf)
        after each forward pass so callers can display live in-place crystallization.
        """
        steps = num_steps if num_steps is not None else (4 if self.two_time else 50)
        temp = temperature if temperature is not None else (0.8 if self.two_time else 0.55)
        if steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {steps}")
        if temp <= 0:
            raise ValueError(f"temperature must be positive, got {temp}")

        if time_schedule == "der":
            t_grid = der_time_grid(steps, self.vocab_size)
        elif time_schedule == "uniform":
            t_grid = uniform_time_grid(steps)
        else:
            raise ValueError(
                f"Unknown time_schedule {time_schedule!r} (expected 'der' or 'uniform')"
            )

        p_ids = np.zeros((1, self.seq_len), dtype=np.int32)
        p_mask_np = np.zeros((1, self.seq_len, 1), dtype=bool)
        prefix_len = 0
        suffix_len = 0
        if prefix_ids is not None and len(prefix_ids) > 0:
            p_arr = np.asarray(prefix_ids, dtype=np.int32)[: self.seq_len - 1]
            prefix_len = len(p_arr)
            p_ids[0, :prefix_len] = p_arr
            p_mask_np[0, :prefix_len, 0] = True
        if suffix_ids is not None and len(suffix_ids) > 0:
            s_arr = np.asarray(suffix_ids, dtype=np.int32)[: max(0, self.seq_len - prefix_len - 1)]
            suffix_len = len(s_arr)
            if suffix_len > 0:
                p_ids[0, self.seq_len - suffix_len :] = s_arr
                p_mask_np[0, self.seq_len - suffix_len :, 0] = True

        rng = np.random.default_rng(seed)
        x_0_np = rng.standard_normal((1, self.seq_len, self.vocab_size), dtype=np.float32)
        e_prompt = T(p_ids).one_hot(self.vocab_size).cast("float32").realize()
        p_mask = T(p_mask_np).realize()
        x_0 = T(x_0_np).realize()
        x = p_mask.where(e_prompt, x_0).realize() if self.clean_prompt else x_0.clone().realize()
        inv_temp = T(np.array([[[1.0 / temp]]], dtype=np.float32)).realize()

        step_runner = self._jit_step if self.use_jit else self._step_fn
        t_start = time.perf_counter()
        probs_out: T | None = None

        for step_idx, (s_val, t_val) in enumerate(zip(t_grid[:-1], t_grid[1:], strict=True), 1):
            d_val = (t_val - s_val) if self.two_time else 0.0
            final_flag = 1.0 if t_val >= 1.0 - 1e-6 else 0.0
            ratio_val = 1.0 if final_flag > 0.5 else (t_val - s_val) / max(1.0 - s_val, 1e-5)

            s_t = T(np.array([[s_val]], dtype=np.float32)).realize()
            d_t = T(np.array([[d_val]], dtype=np.float32)).realize()
            t_next = T(np.array([[[t_val]]], dtype=np.float32)).realize()
            ratio = T(np.array([[[ratio_val]]], dtype=np.float32)).realize()
            is_final = T(np.array([[[final_flag]]], dtype=np.float32)).realize()

            x_next, probs = step_runner(
                x, x_0, e_prompt, p_mask, s_t, d_t, t_next, ratio, inv_temp, is_final
            )
            # Clone JIT outputs so the next step never aliases the cached buffer
            x = x_next.clone().realize()
            probs_out = probs.clone()

            if on_step is not None:
                p_np = probs_out.numpy()[0]
                pred_ids = p_np.argmax(axis=-1).astype(np.int32)
                end_pos = self.seq_len - suffix_len if suffix_len > 0 else self.seq_len
                gen_slice = pred_ids[prefix_len:end_pos]
                avg_conf = (
                    float(p_np[prefix_len:end_pos].max(axis=-1).mean()) if len(gen_slice) else 1.0
                )
                preview_text, _ = self._decode_clean(gen_slice)
                on_step(step_idx, steps, t_val, preview_text, avg_conf)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        final_ids = x.argmax(axis=-1).numpy()[0].astype(np.int32)
        if suffix_len > 0:
            gen_ids = final_ids[prefix_len : self.seq_len - suffix_len]
        else:
            gen_ids = final_ids[prefix_len:]
        text, hit_eos = self._decode_clean(gen_ids)
        return GenerationResult(
            text=text,
            token_ids=gen_ids,
            num_new_tokens=len(gen_ids),
            nfe=steps,
            elapsed_ms=elapsed_ms,
            hit_eos=hit_eos,
        )

    def format_prompt(self, user_prompt: str, *, chat_format: bool | None = None) -> list[int]:
        """Encode a user prompt, wrapping with <|user|>...<|assistant|> for chat checkpoints."""
        use_chat = self.is_chat_model if chat_format is None else chat_format
        if use_chat and self.user_id is not None and self.asst_id is not None:
            p_ids = self.tokenizer.encode(user_prompt).tolist()
            return [self.user_id, *p_ids, self.asst_id]
        return self.tokenizer.encode(user_prompt).tolist()

    def generate_stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        num_steps: int | None = None,
        temperature: float | None = None,
        time_schedule: str = "der",
        chat_format: bool | None = None,
        seed: int | None = None,
        on_step: Callable[[int, int, float, str, float], None] | None = None,
    ) -> Iterator[GenerationResult]:
        """
        Blockwise streaming generator supporting responses longer than self.seq_len.

        Yields one GenerationResult per denoised block, sliding the context tail forward
        until <|eos|> is reached or max_new_tokens have been generated.
        """
        context_ids = self.format_prompt(prompt, chat_format=chat_format)
        max_prefix = max(8, self.seq_len // 2)
        if len(context_ids) > max_prefix:
            context_ids = context_ids[-max_prefix:]

        target_tokens = (
            self.seq_len - len(context_ids) if max_new_tokens is None else max(0, max_new_tokens)
        )
        generated = 0
        block_idx = 0

        while generated < target_tokens:
            block_seed = None if seed is None else seed + block_idx * 997
            res = self.generate_block(
                prefix_ids=context_ids,
                num_steps=num_steps,
                temperature=temperature,
                time_schedule=time_schedule,
                seed=block_seed,
                on_step=on_step,
            )
            remaining = target_tokens - generated
            if len(res.token_ids) > remaining:
                trimmed_ids = res.token_ids[:remaining]
                trimmed_text, hit_eos = self._decode_clean(trimmed_ids)
                res = GenerationResult(
                    text=trimmed_text,
                    token_ids=trimmed_ids,
                    num_new_tokens=len(trimmed_ids),
                    nfe=res.nfe,
                    elapsed_ms=res.elapsed_ms,
                    hit_eos=hit_eos,
                )
            yield res
            generated += res.num_new_tokens
            block_idx += 1
            if res.hit_eos or res.num_new_tokens == 0:
                break
            # Slide context window forward using the tail of the generated tokens
            context_ids = (context_ids + res.token_ids.tolist())[-max_prefix:]

    def benchmark(self, *, num_steps: int | None = None, runs: int = 10) -> dict[str, float]:
        """Warm up @TinyJit and measure steady-state block latency and tokens/sec."""
        steps = num_steps if num_steps is not None else (4 if self.two_time else 50)
        # Warmup JIT capture (2 blocks)
        for i in range(2):
            self.generate_block(num_steps=steps, seed=i)
        times_ms: list[float] = []
        for i in range(runs):
            res = self.generate_block(num_steps=steps, seed=100 + i)
            times_ms.append(res.elapsed_ms)
        med_ms = float(np.median(times_ms))
        return {
            "nfe": float(steps),
            "seq_len": float(self.seq_len),
            "ms_per_block": round(med_ms, 2),
            "ms_per_step": round(med_ms / steps, 2),
            "tokens_per_sec": round(self.seq_len / max(med_ms / 1000.0, 1e-6), 1),
        }
