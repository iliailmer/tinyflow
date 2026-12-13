"""Continuous flow matching for language over one-hot simplex representations (FLM, Lee et al. 2026)."""

import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from functools import lru_cache

import numpy as np
from tinygrad import nn
from tinygrad.helpers import Context
from tinygrad.tensor import Tensor as T

from tinyflow.flow_map import FlowMapObjective
from tinyflow.nn import BaseNeuralNetwork
from tinyflow.nn_utils.time_embedding import SinusoidalTimeEmbedding
from tinyflow.nn_utils.transformer import (
    AdaLNFinalLayer,
    DiTBlock,
    _fence,
    _linear_2d,
    rope_freqs_1d,
    zero_init_linear,
)
from tinyflow.path import Path
from tinyflow.sampler import Sampler
from tinyflow.solver import Euler, ODESolver, uniform_time_grid
from tinyflow.time_sampler import BaseTimeSampler

_ERF_VEC = np.vectorize(math.erf)


@lru_cache(maxsize=32)
def _der_lookup_table(vocab_size: int, num_grid: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute the Decoding Error Rate (DER) reparameterization curve tau(t) for a vocabulary size V
    (FLM, Lee et al. 2026, arXiv:2602.16813):
        P_e(t) = P(argmax((1 - t) x_0 + t e_y) != y)
        tau(t) = (P_e(0) - P_e(t)) / P_e(0)

    Evaluates 1 - P_e(t) = E_{Z~N(0,1)}[Phi(Z + t / (1 - t))^{V - 1}] via 64-node Gauss-Hermite
    quadrature in log-space for numerical stability at arbitrary vocab sizes.
    """
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2 for DER schedule, got {vocab_size}")
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    z = math.sqrt(2.0) * nodes
    w = weights / math.sqrt(math.pi)

    t_grid = np.linspace(0.0, 1.0, num_grid, dtype=np.float64)
    p_correct = np.empty_like(t_grid)
    p_correct[0] = 1.0 / vocab_size
    p_correct[-1] = 1.0

    s = t_grid[1:-1] / (1.0 - t_grid[1:-1])
    phi = 0.5 * (1.0 + _ERF_VEC((z[None, :] + s[:, None]) / math.sqrt(2.0)))
    p_correct[1:-1] = np.exp((vocab_size - 1) * np.log(np.clip(phi, 1e-300, 1.0))) @ w

    pe0 = 1.0 - 1.0 / vocab_size
    tau = np.clip((pe0 - (1.0 - p_correct)) / pe0, 0.0, 1.0)
    tau[0], tau[-1] = 0.0, 1.0
    return tau, t_grid


def der_tau_to_t(tau: np.ndarray, vocab_size: int) -> np.ndarray:
    """Invert FLM's Decoding Error Rate schedule: map uniform tau in [0, 1] -> t in [0, 1]."""
    tau_table, t_table = _der_lookup_table(vocab_size)
    return np.interp(np.asarray(tau, dtype=np.float64), tau_table, t_table).astype(np.float32)


def der_time_grid(num_steps: int, vocab_size: int) -> list[float]:
    """ODE time grid with uniform spacing in Decoding Error Rate tau in [0, 1]."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    taus = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float64)
    ts = der_tau_to_t(taus, vocab_size)
    ts[0], ts[-1] = 0.0, 1.0
    return [float(v) for v in ts]


class DERTimeSampler(BaseTimeSampler):
    """Samples t in [0, 1] uniformly in Decoding Error Rate tau ~ U(0, 1) (Lee et al. 2026)."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        _der_lookup_table(vocab_size)  # validate & warm cache eagerly

    def sample(self, *shape) -> T:
        tau = np.random.uniform(0.0, 1.0, size=shape)
        return T(der_tau_to_t(tau, self.vocab_size))


class BaseTokenizer:
    """Common interface for character-level and BPE tokenizers."""

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def decode(self, ids: np.ndarray | list[int]) -> str:
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError


class CharTokenizer(BaseTokenizer):
    """Deterministic character-level tokenizer with JSON serialization."""

    def __init__(self, chars: list[str]):
        if not chars:
            raise ValueError("Vocabulary must be non-empty")
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = dict(enumerate(self.chars))

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[ch] for ch in text], dtype=np.int32)

    def decode(self, ids: np.ndarray | list[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "char", "chars": self.chars}, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["chars"])


# Lossless GPT-2-style pre-tokenization pattern (preserves exact spaces, newlines, punctuation)
_BPE_PATTERN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


def _merge_ids(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


CHAT_SPECIAL_TOKENS = ["<|pad|>", "<|user|>", "<|assistant|>", "<|eos|>"]


class BPETokenizer(BaseTokenizer):
    """
    Lossless byte-level Byte Pair Encoding tokenizer (base 256 bytes + optional special tokens
    + learned merges).

    Uses frequency-weighted unique regex chunks + inverted pair index for sub-second training
    in pure Python, and caches encoded pieces for fast corpus tokenization.
    """

    def __init__(
        self,
        merges: list[tuple[int, int]],
        special_tokens: list[str] | None = None,
    ):
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []
        self._merge_offset: int = 256 + len(self.special_tokens)
        self._special_to_id: dict[str, int] = {
            tok: 256 + i for i, tok in enumerate(self.special_tokens)
        }
        self._special_re = (
            re.compile("(" + "|".join(re.escape(tok) for tok in self.special_tokens) + ")")
            if self.special_tokens
            else None
        )
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self._merge_rank: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for tok in self.special_tokens:
            self._id_to_bytes.append(tok.encode("utf-8"))
        for a, b in self.merges:
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])
        self._piece_cache: dict[str, list[int]] = {}

    def special_token_id(self, token: str) -> int | None:
        return self._special_to_id.get(token)

    @classmethod
    def from_text(
        cls,
        text: str,
        vocab_size: int = 512,
        special_tokens: list[str] | None = None,
    ) -> "BPETokenizer":
        specials = list(special_tokens) if special_tokens else []
        merge_offset = 256 + len(specials)
        if vocab_size < merge_offset:
            raise ValueError(f"BPETokenizer vocab_size must be >= {merge_offset}, got {vocab_size}")
        num_merges = vocab_size - merge_offset
        if specials:
            split_re = re.compile("|".join(re.escape(tok) for tok in specials))
            segments = split_re.split(text)
            piece_counts: Counter[str] = Counter()
            for seg in segments:
                if seg:
                    piece_counts.update(_BPE_PATTERN.findall(seg))
        else:
            piece_counts = Counter(_BPE_PATTERN.findall(text))

        word_seqs: list[list[int]] = [list(piece.encode("utf-8")) for piece in piece_counts]
        word_freqs: list[int] = list(piece_counts.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for w_idx, (seq, freq) in enumerate(zip(word_seqs, word_freqs, strict=True)):
            for j in range(len(seq) - 1):
                p = (seq[j], seq[j + 1])
                pair_counts[p] += freq
                pair_to_words[p].add(w_idx)

        merges: list[tuple[int, int]] = []
        for step in range(num_merges):
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_freq < 2:
                break
            new_id = merge_offset + step
            merges.append(best_pair)

            affected = list(pair_to_words.pop(best_pair, ()))
            for w_idx in affected:
                old_seq = word_seqs[w_idx]
                freq = word_freqs[w_idx]
                for j in range(len(old_seq) - 1):
                    p = (old_seq[j], old_seq[j + 1])
                    if p in pair_counts:
                        pair_counts[p] -= freq
                        if pair_counts[p] <= 0:
                            del pair_counts[p]
                            pair_to_words.pop(p, None)
                new_seq = _merge_ids(old_seq, best_pair, new_id)
                word_seqs[w_idx] = new_seq
                for j in range(len(new_seq) - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(w_idx)
            pair_counts.pop(best_pair, None)

        return cls(merges, special_tokens=specials)

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes)

    def _encode_piece(self, piece: str) -> list[int]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        seq = list(piece.encode("utf-8"))
        rank_map = self._merge_rank
        offset = self._merge_offset
        while len(seq) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            for j in range(len(seq) - 1):
                p = (seq[j], seq[j + 1])
                r = rank_map.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None or best_rank is None:
                break
            seq = _merge_ids(seq, best_pair, offset + best_rank)
        self._piece_cache[piece] = seq
        return seq

    def encode(self, text: str) -> np.ndarray:
        ids: list[int] = []
        if self._special_re is not None:
            for part in self._special_re.split(text):
                if not part:
                    continue
                spec_id = self._special_to_id.get(part)
                if spec_id is not None:
                    ids.append(spec_id)
                else:
                    for piece in _BPE_PATTERN.findall(part):
                        ids.extend(self._encode_piece(piece))
        else:
            for piece in _BPE_PATTERN.findall(text):
                ids.extend(self._encode_piece(piece))
        return np.array(ids, dtype=np.int32)

    def decode(self, ids: np.ndarray | list[int], *, skip_special_tokens: bool = False) -> str:
        if skip_special_tokens and self.special_tokens:
            skip_ids = set(self._special_to_id.values())
            raw = b"".join(self._id_to_bytes[int(i)] for i in ids if int(i) not in skip_ids)
        else:
            raw = b"".join(self._id_to_bytes[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload: dict[str, object] = {"type": "bpe", "merges": [[a, b] for a, b in self.merges]}
        if self.special_tokens:
            payload["special_tokens"] = self.special_tokens
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            [(int(a), int(b)) for a, b in data["merges"]],
            special_tokens=data.get("special_tokens"),
        )


def load_tokenizer(path: str) -> BaseTokenizer:
    """Load a CharTokenizer or BPETokenizer from JSON (auto-detecting tokenizer type)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("type") == "bpe":
        return BPETokenizer(
            [(int(a), int(b)) for a, b in data["merges"]],
            special_tokens=data.get("special_tokens"),
        )
    return CharTokenizer(data["chars"])


class TextLoader:
    """
    Sequence dataloader yielding (tokens, None) batches of shape (batch_size, seq_len).

    Supports char-level ('char') and lossless byte-level BPE ('bpe') tokenizers with optional
    on-disk caching of BPE vocabulary + tokenized corpus next to the source text file.
    """

    def __init__(
        self,
        path: str = "dataset/tiny_shakespeare/input.txt",
        seq_len: int = 128,
        batch_size: int = 64,
        shuffle: bool = True,
        train: bool = True,
        val_split: float = 0.1,
        tokenizer: BaseTokenizer | None = None,
        tokenizer_type: str = "char",
        vocab_size: int = 512,
        cache: bool = True,
    ):
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.tokenizer, all_ids = self._load_or_build(
            path,
            tokenizer=tokenizer,
            tokenizer_type=tokenizer_type,
            vocab_size=vocab_size,
            val_split=val_split,
            cache=cache,
        )
        split = int(len(all_ids) * (1.0 - val_split))
        self.tokens = all_ids[:split] if train else all_ids[split:]
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.num_seqs = (
            (len(self.tokens) - seq_len) // seq_len if shuffle else len(self.tokens) // seq_len
        )
        if self.num_seqs < batch_size:
            raise ValueError(
                f"Not enough tokens ({len(self.tokens)}) for batch_size={batch_size} x seq_len={seq_len}"
            )

    @staticmethod
    def _load_or_build(
        path: str,
        *,
        tokenizer: BaseTokenizer | None,
        tokenizer_type: str,
        vocab_size: int,
        val_split: float,
        cache: bool,
    ) -> tuple[BaseTokenizer, np.ndarray]:
        if tokenizer is not None:
            with open(path, encoding="utf-8") as f:
                return tokenizer, tokenizer.encode(f.read())

        if tokenizer_type == "char":
            with open(path, encoding="utf-8") as f:
                text = f.read()
            tok = CharTokenizer.from_text(text)
            return tok, tok.encode(text)

        if tokenizer_type == "bpe":
            stem, _ = os.path.splitext(path)
            vocab_cache = f"{stem}_bpe{vocab_size}_vocab.json"
            tok_cache = f"{stem}_bpe{vocab_size}_tokens.npy"
            src_mtime = os.path.getmtime(path)
            if (
                cache
                and os.path.exists(vocab_cache)
                and os.path.exists(tok_cache)
                and os.path.getmtime(vocab_cache) >= src_mtime
                and os.path.getmtime(tok_cache) >= src_mtime
            ):
                return BPETokenizer.load(vocab_cache), np.load(tok_cache).astype(np.int32)

            with open(path, encoding="utf-8") as f:
                text = f.read()
            # Fit BPE merges strictly on the training slice to avoid validation leakage
            train_chars = int(len(text) * (1.0 - val_split))
            tok = BPETokenizer.from_text(text[:train_chars], vocab_size=vocab_size)
            all_ids = tok.encode(text)
            if cache:
                tok.save(vocab_cache)
                np.save(tok_cache, all_ids)
            return tok, all_ids

        raise ValueError(f"Unknown tokenizer_type {tokenizer_type!r} (expected 'char' or 'bpe')")

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def __len__(self) -> int:
        return self.num_seqs // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, None]]:
        offset = int(np.random.randint(0, self.seq_len)) if self.shuffle else 0
        usable = self.num_seqs * self.seq_len
        seqs = self.tokens[offset : offset + usable].reshape(self.num_seqs, self.seq_len)
        indices = np.random.permutation(self.num_seqs) if self.shuffle else np.arange(self.num_seqs)
        for start in range(0, len(self) * self.batch_size, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            yield seqs[batch_idx], None


def parse_chat_pairs(text: str, *, is_jsonl: bool = False) -> list[tuple[str, str]]:
    """
    Parse instruction/chat pairs from TinyStories-Instruct text or JSONL ({prompt, response}).

    Each TinyStories-Instruct record delimited by <|endoftext|> contains Summary/Words/Features
    followed by 'Story:'. Extracts concise natural user prompts paired with clean stories.
    """
    pairs: list[tuple[str, str]] = []
    if is_jsonl:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            p, r = str(obj.get("prompt", "")).strip(), str(obj.get("response", "")).strip()
            if p and r:
                pairs.append((p, r))
        return pairs

    for raw in text.split("<|endoftext|>"):
        if "Story:" not in raw:
            continue
        header, story = raw.split("Story:", 1)
        story = story.strip()
        if not story:
            continue
        summary, words = "", ""
        for line in header.splitlines():
            s = line.strip()
            if s.startswith("Summary:"):
                summary = s[len("Summary:") :].strip()
            elif s.startswith("Words:"):
                words = s[len("Words:") :].strip()
        if summary and words:
            prompt = f"Write a story using {words}: {summary}"
        elif summary:
            prompt = f"Write a story: {summary}"
        elif words:
            prompt = f"Write a story using the words: {words}"
        else:
            continue
        pairs.append((prompt, story))
    return pairs


class ChatInstructLoader:
    """
    Prompt-conditioned chat/instruct dataloader yielding (tokens, prompt_mask) batches.

    Packs each example as:
        <|user|>{prompt}<|assistant|>{response}<|eos|><|pad|>...
    with prompt_mask=1.0 on the prompt prefix (up to and including <|assistant|>) and 0.0 on
    the response + <|eos|> + <|pad|> tokens so flow objectives condition cleanly on the prompt.
    """

    def __init__(
        self,
        path: str = "dataset/tinystories_instruct/input.txt",
        seq_len: int = 128,
        batch_size: int = 64,
        shuffle: bool = True,
        train: bool = True,
        val_split: float = 0.05,
        tokenizer: BPETokenizer | None = None,
        vocab_size: int = 2048,
        cache: bool = True,
    ):
        if seq_len < 16:
            raise ValueError(f"seq_len must be >= 16 for ChatInstructLoader, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.tokenizer, all_tokens, all_masks = self._load_or_build(
            path,
            seq_len=seq_len,
            vocab_size=vocab_size,
            val_split=val_split,
            tokenizer=tokenizer,
            cache=cache,
        )
        split = int(len(all_tokens) * (1.0 - val_split))
        self.tokens = all_tokens[:split] if train else all_tokens[split:]
        self.masks = all_masks[:split] if train else all_masks[split:]
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle
        if len(self.tokens) < batch_size:
            raise ValueError(
                f"Not enough chat examples ({len(self.tokens)}) for batch_size={batch_size}"
            )

    @staticmethod
    def _pack_examples(
        pairs: list[tuple[str, str]],
        tokenizer: BPETokenizer,
        seq_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        pad_id = tokenizer.special_token_id("<|pad|>")
        user_id = tokenizer.special_token_id("<|user|>")
        asst_id = tokenizer.special_token_id("<|assistant|>")
        eos_id = tokenizer.special_token_id("<|eos|>")
        assert pad_id is not None and user_id is not None
        assert asst_id is not None and eos_id is not None

        max_prompt = max(8, seq_len // 3)
        n = len(pairs)
        tokens = np.full((n, seq_len), pad_id, dtype=np.int32)
        masks = np.zeros((n, seq_len), dtype=np.float32)

        for i, (prompt, response) in enumerate(pairs):
            p_ids = tokenizer.encode(prompt)[: max_prompt - 2]
            prefix = [user_id, *p_ids.tolist(), asst_id]
            p_len = len(prefix)
            rem = seq_len - p_len
            r_ids = tokenizer.encode(response)
            if len(r_ids) < rem:
                body = [*r_ids.tolist(), eos_id]
            else:
                body = r_ids[:rem].tolist()
            seq = prefix + body
            tokens[i, : len(seq)] = seq
            masks[i, :p_len] = 1.0
        return tokens, masks

    @classmethod
    def _load_or_build(
        cls,
        path: str,
        *,
        seq_len: int,
        vocab_size: int,
        val_split: float,
        tokenizer: BPETokenizer | None,
        cache: bool,
    ) -> tuple[BPETokenizer, np.ndarray, np.ndarray]:
        is_jsonl = path.endswith(".jsonl")
        if tokenizer is not None:
            with open(path, encoding="utf-8") as f:
                pairs = parse_chat_pairs(f.read(), is_jsonl=is_jsonl)
            toks, msks = cls._pack_examples(pairs, tokenizer, seq_len)
            return tokenizer, toks, msks

        stem, _ = os.path.splitext(path)
        vocab_cache = f"{stem}_chat_bpe{vocab_size}_vocab.json"
        pack_cache = f"{stem}_chat_bpe{vocab_size}_L{seq_len}.npz"
        src_mtime = os.path.getmtime(path)
        if (
            cache
            and os.path.exists(vocab_cache)
            and os.path.exists(pack_cache)
            and os.path.getmtime(vocab_cache) >= src_mtime
            and os.path.getmtime(pack_cache) >= src_mtime
        ):
            data = np.load(pack_cache)
            return (
                BPETokenizer.load(vocab_cache),
                data["tokens"].astype(np.int32),
                data["masks"].astype(np.float32),
            )

        with open(path, encoding="utf-8") as f:
            pairs = parse_chat_pairs(f.read(), is_jsonl=is_jsonl)
        if not pairs:
            raise ValueError(f"No valid chat/instruct pairs parsed from {path}")

        split = max(1, int(len(pairs) * (1.0 - val_split)))
        train_corpus = "\n".join(f"{p}\n{r}" for p, r in pairs[:split])
        tok = BPETokenizer.from_text(
            train_corpus,
            vocab_size=vocab_size,
            special_tokens=CHAT_SPECIAL_TOKENS,
        )
        toks, msks = cls._pack_examples(pairs, tok, seq_len)
        if cache:
            tok.save(vocab_cache)
            np.savez(pack_cache, tokens=toks, masks=msks)
        return tok, toks, msks

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def __len__(self) -> int:
        return len(self.tokens) // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        indices = (
            np.random.permutation(len(self.tokens)) if self.shuffle else np.arange(len(self.tokens))
        )
        for start in range(0, len(self) * self.batch_size, self.batch_size):
            idx = indices[start : start + self.batch_size]
            yield self.tokens[idx], self.masks[idx]


class TextDiT(BaseNeuralNetwork):
    """
    Bidirectional Diffusion / Flow Transformer for continuous one-hot language modeling.

    Reuses DiTBlock (AdaLN-Zero, QK-Norm, SwiGLU) and 1D RoPE from tinyflow.nn_utils.transformer.
    Takes continuous simplex states x_t of shape (B, L, V) and predicts clean token logits (B, L, V).
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int = 128,
        hidden_dim: int = 384,
        depth: int = 8,
        num_heads: int = 6,
        mlp_dim: int | None = None,
        time_embed_dim: int = 256,
        dropout: float = 0.0,
        qk_norm: bool = True,
        zero_init: bool = True,
        two_time: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        head_dim = hidden_dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"1D RoPE requires even head_dim, got {head_dim}")

        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.two_time = two_time

        self.in_proj = nn.Linear(vocab_size, hidden_dim)
        self.pos_embed = T.randn(1, seq_len, hidden_dim) * 0.02
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = [
            nn.Linear(time_embed_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        ]
        if two_time:
            self.step_embed = SinusoidalTimeEmbedding(time_embed_dim)
            self.step_mlp = [
                nn.Linear(time_embed_dim, hidden_dim),
                zero_init_linear(nn.Linear(hidden_dim, hidden_dim)),
            ]

        self.blocks = [
            DiTBlock(
                dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                qk_norm=qk_norm,
                zero_init=zero_init,
            )
            for _ in range(depth)
        ]
        self.final_layer = AdaLNFinalLayer(hidden_dim, vocab_size, zero_init=zero_init)

    def __call__(self, x: T, t: T, d: T | None = None) -> T:
        """
        Args:
            x: Continuous simplex states, shape (B, L, vocab_size)
            t: Time, shape (B, 1)
            d: Optional step/interval size (t_end - t_start), shape (B, 1)

        Returns:
            Clean token logits, shape (B, L, vocab_size)
        """
        c = self.time_mlp[1](self.time_mlp[0](self.time_embed(t)).swish())
        if self.two_time:
            d_in = T.zeros_like(t) if d is None else d
            c = c + self.step_mlp[1](self.step_mlp[0](self.step_embed(d_in)).swish())

        seq_len = int(x.shape[1])
        if seq_len > self.seq_len:
            raise ValueError(
                f"Input seq_len ({seq_len}) exceeds TextDiT max seq_len ({self.seq_len})"
            )
        h = _fence(_linear_2d(self.in_proj, x) + self.pos_embed[:, :seq_len, :])
        rope = rope_freqs_1d(seq_len, self.head_dim)
        for block in self.blocks:
            h = block(h, c, rope)
        return self.final_layer(h, c)


class SimplexFlowObjective(FlowMapObjective):
    """
    Continuous Euclidean flow matching over one-hot token vectors with cross-entropy loss (FLM).

    Trainer passes integer token IDs x of shape (B, L) and Gaussian prior x_0 of shape (B, L, V).
    Interpolates x_t = (1 - t) * x_0 + t * one_hot(x) and minimizes token cross-entropy.
    """

    accepts_cond = True

    def __init__(self, vocab_size: int):
        super().__init__(bootstrap_fraction=1.0, cfg_scale=1.0)
        self.vocab_size = vocab_size

    def sample_times(self, time_sampler: BaseTimeSampler, batch_size: int) -> tuple[T, T]:
        t = time_sampler.sample(batch_size, 1).realize()
        d = T.zeros(batch_size, 1).contiguous().realize()
        return t, d

    def loss(
        self,
        model: BaseNeuralNetwork,
        path: Path,
        x: T,
        t: T,
        d: T,
        x_0: T,
        cond: T | None,
        loss_fn: Callable,
    ) -> T:
        x_1 = x.one_hot(self.vocab_size).cast("float32")
        x_t, _ = path.sample(x_1=x_1, t=t, x_0=x_0)
        if cond is not None:
            mask_bc = (cond > 0.5).reshape(*cond.shape, 1)
            x_t = mask_bc.where(x_1, x_t)
        logits = model(x_t, t, d=d) if getattr(model, "two_time", False) else model(x_t, t)  # pyright: ignore
        if cond is not None:
            log_q = logits.log_softmax(axis=-1)
            tok_loss = -(x_1 * log_q).sum(axis=-1)
            resp_mask = (1.0 - cond.cast("float32")).clip(0.0, 1.0)
            return (tok_loss * resp_mask).sum() / resp_mask.sum().maximum(1.0)
        return logits.reshape(-1, self.vocab_size).sparse_categorical_crossentropy(x.reshape(-1))


class SimplexFlowMapObjective(FlowMapObjective):
    """
    Flow Map Language Model (FMLM, Lee et al. 2026) distillation objective on the probability simplex.

    For a two-time denoiser predicting simplex probabilities p_theta(x_s, s, d) = softmax(logits),
    the linear-interpolation flow map over any jump s -> t = s + d is:
        X_{s, t}(x_s) = ((1 - t) / (1 - s)) * x_s + ((t - s) / (1 - s)) * p_theta(x_s, s, t - s).

    Composing two half-jumps (s -> m -> t) on a DER or uniform dyadic grid yields an exact
    convex combination on the simplex:
        p_boot = alpha * p_1 + (1 - alpha) * p_2,  alpha = (1 - t)(m - s) / ((1 - m)(t - s)).

    When a frozen teacher FLM is provided, it anchors d = 0 and base-level half-steps (optionally
    with baked teacher_temperature < 1.0) so few-step distillation avoids online self-bootstrap drift.
    """

    accepts_cond = True

    def __init__(
        self,
        vocab_size: int,
        *,
        max_steps: int = 32,
        bootstrap_fraction: float = 0.5,
        teacher: TextDiT | None = None,
        teacher_temperature: float = 1.0,
        time_schedule: str = "der",
    ):
        super().__init__(bootstrap_fraction=bootstrap_fraction, cfg_scale=1.0)
        if max_steps < 2 or (max_steps & (max_steps - 1)) != 0:
            raise ValueError(f"max_steps must be a power of 2 >= 2, got {max_steps}")
        if teacher_temperature <= 0:
            raise ValueError(f"teacher_temperature must be positive, got {teacher_temperature}")
        self.vocab_size = vocab_size
        self.max_steps = max_steps
        self._num_levels = int(math.log2(max_steps))
        self.teacher = teacher
        self.teacher_temperature = teacher_temperature
        if time_schedule == "der":
            self._grid = np.asarray(der_time_grid(max_steps, vocab_size), dtype=np.float32)
        elif time_schedule == "uniform":
            self._grid = np.asarray(uniform_time_grid(max_steps), dtype=np.float32)
        else:
            raise ValueError(
                f"Unknown time_schedule {time_schedule!r} (expected 'der' or 'uniform')"
            )

    def sample_times(self, time_sampler: BaseTimeSampler, batch_size: int) -> tuple[T, T]:
        b_fm, b_boot = self._split_sizes(batch_size)
        t_fm = time_sampler.sample(b_fm, 1).numpy() if b_fm > 0 else np.empty((0, 1), np.float32)
        d_fm = np.zeros((b_fm, 4), np.float32)

        levels = np.random.randint(1, self._num_levels + 1, size=(b_boot,))
        half_steps = 1 << (levels - 1)
        full_steps = 2 * half_steps
        num_slots = self.max_steps // full_steps
        slots = np.floor(np.random.rand(b_boot) * num_slots).astype(np.int64) * full_steps

        s = self._grid[slots]
        m = self._grid[slots + half_steps]
        t_end = self._grid[slots + full_steps]
        d_boot = np.stack(
            [t_end - s, m - s, t_end - m, (half_steps == 1).astype(np.float32)],
            axis=-1,
        ).astype(np.float32)

        t_all = np.concatenate([t_fm, s[:, None]], axis=0).astype(np.float32)
        d_all = np.concatenate([d_fm, d_boot], axis=0).astype(np.float32)
        return T(t_all).realize(), T(d_all).realize()

    def _eval_target_probs(
        self, model: BaseNeuralNetwork, x_in: T, t_in: T, d_in: T, is_base: T
    ) -> T:
        p_stu = model(x_in, t_in, d=d_in).softmax(axis=-1)  # pyright: ignore
        if self.teacher is None:
            return p_stu
        p_tea = (self.teacher(x_in, t_in) / self.teacher_temperature).softmax(axis=-1)
        mask = is_base.reshape(-1, 1, 1)
        return mask * p_tea + (1.0 - mask) * p_stu

    def loss(
        self,
        model: BaseNeuralNetwork,
        path: Path,
        x: T,
        t: T,
        d: T,
        x_0: T,
        cond: T | None,
        loss_fn: Callable,
    ) -> T:
        b_fm, _ = self._split_sizes(int(x.shape[0]))
        d_full = d[:, 0:1]
        d_h1 = d[:, 1:2]
        d_h2 = d[:, 2:3]
        is_base = d[:, 3:4]

        x_1 = x.one_hot(self.vocab_size).cast("float32")
        x_t, _ = path.sample(x_1=x_1, t=t, x_0=x_0)
        mask_bc: T | None = None
        if cond is not None:
            mask_bc = (cond > 0.5).reshape(*cond.shape, 1)
            x_t = mask_bc.where(x_1, x_t)

        x_b = x_t[b_fm:]
        s_b = t[b_fm:]
        d_full_b = d_full[b_fm:]
        d_h1_b = d_h1[b_fm:]
        d_h2_b = d_h2[b_fm:]
        is_base_b = is_base[b_fm:]
        m_b = s_b + d_h1_b
        t_end_b = s_b + d_full_b

        d_q1 = (1.0 - is_base_b) * d_h1_b
        d_q2 = (1.0 - is_base_b) * d_h2_b

        with Context(TRAINING=0):
            p1 = self._eval_target_probs(model, x_b, s_b, d_q1, is_base_b)
            ratio1 = (d_h1_b / (1.0 - s_b).maximum(1e-5)).reshape(-1, 1, 1)
            x_m = (1.0 - ratio1) * x_b + ratio1 * p1
            if mask_bc is not None:
                x_m = mask_bc[b_fm:].where(x_1[b_fm:], x_m)
            p2 = self._eval_target_probs(model, x_m, m_b, d_q2, is_base_b)
            alpha = (
                (((1.0 - t_end_b) * d_h1_b) / ((1.0 - m_b) * d_full_b).maximum(1e-6))
                .clip(0.0, 1.0)
                .reshape(-1, 1, 1)
            )
            p_boot = (alpha * p1 + (1.0 - alpha) * p2).detach().contiguous().realize()

            if b_fm > 0:
                if self.teacher is not None:
                    p_fm = (
                        (self.teacher(x_t[:b_fm], t[:b_fm]) / self.teacher_temperature)
                        .softmax(axis=-1)
                        .detach()
                        .contiguous()
                        .realize()
                    )
                else:
                    p_fm = x_1[:b_fm]
                p_target = p_fm.cat(p_boot, dim=0)
            else:
                p_target = p_boot

        logits = model(x_t, t, d=d_full)  # pyright: ignore
        log_q = logits.log_softmax(axis=-1)
        kl_per_tok = (p_target * ((p_target + 1e-8).log() - log_q)).sum(axis=-1)
        if cond is not None:
            resp_mask = (1.0 - cond.cast("float32")).clip(0.0, 1.0)
            return (kl_per_tok * resp_mask).sum() / resp_mask.sum().maximum(1.0)
        return kl_per_tok.mean()


class SimplexVelocity(BaseNeuralNetwork):
    """
    Converts a logit-predicting TextDiT denoiser into an ODE velocity field on R^{L x V}:
        v(x_t, t) = (softmax(logits / temperature) - x_t) / max(1 - t, eps)

    Optional prompt_tokens + prompt_mask clamp fixed token positions along their exact linear
    path e_prompt - x_0 for prefix completion or arbitrary bidirectional infilling.
    """

    def __init__(
        self,
        model: TextDiT,
        *,
        temperature: float = 1.0,
        eps: float = 1e-4,
        prompt_tokens: T | None = None,
        prompt_mask: T | None = None,
        x_0: T | None = None,
    ):
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.model = model
        self.temperature = temperature
        self.eps = eps
        self.prompt_mask = (
            prompt_mask.cast("bool").reshape(*prompt_mask.shape, 1).clone().realize()
            if prompt_mask is not None
            else None
        )
        if prompt_tokens is not None and prompt_mask is not None:
            if x_0 is None:
                raise ValueError("x_0 is required when prompt_tokens/prompt_mask are provided")
            e_prompt = prompt_tokens.one_hot(model.vocab_size).cast("float32")
            self.prompt_vel: T | None = (e_prompt - x_0).contiguous().realize()
        else:
            self.prompt_vel = None

    def __call__(self, x: T, t: T) -> T:
        logits = self.model(x, t)
        probs = (logits / self.temperature).softmax(axis=-1)
        denom = (1.0 - t.reshape(-1, 1, 1)).maximum(self.eps)
        vel = (probs - x) / denom
        if self.prompt_mask is not None and self.prompt_vel is not None:
            return self.prompt_mask.where(self.prompt_vel, vel)
        return vel


def sample_text(
    model: TextDiT,
    tokenizer: BaseTokenizer,
    num_samples: int = 4,
    *,
    seq_len: int | None = None,
    num_steps: int = 50,
    solver_cls: type[ODESolver] = Euler,
    temperature: float = 0.85,
    time_schedule: str = "der",
    prompt_ids: np.ndarray | None = None,
    prompt_mask: np.ndarray | None = None,
    jit: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Generate text sequences from Gaussian noise via continuous simplex flow ODE integration."""
    length = seq_len or model.seq_len
    x_0 = T.randn(num_samples, length, model.vocab_size).realize()

    p_tok = T(np.asarray(prompt_ids, dtype=np.int32)).realize() if prompt_ids is not None else None
    p_mask = T(np.asarray(prompt_mask, dtype=bool)).realize() if prompt_mask is not None else None

    vel = SimplexVelocity(
        model,
        temperature=temperature,
        prompt_tokens=p_tok,
        prompt_mask=p_mask,
        x_0=x_0,
    )
    if time_schedule == "der":
        t_grid = der_time_grid(num_steps, model.vocab_size)
    elif time_schedule == "uniform":
        t_grid = uniform_time_grid(num_steps)
    else:
        raise ValueError(f"Unknown time_schedule {time_schedule!r} (expected 'der' or 'uniform')")
    x_1 = Sampler(vel, solver_cls).sample(x_0, t_grid, jit=jit)
    token_ids = x_1.argmax(axis=-1).numpy().astype(np.int32)
    texts = [tokenizer.decode(row) for row in token_ids]
    return texts, token_ids


def sample_text_flow_map(
    model: TextDiT,
    tokenizer: BaseTokenizer,
    num_samples: int = 4,
    *,
    seq_len: int | None = None,
    num_steps: int = 4,
    temperature: float = 1.0,
    time_schedule: str = "der",
    prompt_ids: np.ndarray | None = None,
    prompt_mask: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    """Generate text in 1-to-N steps using a distilled two-time TextDiT flow map (FMLM)."""
    if not getattr(model, "two_time", False):
        raise ValueError("sample_text_flow_map requires a TextDiT with two_time=True")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    length = seq_len or model.seq_len
    x_0 = T.randn(num_samples, length, model.vocab_size).realize()

    if time_schedule == "der":
        t_grid = der_time_grid(num_steps, model.vocab_size)
    elif time_schedule == "uniform":
        t_grid = uniform_time_grid(num_steps)
    else:
        raise ValueError(f"Unknown time_schedule {time_schedule!r} (expected 'der' or 'uniform')")

    e_prompt: T | None = None
    p_mask: T | None = None
    if prompt_ids is not None and prompt_mask is not None:
        e_prompt = (
            T(np.asarray(prompt_ids, dtype=np.int32))
            .one_hot(model.vocab_size)
            .cast("float32")
            .realize()
        )
        p_mask = T(np.asarray(prompt_mask, dtype=bool)).reshape(num_samples, length, 1).realize()

    x = x_0
    with Context(TRAINING=0):
        for s_val, t_val in zip(t_grid[:-1], t_grid[1:], strict=True):
            s_t = T.full((num_samples, 1), s_val, dtype="float32").realize()
            d_t = T.full((num_samples, 1), t_val - s_val, dtype="float32").realize()
            probs = (model(x, s_t, d=d_t) / temperature).softmax(axis=-1)
            if t_val >= 1.0 - 1e-6:
                x = probs
            else:
                ratio = (t_val - s_val) / max(1.0 - s_val, 1e-5)
                x = (1.0 - ratio) * x + ratio * probs
            if p_mask is not None and e_prompt is not None:
                x_clamped = (1.0 - t_val) * x_0 + t_val * e_prompt
                x = p_mask.where(x_clamped, x)
            x = x.realize()

    token_ids = x.argmax(axis=-1).numpy().astype(np.int32)
    texts = [tokenizer.decode(row) for row in token_ids]
    return texts, token_ids


def token_entropy(token_ids: np.ndarray) -> float:
    """Empirical unigram Shannon entropy in bits/token across generated sequences."""
    flat = token_ids.reshape(-1)
    _, counts = np.unique(flat, return_counts=True)
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs + 1e-12)).sum())
