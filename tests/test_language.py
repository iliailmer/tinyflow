import numpy as np
import pytest
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.engine import FlowTextEngine
from tinyflow.language import (
    CHAT_SPECIAL_TOKENS,
    BPETokenizer,
    CharTokenizer,
    ChatInstructLoader,
    DERTimeSampler,
    SimplexFlowMapObjective,
    SimplexFlowObjective,
    TextDiT,
    TextLoader,
    der_time_grid,
    load_tokenizer,
    sample_text,
    sample_text_flow_map,
    token_entropy,
)
from tinyflow.path import AffinePath
from tinyflow.path.scheduler import LinearScheduler
from tinyflow.time_sampler import UniformTimeSampler
from tinyflow.trainer import Trainer


def test_char_tokenizer_roundtrip_and_serialization(tmp_path):
    tok = CharTokenizer.from_text("hello world!")
    assert tok.vocab_size == len(set("hello world!"))
    ids = tok.encode("hello world!")
    assert ids.dtype == np.int32
    assert tok.decode(ids) == "hello world!"

    vocab_file = str(tmp_path / "vocab.json")
    tok.save(vocab_file)
    loaded = CharTokenizer.load(vocab_file)
    assert loaded.chars == tok.chars
    assert loaded.decode(loaded.encode("world!")) == "world!"
    assert isinstance(load_tokenizer(vocab_file), CharTokenizer)


def test_bpe_tokenizer_lossless_roundtrip_and_loader_cache(tmp_path):
    sample = (
        "ROMEO:\nTo be, or not to be: that is the question!\n\n"
        "JULIET:\nTo be, or not to be, my lord, that is the question.\n"
    ) * 15
    bpe = BPETokenizer.from_text(sample, vocab_size=280)
    assert 256 < bpe.vocab_size <= 280
    ids = bpe.encode(sample)
    assert ids.dtype == np.int32
    # Must strictly compress relative to raw UTF-8 byte length while decoding losslessly
    assert len(ids) < len(sample.encode("utf-8"))
    assert bpe.decode(ids) == sample

    # JSON round-trip + auto-detection via load_tokenizer
    vocab_file = str(tmp_path / "bpe_vocab.json")
    bpe.save(vocab_file)
    loaded = load_tokenizer(vocab_file)
    assert isinstance(loaded, BPETokenizer)
    assert loaded.vocab_size == bpe.vocab_size
    assert loaded.decode(loaded.encode("Unseen chars: 42! \n\t")) == "Unseen chars: 42! \n\t"

    # TextLoader with tokenizer_type="bpe" caches vocab + tokens on disk
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(sample * 4, encoding="utf-8")
    loader1 = TextLoader(
        str(corpus), seq_len=8, batch_size=4, tokenizer_type="bpe", vocab_size=275, cache=True
    )
    assert (tmp_path / "corpus_bpe275_vocab.json").exists()
    assert (tmp_path / "corpus_bpe275_tokens.npy").exists()
    loader2 = TextLoader(
        str(corpus), seq_len=8, batch_size=4, tokenizer_type="bpe", vocab_size=275, cache=True
    )
    assert loader1.vocab_size == loader2.vocab_size == 275
    assert np.array_equal(loader1.tokens, loader2.tokens)


def test_text_loader_splits_and_batch_shapes(tmp_path):
    corpus = tmp_path / "toy.txt"
    corpus.write_text("abcdefghij" * 200, encoding="utf-8")

    train_loader = TextLoader(str(corpus), seq_len=8, batch_size=4, shuffle=True, train=True)
    val_loader = TextLoader(
        str(corpus),
        seq_len=8,
        batch_size=4,
        shuffle=False,
        train=False,
        tokenizer=train_loader.tokenizer,
    )
    assert train_loader.vocab_size == 10
    assert len(train_loader) > len(val_loader) >= 1

    batch_x, batch_y = next(iter(train_loader))
    assert batch_x.shape == (4, 8)
    assert batch_x.dtype == np.int32
    assert batch_y is None


def test_text_dit_zero_init_and_two_time_invariance(tmp_path):
    T.manual_seed(0)
    base = TextDiT(vocab_size=12, seq_len=8, hidden_dim=16, depth=2, num_heads=2, time_embed_dim=16)
    x = T.randn(2, 8, 12).realize()
    t = T([[0.2], [0.8]]).realize()
    # Zero-init final layer gives exact zero logits -> uniform distribution
    assert float(base(x, t).abs().max().item()) == 0.0
    # Cached 1D RoPE buffers must never leak into trainable parameters
    assert all(p.shape != (1, 1, 8, 4) for p in get_parameters(base))

    # Non-zero base checkpoint warm-starts two_time=True bit-identically across d
    non_zero = TextDiT(
        vocab_size=12,
        seq_len=8,
        hidden_dim=16,
        depth=2,
        num_heads=2,
        time_embed_dim=16,
        zero_init=False,
        two_time=False,
    )
    ckpt = str(tmp_path / "text_base.safetensors")
    non_zero.save_weights(ckpt)

    fm = TextDiT(
        vocab_size=12,
        seq_len=8,
        hidden_dim=16,
        depth=2,
        num_heads=2,
        time_embed_dim=16,
        zero_init=False,
        two_time=True,
    )
    fm.load_weights(ckpt, strict=False)
    ref = non_zero(x, t).numpy()
    np.testing.assert_allclose(fm(x, t, d=T.zeros(2, 1)).numpy(), ref, atol=1e-6)
    np.testing.assert_allclose(fm(x, t, d=T.ones(2, 1)).numpy(), ref, atol=1e-6)


def test_der_time_schedule_concentrates_transition():
    grid = der_time_grid(20, vocab_size=65)
    assert len(grid) == 21
    assert grid[0] == 0.0 and grid[-1] == 1.0
    assert all(grid[i] < grid[i + 1] for i in range(len(grid) - 1))
    # For V=65, 50% decoding error occurs around t ~ 0.70 (well above uniform 0.5)
    assert 0.65 < grid[10] < 0.75

    np.random.seed(0)
    samples = DERTimeSampler(vocab_size=65).sample(512, 1).numpy()
    assert samples.shape == (512, 1)
    assert 0.0 <= float(samples.min()) and float(samples.max()) <= 1.0
    assert float(np.median(samples)) > 0.65


def test_simplex_flow_trains_generates_and_infills():
    T.manual_seed(0)
    np.random.seed(0)
    phrase = "to be or"
    tok = CharTokenizer.from_text(phrase)
    seq = tok.encode(phrase)  # length 8, vocab_size 6
    batch = np.tile(seq[None, :], (16, 1))
    loader = [(batch, None)]

    model = TextDiT(
        vocab_size=tok.vocab_size,
        seq_len=len(seq),
        hidden_dim=32,
        depth=2,
        num_heads=2,
        time_embed_dim=32,
    )
    trainer = Trainer(
        model=model,
        optim=Adam(get_parameters(model), lr=5e-3),
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        grad_clip=1.0,
        sample_prior=lambda shape: T.randn(*shape, tok.vocab_size),
        objective=SimplexFlowObjective(tok.vocab_size),
    )
    history = trainer.train(loader, num_epochs=40)

    # Initial CE ~ ln(6) = 1.79; should drop sharply when memorizing the phrase
    assert history[0]["loss"] > 1.2
    assert history[-1]["loss"] < 0.25

    texts, token_ids = sample_text(model, tok, num_samples=4, num_steps=20, temperature=0.5)
    assert all(text == phrase for text in texts)
    assert token_entropy(token_ids) > 2.0

    # Bidirectional infilling: clamp prefix "to" and suffix "or" (indices 0,1,6,7)
    prompt_ids = np.tile(seq[None, :], (2, 1))
    prompt_mask = np.zeros_like(prompt_ids, dtype=bool)
    prompt_mask[:, [0, 1, 6, 7]] = True
    infilled, _ = sample_text(
        model,
        tok,
        num_samples=2,
        num_steps=20,
        temperature=0.5,
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
    )
    assert all(text == phrase for text in infilled)


def test_fmlm_simplex_convex_semigroup_and_few_step_distillation(tmp_path):
    # 1. Verify exact simplex semigroup algebra on non-uniform DER grid
    grid = der_time_grid(8, vocab_size=65)
    rng = np.random.default_rng(0)
    x_s = rng.standard_normal((2, 4, 65)).astype(np.float32)
    p1 = np.exp(rng.standard_normal((2, 4, 65)).astype(np.float32))
    p1 /= p1.sum(axis=-1, keepdims=True)
    p2 = np.exp(rng.standard_normal((2, 4, 65)).astype(np.float32))
    p2 /= p2.sum(axis=-1, keepdims=True)

    for s, m, t in [
        (grid[0], grid[2], grid[4]),
        (grid[2], grid[4], grid[6]),
        (grid[4], grid[6], 1.0),
    ]:
        r1 = (m - s) / (1.0 - s)
        x_m = (1.0 - r1) * x_s + r1 * p1
        x_t_two = (
            p2
            if t >= 1.0 - 1e-6
            else (1.0 - (t - m) / (1.0 - m)) * x_m + ((t - m) / (1.0 - m)) * p2
        )
        alpha = ((1.0 - t) * (m - s)) / ((1.0 - m) * (t - s))
        p_boot = alpha * p1 + (1.0 - alpha) * p2
        x_t_one = (
            p_boot
            if t >= 1.0 - 1e-6
            else (1.0 - (t - s) / (1.0 - s)) * x_s + ((t - s) / (1.0 - s)) * p_boot
        )
        np.testing.assert_allclose(x_t_one, x_t_two, atol=1e-5)

    # 2. Train base FLM teacher on toy phrase, then distill into 1-NFE / 2-NFE FMLM
    T.manual_seed(0)
    np.random.seed(0)
    phrase = "to be or"
    tok = CharTokenizer.from_text(phrase)
    seq = tok.encode(phrase)
    batch = np.tile(seq[None, :], (16, 1))
    loader = [(batch, None)]

    teacher = TextDiT(
        vocab_size=tok.vocab_size,
        seq_len=len(seq),
        hidden_dim=32,
        depth=2,
        num_heads=2,
        time_embed_dim=32,
    )
    Trainer(
        model=teacher,
        optim=Adam(get_parameters(teacher), lr=5e-3),
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        grad_clip=1.0,
        sample_prior=lambda shape: T.randn(*shape, tok.vocab_size),
        objective=SimplexFlowObjective(tok.vocab_size),
    ).train(loader, num_epochs=50)
    ckpt = str(tmp_path / "flm_teacher.safetensors")
    teacher.save_weights(ckpt)

    student = TextDiT(
        vocab_size=tok.vocab_size,
        seq_len=len(seq),
        hidden_dim=32,
        depth=2,
        num_heads=2,
        time_embed_dim=32,
        two_time=True,
    )
    student.load_weights(ckpt, strict=False)
    obj = SimplexFlowMapObjective(
        vocab_size=tok.vocab_size,
        max_steps=8,
        bootstrap_fraction=0.5,
        teacher=teacher,
        teacher_temperature=0.5,
        time_schedule="der",
    )
    hist = Trainer(
        model=student,
        optim=Adam(get_parameters(student), lr=1e-3),
        path=AffinePath(LinearScheduler()),
        time_sampler=DERTimeSampler(tok.vocab_size),
        grad_clip=1.0,
        sample_prior=lambda shape: T.randn(*shape, tok.vocab_size),
        objective=obj,
    ).train(loader, num_epochs=30)
    assert hist[-1]["loss"] < 0.1

    for nfe in (1, 2, 4):
        texts, _ = sample_text_flow_map(student, tok, num_samples=4, num_steps=nfe, temperature=1.0)
        assert all(text == phrase for text in texts)


def test_chat_prompt_conditioning_and_jit_engine(tmp_path):
    # 1. Special chat tokens encode atomically and roundtrip cleanly
    corpus = (
        "Summary: A dog barks loudly.\nStory:\nThe dog says bark bark.\n<|endoftext|>\n"
        "Summary: A cat meows softly.\nStory:\nThe cat says meow meow.\n<|endoftext|>\n"
    ) * 20
    data_file = tmp_path / "instruct.txt"
    data_file.write_text(corpus, encoding="utf-8")

    loader = ChatInstructLoader(
        str(data_file), seq_len=32, batch_size=8, vocab_size=280, val_split=0.1, cache=True
    )
    tok = loader.tokenizer
    assert tok.special_token_id("<|user|>") is not None
    assert tok.special_token_id("<|assistant|>") is not None
    assert tok.special_token_id("<|eos|>") is not None
    encoded = tok.encode("<|user|>dog<|assistant|>bark<|eos|>")
    assert int(encoded[0]) == tok.special_token_id("<|user|>")
    assert int(encoded[-1]) == tok.special_token_id("<|eos|>")
    assert tok.decode(encoded, skip_special_tokens=True) == "dogbark"

    bx, bmask = next(iter(loader))
    assert bx.shape == (8, 32) and bmask.shape == (8, 32)
    assert float(bmask[:, 0].min()) == 1.0  # <|user|> is always masked as prompt
    assert float(bmask[:, -1].max()) == 0.0  # response/pad tail is unmasked

    # 2. Train tiny prompt-conditioned chat model on 2 distinct Q->A pairs & test @TinyJit engine
    T.manual_seed(0)
    np.random.seed(0)
    qa_tok = BPETokenizer.from_text(
        "dog bark cat meow", vocab_size=264, special_tokens=CHAT_SPECIAL_TOKENS
    )
    pad_id = qa_tok.special_token_id("<|pad|>")
    user_id = qa_tok.special_token_id("<|user|>")
    asst_id = qa_tok.special_token_id("<|assistant|>")
    eos_id = qa_tok.special_token_id("<|eos|>")
    assert pad_id is not None and user_id is not None and asst_id is not None and eos_id is not None

    def pack_pair(q: str, a: str, seq_len: int = 12):
        pref = [user_id, *qa_tok.encode(q).tolist(), asst_id]
        body = [*qa_tok.encode(a).tolist(), eos_id]
        row = np.full(seq_len, pad_id, dtype=np.int32)
        mask = np.zeros(seq_len, dtype=np.float32)
        seq = pref + body
        row[: len(seq)] = seq
        mask[: len(pref)] = 1.0
        return row, mask

    r1, m1 = pack_pair("dog", "bark")
    r2, m2 = pack_pair("cat", "meow")
    xs = np.tile(np.stack([r1, r2]), (8, 1))
    ms = np.tile(np.stack([m1, m2]), (8, 1))
    qa_loader = [(xs, ms)]

    model = TextDiT(
        vocab_size=qa_tok.vocab_size,
        seq_len=12,
        hidden_dim=32,
        depth=2,
        num_heads=2,
        time_embed_dim=32,
        two_time=False,
    )
    Trainer(
        model=model,
        optim=Adam(get_parameters(model), lr=8e-3),
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        grad_clip=1.0,
        sample_prior=lambda shape: T.randn(*shape, qa_tok.vocab_size),
        objective=SimplexFlowObjective(qa_tok.vocab_size),
    ).train(qa_loader, num_epochs=160)

    # Save checkpoint + vocab and reload via FlowTextEngine.from_checkpoint (auto-detect spec!)
    ckpt = str(tmp_path / "toy_chat.safetensors")
    vocab = str(tmp_path / "toy_chat_vocab.json")
    model.save_weights(ckpt)
    qa_tok.save(vocab)

    engine = FlowTextEngine.from_checkpoint(ckpt, use_jit=True)
    assert engine.is_chat_model and engine.clean_prompt and not engine.two_time

    # Compiled @TinyJit engine must answer BOTH prompts accurately and support streaming + reuse
    ans_dog = "".join(
        b.text for b in engine.generate_stream("dog", num_steps=16, temperature=0.4, seed=1)
    )
    ans_cat = "".join(
        b.text for b in engine.generate_stream("cat", num_steps=16, temperature=0.4, seed=2)
    )
    assert ans_dog == "bark"
    assert ans_cat == "meow"

    # Edge cases: max_new_tokens=0 yields nothing; truncating before EOS reports hit_eos=False
    assert list(engine.generate_stream("dog", max_new_tokens=0, num_steps=4, seed=1)) == []
    trunc = list(
        engine.generate_stream("dog", max_new_tokens=2, num_steps=16, temperature=0.4, seed=1)
    )
    assert len(trunc) == 1 and trunc[0].text == "ba" and not trunc[0].hit_eos

    # Checkpoint without qk_norm requires explicit num_heads instead of guessing head_dim=64
    no_qknorm = TextDiT(
        vocab_size=qa_tok.vocab_size,
        seq_len=12,
        hidden_dim=128,
        depth=1,
        num_heads=4,
        time_embed_dim=16,
        qk_norm=False,
    )
    ckpt_no_qk = str(tmp_path / "no_qknorm.safetensors")
    no_qknorm.save_weights(ckpt_no_qk)
    qa_tok.save(str(tmp_path / "no_qknorm_vocab.json"))
    with pytest.raises(ValueError, match="num_heads"):
        FlowTextEngine.from_checkpoint(ckpt_no_qk, use_jit=False)
    loaded_no_qk = FlowTextEngine.from_checkpoint(ckpt_no_qk, num_heads=4, use_jit=False)
    assert loaded_no_qk.model.num_heads == 4
