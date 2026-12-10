import numpy as np
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.language import (
    BPETokenizer,
    CharTokenizer,
    DERTimeSampler,
    SimplexFlowObjective,
    TextDiT,
    TextLoader,
    der_time_grid,
    load_tokenizer,
    sample_text,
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
