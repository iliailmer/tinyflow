"""
Profile one training step: wall time, GPU time, FLOPs, memory traffic, device memory, top kernels.

Wall time much larger than GPU time means the step is limited by Python and scheduling;
about equal means the kernels are the limit.

Usage:
    uv run experiments/profile_step.py --model-config unet --dataset cifar10
    BEAM=2 uv run experiments/profile_step.py --model-config unet_large --batch-size 128
"""

import argparse
import contextlib
import io
import re
import statistics
import time

import numpy as np
from omegaconf import OmegaConf
from tinygrad.device import Device
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import Context, GlobalCounters
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters
from tinygrad.tensor import Tensor as T

from tinyflow.flow_map import MeanFlowObjective, ShortcutObjective
from tinyflow.language import SimplexFlowObjective, TextDiT
from tinyflow.losses import mse
from tinyflow.nn import DiT, UNet
from tinyflow.nn_utils.attention import SelfAttention
from tinyflow.nn_utils.conv import Downsample, Upsample
from tinyflow.nn_utils.transformer import DiTBlock
from tinyflow.path import AffinePath
from tinyflow.path.scheduler import LinearScheduler
from tinyflow.time_sampler import UniformTimeSampler
from tinyflow.trainer import Trainer

IMAGE_SHAPES = {"mnist": (1, 28), "fashion_mnist": (1, 28), "cifar10": (3, 32)}
TEXT_SHAPES = {
    "tiny_shakespeare": (128, 65),
    "tiny_shakespeare_bpe": (64, 512),
    "tinystories": (64, 1024),
    "tinystories_instruct": (128, 2048),
}
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KERNEL_LINE = re.compile(
    r"\*\*\*\s+\S+\s+\d+\s+(\S+).*?tm\s+([\d.]+)(us|ms|s)\s*/.*?\(\s*([\d.]+) (GFLOPS|TFLOPS)\s+([\d.]+)\|"
)
UNIT = {"us": 1e-6, "ms": 1e-3, "s": 1.0}


def make_trainer(args):
    m = OmegaConf.load(f"configs/model/{args.model_config}.yaml").model
    m = OmegaConf.merge(m, OmegaConf.from_dotlist(args.set))
    if m.type == "text_dit":
        seq_len, vocab_size = TEXT_SHAPES[args.dataset]
        model = TextDiT(
            vocab_size=vocab_size,
            seq_len=seq_len,
            hidden_dim=m.hidden_dim,
            depth=m.depth,
            num_heads=m.num_heads,
            mlp_dim=m.get("mlp_dim", None),
            time_embed_dim=m.get("time_embed_dim", 256),
            dropout=m.get("dropout", 0.0),
            qk_norm=m.get("qk_norm", True),
            zero_init=m.get("zero_init", True),
            two_time=m.get("two_time", False),
        )
        trainer = Trainer(
            model=model,
            optim=Adam(get_parameters(model), lr=1e-4),
            loss_fn=mse,
            path=AffinePath(LinearScheduler()),
            time_sampler=UniformTimeSampler(),
            grad_clip=args.grad_clip,
            sample_prior=lambda shape: T.randn(*shape, vocab_size),
            objective=SimplexFlowObjective(vocab_size),
        )
        n_params = sum(p.numel() for p in get_parameters(model))
        return trainer, (args.batch_size, seq_len), n_params

    channels, size = IMAGE_SHAPES[args.dataset]
    if m.type == "dit":
        two_time = m.get("two_time", False) or args.flow_map != "none"
        model = DiT(
            in_channels=channels,
            image_size=size,
            patch_size=m.get("patch_size", 2),
            hidden_dim=m.hidden_dim,
            depth=m.depth,
            num_heads=m.num_heads,
            mlp_dim=m.get("mlp_dim", None),
            time_embed_dim=m.get("time_embed_dim", 256),
            dropout=m.get("dropout", 0.0),
            num_classes=m.get("num_classes", 0),
            long_skip=m.get("long_skip", True),
            qk_norm=m.get("qk_norm", True),
            zero_init=m.get("zero_init", True),
            two_time=two_time,
        )
    else:
        model = UNet(
            in_channels=channels,
            image_size=size,
            channels=list(m.channels),
            blocks_per_level=m.blocks_per_level,
            attention_resolutions=list(m.attention_resolutions),
            num_heads=m.get("num_heads", 4),
            time_embed_dim=m.time_embed_dim,
            dropout=m.get("dropout", 0.0),
            num_classes=m.get("num_classes", 0),
            adaptive_norm=m.get("adaptive_norm", True),
            zero_init=m.get("zero_init", True),
        )
    objective = None
    if args.flow_map == "shortcut":
        objective = ShortcutObjective(cfg_scale=args.cfg_scale)
    elif args.flow_map == "meanflow":
        objective = MeanFlowObjective(cfg_scale=args.cfg_scale)
    trainer = Trainer(
        model=model,
        optim=Adam(get_parameters(model), lr=1e-4),
        loss_fn=mse,
        path=AffinePath(LinearScheduler()),
        time_sampler=UniformTimeSampler(),
        grad_clip=args.grad_clip,
        objective=objective,
    )
    n_params = sum(p.numel() for p in get_parameters(model))
    return trainer, (args.batch_size, channels, size, size), n_params


def inputs(trainer, shape):
    if isinstance(trainer.model, TextDiT):
        x = T(np.random.randint(0, trainer.model.vocab_size, size=shape, dtype=np.int32)).realize()
        assert trainer.objective is not None
        t, d = trainer.objective.sample_times(trainer.time_sampler, shape[0])
        x_0 = T.randn(*shape, trainer.model.vocab_size).realize()
        return x, t, x_0, None, d
    x = T.rand(*shape).realize()
    if trainer.objective is not None:
        t, d = trainer.objective.sample_times(trainer.time_sampler, shape[0])
    else:
        t = trainer.time_sampler.sample(shape[0], 1).realize()
        d = None
    x_0 = T.randn(*shape).realize()
    y = (
        T(np.arange(shape[0], dtype=np.int32) % trainer.num_classes).realize()
        if trainer.num_classes
        else None
    )
    return x, t, x_0, y, d


def gpu_pass(trainer: Trainer, shape, *, jit: bool):
    """Run one step with per-kernel GPU timing; return GPU seconds, FLOPs, bytes, DEBUG=2 output."""
    batch = inputs(trainer, shape)
    GlobalCounters.reset()
    out = io.StringIO()
    with Context(DEBUG=2), contextlib.redirect_stdout(out):
        trainer.step(*batch, jit=jit).item()
    return (
        GlobalCounters.time_sum_s,
        GlobalCounters.global_ops,
        GlobalCounters.global_mem,
        out.getvalue(),
    )


def top_kernels(debug_output: str, n: int):
    """Kernels by total GPU time, with GFLOPS and GB/s, and the time share of each kernel kind."""
    totals: dict[str, list] = {}
    for line in ANSI.sub("", debug_output).splitlines():
        if match := KERNEL_LINE.search(line):
            name, value, unit, flops, flops_unit, membw = match.groups()
            seconds = float(value) * UNIT[unit]
            gflops = float(flops) * (1000 if flops_unit == "TFLOPS" else 1)
            row = totals.setdefault(name, [0.0, 0, gflops, float(membw)])
            row[0] += seconds
            row[1] += 1
    rows = sorted(((v[0], v[1], v[2], v[3], k) for k, v in totals.items()), reverse=True)
    kinds: dict[str, float] = {}
    for seconds, _, _, _, name in rows:
        kinds[name.split("_")[0]] = kinds.get(name.split("_")[0], 0.0) + seconds
    return rows[:n], sum(r[0] for r in rows), kinds


NO_TIME_BLOCKS = (SelfAttention, Downsample, Upsample)


class Recorder:
    """Stands in for a model block and records its input shapes."""

    def __init__(self, name, block, records):
        self.name, self.block, self.records = name, block, records

    def __call__(self, h, *args):
        no_time = isinstance(self.block, NO_TIME_BLOCKS)
        t_emb = None if no_time or not args else args[0]
        extra = args[1:] if not no_time and len(args) > 1 else ()
        self.records.append(
            (self.name, self.block, h.shape, None if t_emb is None else t_emb.shape, extra)
        )
        return self.block(h) if isinstance(self.block, SelfAttention) else self.block(h, *args)


def block_inputs(model: UNet | DiT | TextDiT, shape) -> list:
    """(name, block, input shape, time vector shape, extra args) of each block, in call order."""
    records = []
    groups = []
    if isinstance(model, (DiT, TextDiT)):
        groups.append(("blk", model.blocks))
    else:
        for i, stages in enumerate(model.encoder):
            for j, blocks in enumerate(stages):
                groups.append((f"enc{i}.{j}", blocks))
        groups.append(("down", model.downsamples))
        groups.append(("mid", model.bottleneck))
        for i, stages in enumerate(model.decoder):
            for j, blocks in enumerate(stages):
                groups.append((f"dec{i}.{j}", blocks))
        groups.append(("up", model.upsamples))
    originals = [list(blocks) for _, blocks in groups]
    for prefix, blocks in groups:
        blocks[:] = [Recorder(f"{prefix}.{j}", b, records) for j, b in enumerate(blocks)]
    x_in = T.randn(*shape, model.vocab_size) if isinstance(model, TextDiT) else T.randn(*shape)
    model(x_in, T.rand(shape[0], 1))
    for (_, blocks), original in zip(groups, originals, strict=True):
        blocks[:] = original
    return records


def time_block(block, x_shape, t_shape, extra, repeats: int):
    """Median seconds and FLOPs of forward + backward of one block (input and weight gradients)."""
    params = get_parameters(block)
    no_time = isinstance(block, NO_TIME_BLOCKS)

    @TinyJit
    def forward_backward(x, t_emb):
        out = block(x) if no_time else block(x, t_emb, *extra)
        loss = out.square().mean()
        return loss.realize(*loss.gradient(x, *params))

    x = T.randn(*x_shape).realize()
    t_emb = T.randn(*t_shape).realize() if t_shape else T.zeros(1).realize()
    for _ in range(3):
        forward_backward(x, t_emb)
    times = []
    for _ in range(repeats):
        Device[Device.DEFAULT].synchronize()
        start = time.perf_counter()
        forward_backward(x, t_emb)
        Device[Device.DEFAULT].synchronize()
        times.append(time.perf_counter() - start)
    GlobalCounters.reset()
    forward_backward(x, t_emb)
    return statistics.median(times), GlobalCounters.global_ops


def describe(block) -> str:
    if isinstance(block, SelfAttention):
        return f"SelfAttention {block.channels}"
    if isinstance(block, DiTBlock):
        return f"DiTBlock {block.dim} ({block.num_heads}h)"
    return f"{type(block).__name__} {block.in_channels}->{block.out_channels}"


def print_layers(model, shape, repeats: int):
    rows = []
    for name, block, x_shape, t_shape, extra in block_inputs(model, shape):
        seconds, ops = time_block(block, x_shape, t_shape, extra, repeats)
        n_params = sum(p.numel() for p in get_parameters(block))
        size_val = x_shape[1] if isinstance(block, DiTBlock) else x_shape[-1]
        rows.append((name, describe(block), size_val, n_params, seconds, ops))
    total = sum(r[4] for r in rows)
    print(f"\nBlocks, forward + backward each on its own ({total * 1e3:.1f} ms in all):")
    print(
        f"  {'block':7s} {'type':28s} {'size':>4s} {'params':>7s} {'ms':>7s} {'share':>6s} {'TFLOPS':>6s}"
    )
    for name, kind, size, n_params, seconds, ops in rows:
        print(
            f"  {name:7s} {kind:28s} {size:4d} {n_params / 1e6:6.2f}M {seconds * 1e3:7.2f}"
            f" {seconds / total:6.1%} {ops / seconds / 1e12:6.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Profile one training step.")
    parser.add_argument("--model-config", default="unet")
    parser.add_argument("--dataset", default="cifar10", choices=[*IMAGE_SHAPES, *TEXT_SHAPES])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--layers", action="store_true", help="also time each UNet block")
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--flow-map", default="none", choices=["none", "shortcut", "meanflow"])
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument(
        "--set", nargs="*", default=[], help="model config overrides, e.g. attention_resolutions=[]"
    )
    args = parser.parse_args()

    trainer, shape, n_params = make_trainer(args)
    with Context(TRAINING=1):
        for _ in range(3):  # JIT capture
            trainer.step(*inputs(trainer, shape), jit=True).item()
        walls = []
        for _ in range(args.steps):
            batch = inputs(trainer, shape)
            start = time.perf_counter()
            trainer.step(*batch, jit=True).item()
            walls.append(time.perf_counter() - start)
        gpu_s, ops, mem, _ = gpu_pass(trainer, shape, jit=True)
        _, _, _, kernel_output = gpu_pass(trainer, shape, jit=False)

    wall = statistics.median(walls)
    name = " ".join([args.model_config, *args.set])
    print(f"{name} on {args.dataset}: {n_params / 1e6:.1f}M params, batch {shape[0]}")
    print(f"  wall time / step   {wall * 1e3:8.1f} ms  ({shape[0] / wall:.0f} images/s)")
    print(
        f"  GPU time / step    {gpu_s * 1e3:8.1f} ms  (host share {max(0, 1 - gpu_s / wall):.0%})"
    )
    print(f"  compute            {ops / 1e9:8.1f} GFLOP -> {ops / gpu_s / 1e12:.2f} TFLOPS")
    print(f"  memory traffic     {mem / 1e9:8.2f} GB    -> {mem / gpu_s / 1e9:.0f} GB/s")
    print(f"  device memory      {GlobalCounters.mem_used / 1e9:8.2f} GB allocated")

    rows, total, kinds = top_kernels(kernel_output, args.top)
    print(f"\nTop kernels of one step without JIT ({total * 1e3:.1f} ms in all kernels):")
    shares = ", ".join(
        f"{k}: {v / total:.0%}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])
    )
    print(f"  by kernel kind (r = reduce, E = elementwise): {shares}")
    for seconds, count, gflops, membw, name in rows:
        print(
            f"  {seconds * 1e3:7.2f} ms {seconds / total:5.1%}  x{count:<3d}"
            f" {gflops:6.0f} GFLOPS {membw:5.0f} GB/s  {name}"
        )

    if args.layers:
        with Context(TRAINING=1):
            print_layers(trainer.model, shape, args.steps)


if __name__ == "__main__":
    main()
