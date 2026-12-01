# AGENTS.md

Guidance for coding and research agents working in `tinyflow` (flow matching in `tinygrad`).

## Verification Bar

Before finishing any code change, run and pass all four checks:

```bash
uv run pytest tests/ -v --tb=short --color=yes   # use DEV=CPU if Metal is sandboxed
uv run ruff check tinyflow/ tests/ scripts/ experiments/
uv run ruff format --check tinyflow/ tests/ scripts/ experiments/
uv run pyright tinyflow/
```

## Tinygrad & Metal Invariants

These prevent silent miscompilations, GPU hangs, and order-of-magnitude slowdowns on Apple Silicon:

- **Joint loss + optimizer realization:** Call `loss.realize(*self.optim.schedule_step())` inside `_train_step`. Calling `loss.item()` before `optim.step()` runs forward twice; calling it after hangs Metal.
- **Gradient clipping realization:** Realize all gradients before computing the global norm, and realize the clip scale before multiplying grads (see `clip_grad_norm` in `tinyflow/trainer.py`).
- **Upsampling backward fusion:** Place `.contiguous().contiguous_backward()` after broadcast/expand ops feeding `Conv2d` (see `Upsample` in `tinyflow/nn_utils/conv.py`); otherwise `conv2d` backward fuses with the 2×2 sum-reduce (~9× slower).
- **JIT buffer discipline:** Pass realized real buffers (not virtual ops like `T.arange`) into `TinyJit`. Clone buffers owned by stateful objects mutated with `.assign()` (e.g., `GuidedVelocity.set_labels`) and clone cached-JIT outputs on return from `ODESolver.solve`.
- **BEAM safety:** Run sampling, FID evaluation, and numerical checks with `BEAM=0` (cached `BEAM=2` kernels previously miscompiled `SelfAttention`). For new architectures or kernel changes, verify `BEAM=0` vs `BEAM=2` parity before trusting `BEAM=2`.
- **Metal channel heuristic:** At `BEAM=0`, `256`-channel `4×4` convs hit a ~275 GFLOPS cliff in tinygrad; `192` or `384` channels run at ~4 TFLOPS. Profile new architectures with `experiments/profile_step.py --layers`.
- **Single GPU run:** Run one Metal training process at a time, launched by the user (concurrent Metal trainings have triggered system freezes). Set `MLFLOW_TRACKING_URI=http://rivendell:5000` when logging to the Rivendell server.

## Engineering & Research Contract

- **Vertical-slice wiring:** When adding or changing a model, dataset, or training option, wire it end-to-end across `tinyflow/`, `scripts/_common.py`, `scripts/train.py`, `scripts/generate.py`, `scripts/fid.py`, `experiments/profile_step.py`, and add a functional unit test (verifying gradients, outputs, or behavior—not shapes alone).
- **Paper-diff before ablation:** Before implementing or ablating a technique from a paper (architecture block, conditioning, loss, schedule, sampler), verify our baseline block, initialization, loss scaling, and schedule line-by-line against the reference paper.
- **Probe before long runs:** Validate LR stability, loss drop, and gradient norm with a ~100-step probe before launching multi-hour training. Save Optuna sweeps for cheap inference-time search or late-stage polish after the architecture is locked.
- **Naming & configs:** Name model classes by architecture (e.g., `UNet`, `MLPNetwork`), keeping version numbers out of class names. Keep `configs/model/` to clean architecture/size presets; pass orthogonal toggles (`model.num_classes`, `model.dropout`, `dataset.hflip`) via CLI overrides or `configs/experiment/`.
- **Error handling:** Catch and log errors at script entry points (`@logger.catch(reraise=True)`); let library functions in `tinyflow/` raise directly.

## Reference Pointers

- **`README.md`** — CLI usage for `scripts/train.py`, `scripts/generate.py`, `scripts/fid.py`, Hydra config groups, and dataset setup.
- **`.tasklist`** — Active research backlog, recorded CIFAR-10 FID/KID benchmarks, and past debugging findings. Read before proposing experiments or repeating completed ablations.
- **`experiments/profile_step.py`** — Per-step and `--layers` GPU profiling (TFLOPS, memory traffic, slow kernels). Run whenever modifying model layers or tuning throughput.
- **`tinyflow/trainer.py`** — Canonical patterns for `TinyJit`, EMA swapping, gradient clipping, and bit-exact resumable state (`save_state` / `load_state`).
