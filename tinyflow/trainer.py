import json
import os
from collections.abc import Callable
from contextlib import contextmanager

import numpy as np
from loguru import logger
from scipy.optimize import linear_sum_assignment
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import Context
from tinygrad.nn.optim import Optimizer
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save
from tinygrad.tensor import Tensor as T
from tqdm.auto import tqdm

from tinyflow.flow_map import FlowMapObjective
from tinyflow.losses import mse
from tinyflow.nn import BaseNeuralNetwork
from tinyflow.path import OptimalTransportPath, Path
from tinyflow.time_sampler import BaseTimeSampler, UniformTimeSampler


def clip_grad_norm(params: list[T], max_norm: float, *extra: T) -> T:
    """Scale the gradients so that their global L2 norm is at most max_norm. Returns the norm."""
    grads = [p.grad for p in params if p.grad is not None]
    # Realize the gradients (and any attached scalar loss), then the scale. Without the first,
    # the norm kernel recomputes the backward pass (or hits assign-graph cycles if loss is
    # realized later with optim.schedule_step()); without the second, every update recomputes norm.
    T.realize(*grads, *extra)
    norm = T.stack(*[g.square().sum() for g in grads]).sum().sqrt()
    scale = (max_norm / (norm + 1e-6)).minimum(1.0).realize()
    for p in params:
        if p.grad is not None:
            p.grad = p.grad * scale
    return norm


def ot_pair(x_0: T, x_1: T) -> T:
    """Reorder the noise x_0 so that the pairs (x_0[i], x_1[i]) have the least total squared distance."""
    # The squared norms add a constant to each row and column, so they do not change the pairing
    cost = -(x_1.flatten(1) @ x_0.flatten(1).T)
    _, cols = linear_sum_assignment(cost.numpy())
    return x_0[T(cols)].realize()


class Trainer:
    """
    Modality-agnostic flow-matching training engine.

    Owns JIT-compiled optimization steps, gradient clipping, gradient accumulation,
    minibatch OT pairing, EMA weight tracking, and bit-exact resumable training state.
    Observability (MLflow, logging cadence, plotting) is injected via on_epoch_end.
    """

    def __init__(
        self,
        model: BaseNeuralNetwork,
        optim: Optimizer,
        path: Path | None = None,
        time_sampler: BaseTimeSampler | None = None,
        loss_fn: Callable = mse,
        lr_scheduler=None,
        gradient_accumulation_steps: int = 1,
        ema_decay: float | None = None,
        grad_clip: float | None = None,
        ot_pairing: bool = False,
        label_dropout: float = 0.1,
        sample_prior: Callable[[tuple[int, ...]], T] | None = None,
        objective: FlowMapObjective | None = None,
    ):
        self.model = model
        self.optim = optim
        self.loss_fn = loss_fn
        self.path = path if path is not None else OptimalTransportPath()
        self.lr_scheduler = lr_scheduler
        self.time_sampler = time_sampler if time_sampler is not None else UniformTimeSampler()
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.grad_clip = grad_clip
        self.ot_pairing = ot_pairing
        self.num_classes = getattr(model, "num_classes", 0)
        self.label_dropout = label_dropout
        self.sample_prior = sample_prior or (lambda shape: T.randn(*shape))
        self.objective = objective
        self.losses: list[float] = []
        self.global_step = 0
        self.accumulation_step = 0
        self._jit_train_step = TinyJit(self._train_step)
        self._jit_shape = None

        # Lazy random init gives different values when it is realized later, after other
        # random draws. Realize it here so that the initial weights do not depend on options.
        T.realize(*optim.params)

        # The scheduler sets the learning rate of the step about to run, starting with step 0
        if lr_scheduler is not None:
            lr_scheduler.step(0)
            optim.lr.realize()

        self.ema_decay = ema_decay or 0.0
        self._ema_steps = 0
        self._ema = [T(p.numpy()) for p in optim.params] if ema_decay else []
        self._jit_ema_step = TinyJit(self._ema_step)
        self._ema_active = False

    def save_weights(self, output_path: str) -> None:
        """Save model weights. With EMA on, save EMA weights there and raw weights as <name>_raw."""
        if self._ema:
            stem, ext = os.path.splitext(output_path)
            self.model.save_weights(f"{stem}_raw{ext}")
        with self.ema_weights():
            self.model.save_weights(output_path)

    def save_state(self, path: str, epochs_done: int) -> None:
        """
        Save all that training needs to continue after epochs_done epochs: the weights,
        the optimizer, the EMA weights, the step counters and the random state.
        """
        if self._ema_active:
            raise RuntimeError("Cannot save training state while EMA weights are active")
        tensors = {f"model.{k}": v for k, v in get_state_dict(self.model).items()}
        optim = get_state_dict(self.optim)
        tensors |= {f"optim.{k}": v for k, v in optim.items() if not k.startswith("params.")}
        tensors |= {f"ema.{i}": e for i, e in enumerate(self._ema)}
        if self.accumulation_step > 0:
            for i, p in enumerate(self.optim.params):
                if p.grad is not None:
                    tensors[f"grad.{i}"] = p.grad.contiguous()
        for device, seed in T._device_seeds.items():
            tensors[f"rng_seed.{device}"] = seed
            tensors[f"rng_counter.{device}"] = T._device_rng_counters[device]
        _, key, pos, has_gauss, cached_gauss = np.random.get_state()
        tensors["np_rng_key"] = T(key)
        meta = {
            "epochs_done": epochs_done,
            "global_step": self.global_step,
            "ema_steps": self._ema_steps,
            "accumulation_step": self.accumulation_step,
            "tinygrad_seed": T._seed,
            "np_rng": [pos, has_gauss, cached_gauss],
        }
        safe_save(tensors, path, {"state": json.dumps(meta)})
        logger.info(f"Training state saved to: {path}")

    def load_state(self, path: str) -> int:
        """Load a file from save_state. Returns the number of epochs done."""
        tensors = safe_load(path)
        with open(path, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        meta = json.loads(header["__metadata__"]["state"])

        def part(prefix: str) -> dict[str, T]:
            return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}

        load_state_dict(self.model, part("model."), verbose=False)
        load_state_dict(self.optim, part("optim."), strict=False, verbose=False)
        if len(part("ema.")) != len(self._ema):
            raise ValueError(
                f"{path} has {len(part('ema.'))} EMA tensors, the trainer {len(self._ema)}"
            )
        for i, e in enumerate(self._ema):
            e.assign(part("ema.")[str(i)].to(e.device)).realize()

        T._seed = meta["tinygrad_seed"]
        T._device_seeds = {d: t.to(d).contiguous().realize() for d, t in part("rng_seed.").items()}
        T._device_rng_counters = {
            d: t.to(d).contiguous().realize() for d, t in part("rng_counter.").items()
        }
        np.random.set_state(("MT19937", tensors["np_rng_key"].numpy(), *meta["np_rng"]))

        self.global_step = meta["global_step"]
        self._ema_steps = meta["ema_steps"]
        self.accumulation_step = meta["accumulation_step"]
        saved_grads = part("grad.")
        for i, p in enumerate(self.optim.params):
            if str(i) in saved_grads:
                p.grad = saved_grads[str(i)].to(p.device).contiguous().realize()
            else:
                p.grad = None
        if self.lr_scheduler is not None:
            self.lr_scheduler.step(self.global_step)
        self.optim.lr.realize()
        return meta["epochs_done"]

    def _velocity(self, x_t: T, t: T, cond: T | None) -> T:
        return self.model(x_t, t) if cond is None else self.model(x_t, t, cond)  # pyright: ignore

    def _compute_loss(self, x: T, t: T, x_0: T, cond: T | None, d: T | None) -> T:
        if self.objective is not None:
            assert d is not None, "flow map objective requires step-size tensor d"
            return self.objective.loss(self.model, self.path, x, t, d, x_0, cond, self.loss_fn)
        x_t, dx_t = self.path.sample(x_1=x, t=t, x_0=x_0)
        return self.loss_fn(self._velocity(x_t, t, cond), dx_t)

    def _train_step(self, x: T, t: T, x_0: T, cond: T | None = None, d: T | None = None) -> T:
        self.optim.zero_grad()
        loss = self._compute_loss(x, t, x_0, cond, d).backward()
        if self.grad_clip:
            clip_grad_norm(self.optim.params, self.grad_clip, loss)
            T.realize(*self.optim.schedule_step())
            return loss
        # Realize the loss with the update. A loss.item() before optim.step() runs the
        # forward pass twice, and a loss.item() after it hangs the Metal GPU.
        return loss.realize(*self.optim.schedule_step())

    def _accumulation_step(
        self, x: T, t: T, x_0: T, cond: T | None = None, d: T | None = None
    ) -> T:
        if self.accumulation_step == 0:
            self.optim.zero_grad()

        # Scale the loss so that accumulated gradients average over the steps
        loss = (
            self._compute_loss(x, t, x_0, cond, d) / self.gradient_accumulation_steps
        ).backward()
        self.accumulation_step += 1
        if self.accumulation_step >= self.gradient_accumulation_steps:
            self.accumulation_step = 0
            if self.grad_clip:
                clip_grad_norm(self.optim.params, self.grad_clip)
            loss.realize(*self.optim.schedule_step())
        else:
            loss.realize(*[p.grad for p in self.optim.params if p.grad is not None])
        return loss * self.gradient_accumulation_steps

    def step(
        self, x: T, t: T, x_0: T, cond: T | None = None, d: T | None = None, *, jit: bool = True
    ) -> T:
        """Run one forward + backward + optimizer (or accumulation) step and return the loss."""
        if self._jit_shape is None:
            self._jit_shape = x.shape
        if self.gradient_accumulation_steps > 1:
            return self._accumulation_step(x, t, x_0, cond, d)
        if jit and x.shape == self._jit_shape:
            return self._jit_train_step(x, t, x_0, cond, d)
        # The compiled step accepts one batch shape; other shapes or jit=False run directly
        return self._train_step(x, t, x_0, cond, d)

    def _ema_step(self, decay: T) -> T:
        updates = [
            e.assign(decay * e + (1 - decay) * p)
            for e, p in zip(self._ema, self.optim.params, strict=True)
        ]
        T.realize(*updates)
        return updates[0]

    def _update_ema(self) -> None:
        # A low decay in the first steps keeps the random initial weights out of the average
        decay = min(self.ema_decay, (1 + self._ema_steps) / (10 + self._ema_steps))
        self._jit_ema_step(T([decay]).contiguous().realize())
        self._ema_steps += 1

    @contextmanager
    def ema_weights(self):
        """
        Put the EMA weights into the model inside the block. Does nothing when EMA is off
        or the EMA weights are already in the model.
        """
        if not self._ema or self._ema_active:
            yield
            return
        raw = [p.numpy() for p in self.optim.params]
        T.realize(*[p.assign(e) for p, e in zip(self.optim.params, self._ema, strict=True)])
        self._ema_active = True
        try:
            yield
        finally:
            self._ema_active = False
            T.realize(*[p.assign(T(r)) for p, r in zip(self.optim.params, raw, strict=True)])

    def _train_labels(self, labels: np.ndarray) -> T:
        """Labels with a fraction label_dropout replaced by "no class", for guidance."""
        y = labels.astype(np.int32)
        y[np.random.rand(len(y)) < self.label_dropout] = self.num_classes
        return T(y).realize()

    def epoch(self, dataloader, epoch_idx: int | None = None, *, progress: bool = False) -> float:
        """Run one full pass over dataloader and return the mean loss."""
        mean_loss = 0.0
        batches = dataloader
        if progress and len(dataloader) > 1:
            desc = f"Epoch {epoch_idx}" if epoch_idx is not None else ""
            batches = tqdm(dataloader, desc=desc, leave=False)

        for x_batch, cond_batch in batches:
            x = T(x_batch).realize()
            if self.objective is not None:
                t, d = self.objective.sample_times(self.time_sampler, int(x.shape[0]))
            else:
                t = self.time_sampler.sample(int(x.shape[0]), 1).realize()
                d = None
            x_0 = self.sample_prior(tuple(int(dim) for dim in x.shape)).realize()
            if self.ot_pairing:
                x_0 = ot_pair(x_0, x)
            if cond_batch is None:
                cond = None
            elif self.num_classes:
                cond = self._train_labels(cond_batch)
            elif getattr(self.model, "accepts_cond", False) or (
                self.objective is not None and getattr(self.objective, "accepts_cond", False)
            ):
                cond = T(cond_batch).realize()
            else:
                cond = None

            loss_value = self.step(x, t, x_0, cond, d).item()
            mean_loss += loss_value
            self.losses.append(loss_value)

            if self.accumulation_step == 0:
                if self._ema:
                    self._update_ema()
                self.global_step += 1
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step(self.global_step)
                    self.optim.lr.realize()

        return mean_loss / len(dataloader)

    def train(
        self,
        dataloader,
        num_epochs: int,
        *,
        start_epoch: int = 0,
        on_epoch_end: Callable[[int, dict[str, float]], None] | None = None,
        progress: bool = False,
    ) -> list[dict[str, float]]:
        """
        Train from start_epoch to num_epochs, returning per-epoch metrics.

        on_epoch_end(epoch_idx, metrics) is called after each epoch. To continue a run,
        call load_state first and pass the epoch count it returns as start_epoch.
        """
        history: list[dict[str, float]] = []
        epochs = range(start_epoch, num_epochs)
        pbar = tqdm(epochs) if progress else None
        iterator = pbar if pbar is not None else epochs

        with Context(TRAINING=1):
            for epoch_idx in iterator:
                mean_loss = self.epoch(dataloader, epoch_idx, progress=progress)
                metrics: dict[str, float] = {"loss": mean_loss}
                if self.lr_scheduler is not None:
                    metrics["learning_rate"] = self.lr_scheduler.get_lr()
                history.append(metrics)

                if pbar is not None:
                    pbar.set_description(f"Loss: {mean_loss:.4f}")
                if on_epoch_end is not None:
                    on_epoch_end(epoch_idx, metrics)

        return history
