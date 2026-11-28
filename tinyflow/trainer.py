import json
import os
from collections.abc import Callable
from contextlib import contextmanager

import mlflow
import numpy as np
from loguru import logger
from matplotlib import pyplot as plt
from scipy.optimize import linear_sum_assignment
from tinygrad.engine.jit import TinyJit
from tinygrad.helpers import Context
from tinygrad.nn.optim import Optimizer
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save
from tinygrad.tensor import Tensor as T
from tqdm.auto import tqdm

from tinyflow.dataloader import BaseDataloader
from tinyflow.nn import BaseNeuralNetwork
from tinyflow.path import Path
from tinyflow.solver import ODESolver, uniform_time_grid
from tinyflow.time_sampler import BaseTimeSampler
from tinyflow.utils import visualize_cifar10, visualize_mnist


def clip_grad_norm(params: list[T], max_norm: float) -> T:
    """Scale the gradients so that their global L2 norm is at most max_norm. Returns the norm."""
    grads = [p.grad for p in params if p.grad is not None]
    # Realize the gradients, then the scale. Without the first, the norm kernel recomputes the
    # backward pass; without the second, every parameter update recomputes the norm.
    T.realize(*grads)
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


class BaseTrainer:
    """Training loop with MLflow logging. Subclasses set the three class attributes."""

    image_shape: tuple[int, ...]
    visualize: Callable
    output_name: str

    def __init__(
        self,
        model: BaseNeuralNetwork,
        dataloader: BaseDataloader,
        optim: Optimizer,
        loss_fn: Callable,
        path: Path,
        num_epochs: int = 10_000,
        log_interval: int = 50,
        lr_scheduler=None,
        time_sampler: BaseTimeSampler | None = None,
        gradient_accumulation_steps: int = 1,
        ema_decay: float | None = None,
        grad_clip: float | None = None,
        ot_pairing: bool = False,
        label_dropout: float = 0.1,
    ):
        self.model = model
        self.dataloader = dataloader
        self.optim = optim
        self.loss_fn = loss_fn
        self.path = path
        self.num_epochs = num_epochs
        self.log_interval = log_interval
        self.lr_scheduler = lr_scheduler
        if time_sampler is None:
            raise ValueError("Time sampler cannot be None")
        self.time_sampler = time_sampler
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.grad_clip = grad_clip
        self.ot_pairing = ot_pairing
        self.num_classes = getattr(model, "num_classes", 0)
        self.label_dropout = label_dropout
        self._losses = []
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

    def save_model(self, output_path: str = "model.safetensors"):
        safe_save(get_state_dict(self.model), output_path)
        print(f"✓ Model saved to: {output_path}")

    def save_weights(self, output_path: str):
        """Save the model. With EMA on, save the EMA weights there and the raw ones as <name>_raw."""
        if self._ema:
            stem, ext = os.path.splitext(output_path)
            self.save_model(f"{stem}_raw{ext}")
        with self.ema_weights():
            self.save_model(output_path)

    @staticmethod
    def load_model(
        model: BaseNeuralNetwork, model_path: str = "model.safetensors", strict: bool = True
    ):
        return load_state_dict(model, safe_load(model_path), strict=strict)

    def save_state(self, path: str, epochs_done: int):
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
        print(f"✓ Training state saved to: {path}")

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
        if self.lr_scheduler is not None:
            self.lr_scheduler.step(self.global_step)
        self.optim.lr.realize()
        return meta["epochs_done"]

    def train(
        self, on_epoch_end: Callable[[int], None] | None = None, start_epoch: int = 0
    ) -> BaseNeuralNetwork:
        """
        Train from start_epoch to num_epochs. on_epoch_end(epoch_idx) is called after
        each epoch. To continue a run, load_state first and pass the epochs it returns.
        """
        pbar = tqdm(range(start_epoch, self.num_epochs))
        with Context(TRAINING=1):
            for epoch_idx in pbar:
                mean_loss = self.epoch(epoch_idx)
                metrics = {"loss": mean_loss}

                # Log current learning rate
                if self.lr_scheduler is not None:
                    current_lr = self.lr_scheduler.get_lr()
                    metrics["learning_rate"] = current_lr

                # Log metrics with step for proper line chart visualization
                mlflow.log_metrics(metrics, step=epoch_idx)
                pbar.set_description(f"Loss: {mean_loss:.4f}")

                if on_epoch_end is not None:
                    on_epoch_end(epoch_idx)

        return self.model

    def plot_loss(self, prefix: str):
        fig = plt.figure(figsize=(10, 4))
        plt.plot(self._losses)
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title("Training Loss Over Time")
        plt.grid(True)
        plt.tight_layout()

        os.makedirs(prefix, exist_ok=True)
        loss_path = os.path.join(prefix, "loss_curve.png")
        plt.savefig(loss_path)
        mlflow.log_figure(fig, "loss_curve.png")
        plt.close(fig)

    def _velocity(self, x_t: T, t: T, y: T | None) -> T:
        return self.model(x_t, t) if y is None else self.model(x_t, t, y)  # pyright: ignore

    def _train_step(self, x: T, t: T, x_0: T, y: T | None = None) -> T:
        x_t, dx_t = self.path.sample(x_1=x, t=t, x_0=x_0)
        self.optim.zero_grad()
        loss = self.loss_fn(self._velocity(x_t, t, y), dx_t).backward()
        if self.grad_clip:
            clip_grad_norm(self.optim.params, self.grad_clip)
        # Realize the loss with the update. A loss.item() before optim.step() runs the
        # forward pass twice, and a loss.item() after it hangs the Metal GPU.
        return loss.realize(*self.optim.schedule_step())

    def _accumulation_step(self, x: T, t: T, x_0: T, y: T | None = None) -> T:
        x_t, dx_t = self.path.sample(x_1=x, t=t, x_0=x_0)
        if self.accumulation_step == 0:
            self.optim.zero_grad()

        # Scale the loss so that accumulated gradients average over the steps
        loss = (
            self.loss_fn(self._velocity(x_t, t, y), dx_t) / self.gradient_accumulation_steps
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

    def _ema_step(self, decay: T) -> T:
        updates = [
            e.assign(decay * e + (1 - decay) * p)
            for e, p in zip(self._ema, self.optim.params, strict=True)
        ]
        T.realize(*updates)
        return updates[0]

    def _update_ema(self):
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

    def epoch(self, epoch_idx: int | None):
        mean_loss_per_epoch = 0.0
        desc = f"Epoch {epoch_idx}" if epoch_idx is not None else ""

        for x_batch, labels in tqdm(self.dataloader, desc=desc, leave=False):
            x = T(x_batch).realize()
            t = self.time_sampler.sample(x.shape[0], 1).realize()
            x_0 = T.randn(*x.shape).realize()
            if self.ot_pairing:
                x_0 = ot_pair(x_0, x)
            y = self._train_labels(labels) if self.num_classes else None

            if self._jit_shape is None:
                self._jit_shape = x.shape

            if self.gradient_accumulation_steps > 1:
                loss = self._accumulation_step(x, t, x_0, y)
            elif x.shape == self._jit_shape:
                loss = self._jit_train_step(x, t, x_0, y)
            else:
                # The compiled step accepts one batch shape; a smaller last batch runs without JIT
                loss = self._train_step(x, t, x_0, y)

            loss_value = loss.item()
            mean_loss_per_epoch += loss_value
            self._losses.append(loss_value)

            if self.accumulation_step == 0:
                if self._ema:
                    self._update_ema()
                self.global_step += 1
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step(self.global_step)
                    self.optim.lr.realize()

        mean_loss_per_epoch = mean_loss_per_epoch / len(self.dataloader)
        if epoch_idx is not None:
            logger.info(f"Loss: {mean_loss_per_epoch:.4f}")
        return mean_loss_per_epoch

    def _train_labels(self, labels: np.ndarray) -> T:
        """Labels with a fraction label_dropout replaced by "no class", for guidance."""
        y = labels.astype(np.int32)
        y[np.random.rand(len(y)) < self.label_dropout] = self.num_classes
        return T(y).realize()

    def predict(self, cfg, solver: ODESolver):
        """Generate samples, save the snapshot figure under output_dir and log it to MLflow."""
        with Context(TRAINING=0):
            x = T.randn(cfg.training.get("n_samples", 1), *self.image_shape)
            image_path = type(self).visualize(
                x,
                solver=solver,
                time_grid=uniform_time_grid(round(1 / cfg.training.step_size)),
                num_plots=cfg.training.get("num_plots", 10),
                save_path=os.path.join(cfg.get("output_dir", "outputs"), self.output_name),
                value_range=tuple(cfg.dataset.get("value_range", [0.0, 1.0])),
            )
            mlflow.log_artifact(image_path, "generated_images")


class MNISTTrainer(BaseTrainer):
    """Trainer for MNIST and Fashion MNIST."""

    image_shape = (1, 28, 28)
    visualize = staticmethod(visualize_mnist)
    output_name = "mnist_generation.png"


class CIFAR10Trainer(BaseTrainer):
    """Trainer for CIFAR-10 dataset."""

    image_shape = (3, 32, 32)
    visualize = staticmethod(visualize_cifar10)
    output_name = "cifar10_generation.png"
