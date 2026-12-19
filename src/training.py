"""Model fitting, validation selection, NPZ checkpoints and locked held-out scoring."""

import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Protocol, TypedDict, cast

import numpy as np
import torch

from .data import Dataset, IntArray
from .device import device_metadata, execution_device, synchronize
from .metrics import Metrics, evaluate
from .models import ModelConfig, ModelKind, WordModel, build_model
from .storage import (
    Array,
    fingerprint,
    load_weights,
    new_directory,
    read_json,
    save_arrays,
    save_weights,
    write_csv,
    write_json,
)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 0.001
    selection: Literal["nll", "success"] = "nll"
    lr_schedule: Literal["constant", "cosine"] = "constant"
    min_lr_ratio: float = 0.1
    epoch_examples: int | None = None

    def __post_init__(self) -> None:
        if min(self.epochs, self.batch_size, self.learning_rate) <= 0:
            raise ValueError("Training budgets and learning rate must be positive")
        if self.lr_schedule not in {"constant", "cosine"} or not 0 < self.min_lr_ratio <= 1:
            raise ValueError("Use a constant/cosine schedule and a minimum LR ratio in (0, 1]")
        if self.epoch_examples is not None and self.epoch_examples < 1:
            raise ValueError("Epoch example budget must be positive")


def training_order(training: TrainConfig, count: int, rng: np.random.Generator) -> IntArray:
    """Shuffle without replacement, optionally sampling a fixed-size logical epoch."""
    size = count if training.epoch_examples is None else training.epoch_examples
    if not 0 < size <= count:
        raise ValueError("Epoch example budget must not exceed the training pool")
    return rng.permutation(count)[:size]


def epoch_learning_rate(training: TrainConfig, epoch: int) -> float:
    """Rate for zero-based training epoch; cosine reaches its floor on the last epoch."""
    if not 0 <= epoch < training.epochs:
        raise ValueError("Training epoch is outside the declared budget")
    if training.lr_schedule == "constant" or training.epochs == 1:
        return training.learning_rate
    fraction = (1 + math.cos(math.pi * epoch / (training.epochs - 1))) / 2
    return training.learning_rate * (training.min_lr_ratio + (1 - training.min_lr_ratio) * fraction)


class FitRecord(TypedDict):
    name: str
    model: dict[str, object]
    seed: int
    selected_epoch: int
    validation: dict[str, object]
    weights_sha256: str
    trainable_parameters: int
    protocol: str


class ModelRecord(TypedDict):
    kind: ModelKind
    size: int
    window: int
    layers: int
    ancilla_size: int
    rank: int
    recent_window: int
    freeze_core: bool


class _Optimizer(Protocol):
    param_groups: list[dict[str, object]]

    def zero_grad(self) -> None: ...
    def step(self) -> None: ...


def model_config(value: object) -> ModelConfig:
    return ModelConfig(**cast(ModelRecord, value))


def selection_key(metrics: Metrics, criterion: str) -> tuple[float, float]:
    return (
        (metrics.success, -metrics.nll)
        if criterion == "success"
        else (-metrics.nll, metrics.success)
    )


def fit(
    dataset: Dataset,
    config: ModelConfig,
    training: TrainConfig,
    seed: int,
    output: Path,
    device: str | torch.device = "cpu",
    *,
    progress: bool = False,
) -> FitRecord:
    target_device = execution_device(device)
    synchronize(target_device)
    started = time.monotonic()
    if training.epoch_examples is not None and training.epoch_examples > len(dataset.train.targets):
        raise ValueError("Epoch example budget must not exceed the training pool")
    model = build_model(config, dataset, seed, target_device)
    output.mkdir()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = (
        cast(
            _Optimizer,
            torch.optim.Adam(
                parameters, lr=training.learning_rate, fused=target_device.type == "cuda"
            ),
        )
        if parameters
        else None
    )
    # Keep training data resident so each optimizer step avoids host/device copies.
    source: Array = dataset.train.contexts
    if (
        target_device.type == "cuda"
        and source.size
        and source.min() >= -1
        and source.max() <= 32767
    ):
        source = source.astype(np.int16)
    contexts = torch.as_tensor(source, device=target_device)
    del source
    targets = torch.as_tensor(dataset.train.targets, device=target_device)
    rng = np.random.default_rng(seed)
    seen = np.zeros(len(dataset.train.targets), dtype=np.bool_)
    best: dict[str, torch.Tensor] = {}
    best_arrays: dict[str, Array] = {}
    best_key, best_epoch = (-float("inf"), -float("inf")), 0
    rows: list[dict[str, object]] = []
    validation = Metrics(0, 0, float("inf"), None, None, None, 0, 0)
    for epoch in range((training.epochs if optimizer is not None else 0) + 1):
        measured, validation_arrays = evaluate(model, dataset.validation, training.batch_size)
        rows.append({"epoch": epoch, **measured.row()})
        if progress:
            print(
                f"{output.name} epoch {epoch}/{training.epochs} validation NLL "
                f"{measured.nll:.6f}, sampling {measured.success:.2%}, "
                f"argmax {measured.accuracy:.2%}",
                flush=True,
            )
        if selection_key(measured, training.selection) > best_key:
            best_key, best_epoch, validation = (
                selection_key(measured, training.selection),
                epoch,
                measured,
            )
            best_arrays = validation_arrays
            for name, value in model.state_dict().items():
                if name in best:
                    best[name].copy_(value)
                else:
                    best[name] = value.clone()
        if epoch == training.epochs or optimizer is None:
            break
        rate = epoch_learning_rate(training, epoch)
        for group in optimizer.param_groups:
            group["lr"] = rate
        rows[-1]["next_epoch_learning_rate"] = rate
        indices = training_order(training, len(dataset.train.targets), rng)
        seen[indices] = True
        rows[-1]["next_epoch_examples"] = len(indices)
        rows[-1]["next_epoch_cumulative_unique_examples"] = int(seen.sum())
        order = torch.tensor(indices, device=target_device)
        model.train()
        total = torch.zeros((), dtype=torch.float64, device=target_device)
        for start in range(0, len(order), training.batch_size):
            ids = order[start : start + training.batch_size]
            optimizer.zero_grad()
            correct = model.target_probabilities(contexts[ids].long(), targets[ids])
            loss = -correct.clamp_min(1e-30).log().mean()
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            optimizer.step()
            total += loss.detach() * len(ids)
        rows[-1]["next_epoch_online_loss"] = float(total) / len(order)
    model.load_state_dict(best)
    del best, contexts, targets, optimizer
    save_weights(output / "weights.npz", model)
    write_csv(output / "history.csv", rows)
    save_arrays(output / "validation.npz", best_arrays)
    train_metrics, _ = evaluate(model, dataset.train, training.batch_size)
    record: FitRecord = {
        "name": output.name,
        "model": cast(dict[str, object], asdict(config)),
        "seed": seed,
        "selected_epoch": best_epoch,
        "validation": validation.row(),
        "weights_sha256": fingerprint(output / "weights.npz"),
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "protocol": model.protocol,
    }
    synchronize(target_device)
    write_json(
        output / "fit.json",
        {
            **record,
            "training": asdict(training),
            "selected_training": train_metrics.row(),
            "seconds": time.monotonic() - started,
            **device_metadata(target_device),
        },
    )
    print(
        f"{output.name}: validation sample success {validation.success:.2%}; "
        f"argmax {validation.accuracy:.2%}; NLL {validation.nll:.4f}; epoch {best_epoch}",
        flush=True,
    )
    return record


def train(
    dataset_path: Path,
    models: list[ModelConfig],
    training: TrainConfig,
    seeds: list[int],
    root: Path,
    device: str | torch.device = "cpu",
    *,
    progress: bool = False,
) -> Path:
    if not models or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Need models and distinct seeds")
    if len({model.kind for model in models}) != len(models):
        raise ValueError("Use a separate run for duplicate model kinds/configurations")
    target_device = execution_device(device)
    output = new_directory(root, "run")
    snapshot = output / "dataset.npz"
    shutil.copyfile(dataset_path, snapshot)
    dataset = Dataset.load(snapshot)
    source = Path(__file__).parent
    hashes = {path.name: fingerprint(path) for path in source.glob("*.py")}
    settings: dict[str, object] = {
        "dataset_sha256": fingerprint(output / "dataset.npz"),
        "source_sha256": hashes,
        "training": asdict(training),
        "torch": torch.__version__,
        "numpy": np.__version__,
        **device_metadata(target_device),
    }
    write_json(output / "run.json", settings)
    records = [
        fit(
            dataset,
            config,
            training,
            seed,
            output / f"{config.kind}-s{seed}",
            target_device,
            progress=progress,
        )
        for config in models
        for seed in seeds
    ]
    write_json(output / "selection.json", {**settings, "fits": records})
    print(f"Selection locked: {output}. Test has not been scored.", flush=True)
    return output


def selected_models(run: Path) -> tuple[Dataset, list[FitRecord]]:
    selection = read_json(run / "selection.json")
    if fingerprint(run / "dataset.npz") != selection["dataset_sha256"]:
        raise ValueError("Dataset changed after selection")
    hashes = cast(dict[str, str], selection["source_sha256"])
    for name, expected in hashes.items():
        if fingerprint(Path(__file__).with_name(name)) != expected:
            raise ValueError("Model source changed after selection; use the matching checkout")
    records = cast(list[FitRecord], selection["fits"])
    for record in records:
        if fingerprint(run / record["name"] / "weights.npz") != record["weights_sha256"]:
            raise ValueError("Weights changed after selection")
    return Dataset.load(run / "dataset.npz"), records


def test(run: Path, device: str | torch.device = "cpu") -> Path:
    target_device = execution_device(device)
    if (run / "test.csv").exists():
        raise ValueError("Test already scored; inspect test.csv instead of rescoring")
    dataset, records = selected_models(run)
    rows: list[dict[str, object]] = []
    for record in records:
        config = model_config(record["model"])
        model = build_model(config, dataset, record["seed"], target_device)
        initial, initial_arrays = evaluate(model, dataset.test)
        load_weights(run / record["name"] / "weights.npz", model)
        measured, arrays = evaluate(model, dataset.test)
        arrays.update({"initial_" + name: value for name, value in initial_arrays.items()})
        save_arrays(run / record["name"] / "test.npz", arrays)
        rows.append(
            {
                "fit": record["name"],
                "protocol": model.protocol,
                **measured.row(),
                "initial_success": initial.success,
                "initial_accuracy": initial.accuracy,
                "initial_nll": initial.nll,
            }
        )
    write_csv(run / "test.csv", rows)
    write_json(
        run / "test.json",
        {
            "selection_sha256": fingerprint(run / "selection.json"),
            "fits": len(records),
            "count": len(dataset.test.targets),
            **device_metadata(target_device),
        },
    )
    return run / "test.csv"


def load_predictor(
    run: Path, name: str, device: str | torch.device = "cpu"
) -> tuple[Dataset, WordModel]:
    dataset, records = selected_models(run)
    matches = [record for record in records if record["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Unknown fit {name}")
    record = matches[0]
    model = build_model(model_config(record["model"]), dataset, record["seed"], device)
    load_weights(run / name / "weights.npz", model)
    return dataset, model
