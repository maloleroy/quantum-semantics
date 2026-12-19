"""Model contracts, metric semantics, locked validation/test, LR schedule and logical epochs."""

import csv
import os
from dataclasses import replace
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
import torch

from src.data import Dataset, prepare
from src.metrics import evaluate, probability_scores, summarize
from src.models import MODEL_KINDS, ModelConfig, ModelKind, build_model
from src.storage import load_weights, read_json, save_weights
from src.training import (
    TrainConfig,
    epoch_learning_rate,
    fit,
    selected_models,
    train,
    training_order,
)
from src.training import test as score_test


def tiny_data(path: Path) -> Dataset:
    source = path / "sentences.csv"
    source.write_text(
        "\n".join(
            f"{a} sees the {b}"
            for a in ("red", "blue", "green", "white")
            for b in ("bird", "cat", "fish", "tree")
        )
    )
    return prepare(source, path, vocabulary=8, train_limit=24, validation_limit=8, test_limit=8)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_model_probabilities_and_portable_weights(kind: ModelKind, tmp_path: Path) -> None:
    torch.set_num_threads(1)
    dataset = tiny_data(tmp_path)
    config = ModelConfig(kind, dataset.size, dataset.window, rank=4)
    model = build_model(config, dataset, 11)
    context = torch.tensor(dataset.train.contexts[:4])
    expected = model(context).detach()
    torch.testing.assert_close(expected.sum(1), torch.ones(len(context), dtype=torch.float64))
    save_weights(tmp_path / "weights.npz", model)
    restored = build_model(config, dataset, 22)
    load_weights(tmp_path / "weights.npz", restored)
    torch.testing.assert_close(restored(context), expected)


def test_count_models_handle_padding_with_unigram_fallback(tmp_path: Path) -> None:
    dataset = tiny_data(tmp_path)
    bigram = build_model(ModelConfig("bigram", dataset.size, dataset.window), dataset, 11)
    unigram = build_model(ModelConfig("unigram", dataset.size, dataset.window), dataset, 11)
    padded = torch.full((2, dataset.window), -1, dtype=torch.int64)
    torch.testing.assert_close(bigram(padded), unigram(padded))


def test_sampling_success_is_not_argmax_accuracy() -> None:
    probabilities = torch.tensor([[0.6, 0.4], [0.9, 0.1]], dtype=torch.float64)
    measured = summarize(probability_scores(probabilities, torch.tensor([0, 1])))
    assert measured.success == pytest.approx(0.35)
    assert measured.accuracy == pytest.approx(0.5)
    assert measured.known_success == pytest.approx(0.1)


def test_validation_selection_and_separate_locked_test(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    dataset = tiny_data(tmp_path)
    configs = [
        ModelConfig(kind, dataset.size, dataset.window, rank=4)
        for kind in ("adaptive", "adaptive_mlp", "hamiltonian", "mlp")
    ]
    run = train(
        tmp_path / "dataset.npz", configs, TrainConfig(epochs=2, batch_size=16), [11], tmp_path
    )
    assert not (run / "test.csv").exists()
    _, records = selected_models(run)
    assert len(records) == 4
    assert score_test(run).exists()
    with pytest.raises(ValueError, match="already scored"):
        score_test(run)


def test_learning_rate_schedule_endpoints_and_validation() -> None:
    config = TrainConfig(epochs=3, learning_rate=0.003, lr_schedule="cosine", min_lr_ratio=0.1)
    assert [epoch_learning_rate(config, epoch) for epoch in range(3)] == pytest.approx(
        [0.003, 0.00165, 0.0003]
    )
    constant = replace(config, lr_schedule="constant")
    assert [epoch_learning_rate(constant, epoch) for epoch in range(3)] == [0.003] * 3
    assert epoch_learning_rate(replace(config, epochs=1), 0) == 0.003
    for invalid in (0, -1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="minimum LR ratio"):
            replace(config, min_lr_ratio=invalid)
    for epoch in (-1, 3):
        with pytest.raises(ValueError, match="outside"):
            epoch_learning_rate(config, epoch)


def test_cosine_fit_changes_updates_and_preserves_selection_lock(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    dataset = tiny_data(tmp_path)
    model = ModelConfig("mlp", dataset.size, dataset.window)
    config = TrainConfig(epochs=3, batch_size=16, learning_rate=0.01, selection="nll")
    histories: dict[str, list[dict[str, str]]] = {}
    for name, setting in (
        ("constant", config),
        ("identity", replace(config, lr_schedule="cosine", min_lr_ratio=1)),
        ("decay", replace(config, lr_schedule="cosine")),
    ):
        root = tmp_path / name
        record = fit(dataset, model, setting, 13, root)
        with (root / "history.csv").open() as file:
            history = list(csv.DictReader(file))
        histories[name] = history
        best = min(history, key=lambda row: (float(row["nll"]), -float(row["success"])))
        assert int(best["epoch"]) == record["selected_epoch"]
        assert float(best["nll"]) == pytest.approx(record["validation"]["nll"])
        assert history[-1]["next_epoch_learning_rate"] == ""
        assert not (root / "test.csv").exists()
        metadata = read_json(root / "fit.json")
        assert metadata["training"] == {
            "epochs": 3,
            "batch_size": 16,
            "learning_rate": 0.01,
            "selection": "nll",
            "lr_schedule": setting.lr_schedule,
            "min_lr_ratio": setting.min_lr_ratio,
            "epoch_examples": None,
        }
    assert histories["constant"] == histories["identity"]
    with (
        np.load(tmp_path / "constant/weights.npz") as a,
        np.load(tmp_path / "identity/weights.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    assert [
        float(row["next_epoch_learning_rate"]) for row in histories["decay"][:-1]
    ] == pytest.approx([0.01, 0.0055, 0.001])
    assert histories["constant"][1]["nll"] == histories["decay"][1]["nll"]
    assert histories["constant"][2]["nll"] != histories["decay"][2]["nll"]


def test_logical_epoch_sampling_preserves_full_order_and_refreshes_pool() -> None:
    settings = TrainConfig(epochs=3)
    original, default, explicit = (np.random.default_rng(17) for _ in range(3))
    for _ in range(3):
        expected = original.permutation(20)
        np.testing.assert_array_equal(training_order(settings, 20, default), expected)
        np.testing.assert_array_equal(
            training_order(replace(settings, epoch_examples=20), 20, explicit), expected
        )
    rng = np.random.default_rng(17)
    sampled = [training_order(replace(settings, epoch_examples=7), 20, rng) for _ in range(3)]
    assert all(len(ids) == len(np.unique(ids)) == 7 for ids in sampled)
    assert len(np.unique(np.concatenate(sampled))) > 7
    assert all(np.all((ids >= 0) & (ids < 20)) for ids in sampled)
    with pytest.raises(ValueError, match="positive"):
        replace(settings, epoch_examples=0)
    with pytest.raises(ValueError, match="exceed"):
        training_order(replace(settings, epoch_examples=21), 20, rng)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_logical_epoch_executes_final_partial_batch_and_scores_full_validation(
    tmp_path: Path, device: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        assert os.environ.get("QCSE_REQUIRE_CUDA") != "1"
        pytest.skip("CUDA logical epochs run on the DGX")
    torch.set_num_threads(1)
    dataset = tiny_data(tmp_path)
    config = ModelConfig("adaptive", dataset.size, dataset.window, rank=3, recent_window=2)
    settings = TrainConfig(
        epochs=1, batch_size=3, learning_rate=0.03, selection="nll", epoch_examples=5
    )
    fit(dataset, config, settings, 11, tmp_path / "fit", device)
    with (tmp_path / "fit/history.csv").open() as file:
        history = list(csv.DictReader(file))
    assert history[0]["next_epoch_examples"] == "5"
    assert history[0]["next_epoch_cumulative_unique_examples"] == "5"
    assert history[1]["next_epoch_examples"] == ""
    model = build_model(config, dataset, 11, device)
    parameters = [p for p in model.parameters() if p.requires_grad]

    class Stepper(Protocol):
        def zero_grad(self) -> None: ...
        def step(self) -> None: ...

    optimizer = cast(Stepper, torch.optim.Adam(parameters, lr=0.03))
    ids = np.random.default_rng(11).permutation(len(dataset.train.targets))[:5]
    for batch in (ids[:3], ids[3:]):
        optimizer.zero_grad()
        contexts = torch.tensor(dataset.train.contexts[batch], device=device)
        targets = torch.tensor(dataset.train.targets[batch], device=device)
        probabilities = model(contexts)
        loss = (
            -probabilities[torch.arange(len(batch), device=device), targets]
            .clamp_min(1e-30)
            .log()
            .mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5)
        optimizer.step()
    expected, _ = evaluate(model, dataset.validation, 3)
    assert float(history[1]["nll"]) == pytest.approx(expected.nll, abs=1e-12)
    assert float(history[1]["success"]) == pytest.approx(expected.success, abs=1e-12)
    with pytest.raises(ValueError, match="exceed"):
        fit(dataset, config, TrainConfig(epoch_examples=25), 11, tmp_path / "invalid", device)
    assert not (tmp_path / "invalid").exists()
