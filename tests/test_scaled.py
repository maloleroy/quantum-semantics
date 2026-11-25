from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from src.data import prepare
from src.models import ModelConfig, build_model
from src.quantum import ansatz, seed_random
from src.scaled import QCSEHead, word_measurement


def test_conditional_qcse_matches_reference_gate_order() -> None:
    seed_random(11)
    head = QCSEHead(8, 3, 8)
    inputs = torch.randn(3, 16, dtype=torch.complex128)
    states = inputs / inputs.abs().square().sum(1, keepdim=True).sqrt()
    features = torch.randn(3, 8, dtype=torch.float64)
    weights = cast(Tensor, head.weights(features)).reshape(3, 3, -1)
    actual = head(states, features)
    expected = torch.cat(
        [
            word_measurement(ansatz(row[None], weight), 8)
            for row, weight in zip(states, weights, strict=True)
        ]
    )
    torch.testing.assert_close(actual, expected)


def test_matched_gate_controls_share_initialization_and_learn(
    tmp_path: Path, sentence_source: Path
) -> None:
    dataset = prepare(
        sentence_source,
        tmp_path,
        vocabulary=8,
        window=8,
        train_limit=24,
        validation_limit=8,
        test_limit=8,
    )
    configs = [
        ModelConfig(kind, 8, 8, parameter_budget=5000)
        for kind in ("scaled_gate_fixed", "scaled_gate", "scaled_gate_context")
    ]
    models = [build_model(config, dataset, seed=11) for config in configs]
    contexts = torch.tensor(dataset.train.contexts)
    fixed, learned, conditioned = (model(contexts) for model in models)
    torch.testing.assert_close(fixed, learned, rtol=0, atol=0)
    torch.testing.assert_close(conditioned, learned, rtol=0, atol=0)
    targets = torch.tensor(dataset.train.targets)
    (-conditioned.log()[torch.arange(len(targets)), targets].mean()).backward()
    parameters = dict(models[2].named_parameters())
    for name in ("head.context_gates.weight", "head.angles.weight", "controller.tokens"):
        grad = parameters[name].grad
        assert grad is not None and grad.isfinite().all() and grad.abs().max() > 0
