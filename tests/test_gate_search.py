from pathlib import Path

import pytest
import torch

from src.data import prepare
from src.gate_search import GATE_MENU, menu_operators, menu_unitaries, pair_action, reset_branches
from src.models import GateSearchModel, ModelConfig, build_model
from src.quantum import cnot, rotate, seed_random


def test_menu_limits_and_batched_wire_order() -> None:
    seed_random(11)
    operators = menu_operators()
    angles = torch.randn(len(GATE_MENU), 3, dtype=torch.float64)
    choices = torch.eye(len(GATE_MENU), dtype=torch.float64)
    gates = menu_unitaries(angles, choices, operators)
    states = torch.randn(3, 2, 8, dtype=torch.complex128)
    for index, axis in enumerate(("x", "y", "z"), 1):
        actual = pair_action(states, gates[index], 2, 0)
        expected = rotate(states.reshape(-1, 8), 2, angles[index, index - 1], axis)
        torch.testing.assert_close(actual, expected.reshape_as(states))
    for index, control, target in ((5, 0, 2), (6, 2, 0)):
        expected = cnot(states.reshape(-1, 8), control, target)
        torch.testing.assert_close(
            pair_action(states, gates[index], 2, 0), expected.reshape_as(states)
        )
    torch.testing.assert_close(gates[0], operators[0])
    torch.testing.assert_close(gates[4], operators[4])
    soft = menu_unitaries(
        angles, angles.new_full((len(angles), len(GATE_MENU)), 1 / len(GATE_MENU)), operators
    )
    torch.testing.assert_close(soft.mH @ soft, operators[0].expand_as(soft))


def test_exact_reset_retains_born_weights_and_reuses_ancilla() -> None:
    # sqrt(0.25)|00> + sqrt(0.75)|10>. On outcome one, flip the word bit.
    states = torch.tensor([[[0.5, 0, 3**0.5 / 2, 0]]], dtype=torch.complex128)
    angles = torch.tensor([0, torch.pi], dtype=torch.float64)
    branches = reset_branches(states, 0, angles)
    expected = torch.tensor([[[0.25, 0, 0, 0], [0, 0.75, 0, 0]]], dtype=torch.float64)
    torch.testing.assert_close(branches.abs().square(), expected)
    reused = pair_action(branches, menu_operators()[6], 0, 1)
    torch.testing.assert_close(reused.abs().square(), expected[:, :, [0, 3, 2, 1]])


def test_gate_search_control_initialization_and_gradients(
    tmp_path: Path, sentence_source: Path
) -> None:
    dataset = prepare(
        sentence_source,
        tmp_path,
        vocabulary=8,
        window=6,
        train_limit=24,
        validation_limit=8,
        test_limit=8,
    )
    contexts = torch.tensor(dataset.train.contexts)
    row = torch.arange(len(contexts))
    targets = torch.tensor(dataset.train.targets)
    models = [
        build_model(ModelConfig(kind, 8, 6, layers=3), dataset, 7)
        for kind in (
            "gate_search_fixed",
            "gate_search",
            "gate_search_context",
            "gate_search_reset",
            "gate_search_feedback",
        )
    ]
    fixed, search, conditional, reset, feedback = models
    torch.testing.assert_close(fixed(contexts), search(contexts))
    torch.testing.assert_close(conditional(contexts), search(contexts))
    torch.testing.assert_close(reset(contexts), feedback(contexts))
    for model in models:
        assert isinstance(model, GateSearchModel)
        probs = model(contexts)
        torch.testing.assert_close(probs.sum(-1), probs.new_ones(len(contexts)))
        loss = -probs[row, targets].log().mean()
        loss.backward()
        for parameter in model.parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None and parameter.grad.isfinite().all()
        assert model.gate_logits.requires_grad == (model is not fixed)
        if model.gate_logits.grad is not None:
            assert model.gate_logits.grad.abs().max() > 0
        if model.feedback_contrast is not None:
            assert model.feedback_contrast.grad is not None
            assert model.feedback_contrast.grad.abs() > 0


def test_gate_search_rejects_incompatible_readout() -> None:
    with pytest.raises(ValueError, match="Gate search requires Born readout"):
        ModelConfig("gate_search", 8, 6, decoder="marginal")


@pytest.mark.parametrize("count", [2, 5, 6, 9])
@pytest.mark.parametrize("first", [0, 1])
def test_brickwork_measurement_matches_individual_gates(count: int, first: int) -> None:
    from src.gate_search import measured_pair_layer, pair_layer

    seed_random(24)
    dimension = 1 << count
    states = torch.randn(3, 3, dimension, dtype=torch.complex128, requires_grad=True)
    gates = torch.randn(3, count // 2, 4, 4, dtype=torch.complex128, requires_grad=True)
    pairs = tuple(((q + first) % count, (q + first + 1) % count) for q in range(0, count - 1, 2))
    targets = torch.tensor([0, 1, dimension // 2 - 1])
    full = states
    for gate, (left, right) in zip(gates.unbind(1), pairs, strict=True):
        full = pair_action(full, gate, left, right)
    torch.testing.assert_close(pair_layer(states, gates, pairs), full)
    rows = torch.stack((targets, targets + dimension // 2), dim=-1)
    expected = full.gather(2, rows[:, None].expand(-1, 3, -1)).abs().square().sum(-1)
    actual = measured_pair_layer(states, gates, first, targets)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(actual)
    want = torch.autograd.grad((expected * weights).sum(), (states, gates))
    got = torch.autograd.grad((actual * weights).sum(), (states, gates))
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b)
