"""Exact physics, gradients, target contraction, freezing and budgets for AdaptiveModel."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.encoding import pooled_angles, product_states
from src.models import AdaptiveMLP, AdaptiveModel, ModelConfig, spectral_controls
from src.quantum import orthonormal_columns, qubits, seed_random, spectral_action
from src.storage import load_weights, save_weights


@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("ancilla_size", [1, 2])
def test_adaptive_probabilities_and_gradients_match_dense_hamiltonians(
    layers: int, ancilla_size: int
) -> None:
    torch.set_num_threads(1)
    seed_random(107)
    config = ModelConfig(
        "adaptive", 8, 6, layers=layers, ancilla_size=ancilla_size, rank=3, recent_window=2
    )
    model = AdaptiveModel(config)
    with torch.no_grad():
        model.spectral_angles.normal_(std=0.2)
    contexts = torch.tensor([[-1, -1, -1, -1, -1, 2], [1, 2, 3, 4, 5, 6]])
    targets = torch.tensor([1, 5])
    dimension = 8 * ancilla_size
    count = qubits(dimension)
    indices = torch.arange(dimension)
    basis_z = 1 - 2 * ((indices[:, None] >> torch.arange(count)) & 1).double()
    controls = model.control_offsets + pooled_angles(contexts, model.token_angles, 2)
    shifts = pooled_angles(contexts, model.spectral_angles, 2)[:, 0]
    states = product_states(controls[:, 0])
    for layer in range(layers):
        basis = orthonormal_columns(model.factors[layer])
        energies = model.energies[layer] + shifts
        matrices = torch.stack([(basis * energy) @ basis.mH for energy in energies])
        expected = torch.bmm(torch.matrix_exp(-1j * matrices), states.unsqueeze(-1)).squeeze(-1)
        actual = spectral_action(states, model.factors[layer], energies)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual.abs().square().sum(1), torch.ones(2, dtype=torch.float64))
        states = expected
        if layer < layers - 1:
            states = states * torch.exp(-0.5j * (controls[:, layer + 1] @ basis_z.T))
    probabilities = states.abs().square().reshape(2, ancilla_size, 8).sum(1)
    actual_full = model(contexts)
    torch.testing.assert_close(actual_full, probabilities, atol=1e-12, rtol=1e-12)
    actual_targets = model.target_probabilities(contexts, targets)
    expected_targets = probabilities[torch.arange(2), targets]
    torch.testing.assert_close(actual_targets, expected_targets, atol=1e-12, rtol=1e-12)
    parameters = (
        model.factors,
        model.energies,
        model.token_angles,
        model.control_offsets,
        model.spectral_angles,
    )
    fast_full = torch.autograd.grad(-actual_full[:, 1].log().mean(), parameters, retain_graph=True)
    dense_full = torch.autograd.grad(
        -probabilities[:, 1].log().mean(), parameters, retain_graph=True
    )
    for fast, dense in zip(fast_full, dense_full, strict=True):
        assert float(fast.square().sum().sqrt()) > 1e-6
        torch.testing.assert_close(fast, dense, atol=1e-10, rtol=1e-9)
    fast_target = torch.autograd.grad(-actual_targets.log().mean(), parameters, retain_graph=True)
    dense_target = torch.autograd.grad(-expected_targets.log().mean(), parameters)
    for fast, dense in zip(fast_target, dense_target, strict=True):
        torch.testing.assert_close(fast, dense, atol=1e-10, rtol=1e-9)


def test_adaptive_padding_and_checkpoint(tmp_path: Path) -> None:
    config = ModelConfig("adaptive", 8, 6, rank=3, recent_window=2)
    seed_random(109)
    model = AdaptiveModel(config)
    with torch.no_grad():
        model.spectral_angles.normal_(std=0.3)
    contexts = torch.tensor([[-1, -1, -1, -1, -1, 2], [1, 2, 3, 4, 5, 6]])
    padded = torch.full((2, 6), -1, dtype=torch.int64)
    torch.testing.assert_close(
        spectral_controls(padded, model.spectral_angles, config),
        torch.zeros(2, 3, dtype=torch.float64),
    )
    path = tmp_path / "adaptive.npz"
    save_weights(path, model)
    restored = AdaptiveModel(config)
    load_weights(path, restored)
    torch.testing.assert_close(restored(contexts), model(contexts))


def test_adaptive_budgets_and_frozen_core() -> None:
    config = ModelConfig("adaptive", 512, 128, rank=128, recent_window=16)
    model = AdaptiveModel(config)
    classical = AdaptiveMLP(replace(config, kind="adaptive_mlp"))
    assert sum(p.numel() for p in model.parameters()) == 751892
    assert sum(p.numel() for p in classical.parameters()) == 750460
    frozen = AdaptiveModel(replace(config, freeze_core=True))
    assert not frozen.factors.requires_grad
    assert not frozen.energies.requires_grad
    assert not frozen.spectral_angles.requires_grad
    assert frozen.token_angles.requires_grad and frozen.control_offsets.requires_grad
    assert sum(p.numel() for p in frozen.parameters() if p.requires_grad) == 30740
    with pytest.raises(ValueError, match="Freezing"):
        ModelConfig("adaptive_mlp", 8, 6, freeze_core=True)
