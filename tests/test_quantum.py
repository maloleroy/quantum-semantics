"""Exact Hermitian evolution, recency amplitudes, low-rank spectral action and target readout."""

from typing import Literal

import pytest
import torch

from src.encoding import amplitudes
from src.models import HamiltonianModel, ModelConfig
from src.quantum import (
    evolve,
    hermitian,
    orthonormal_columns,
    seed_random,
    spectral_action,
    target_spectral_probability,
)


@pytest.mark.parametrize("scale", [0.0, 0.2])
def test_hermitian_evolution_and_gradient_match_generic_exponential(scale: float) -> None:
    torch.set_num_threads(1)
    seed_random(19)
    coefficients = (torch.randn(16, dtype=torch.float64) * scale).requires_grad_(True)
    matrix = hermitian(coefficients, 4)
    actual, expected = evolve(matrix), torch.matrix_exp(-1j * matrix)
    torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-12)
    cotangent = torch.randn((4, 4), dtype=torch.complex128)
    first = torch.autograd.grad(
        (actual.conj() * cotangent).real.sum(), coefficients, retain_graph=True
    )[0]
    second = torch.autograd.grad((expected.conj() * cotangent).real.sum(), coefficients)[0]
    torch.testing.assert_close(first, second, atol=1e-12, rtol=1e-10)

    def operator(value: torch.Tensor) -> torch.Tensor:
        return evolve(hermitian(value, 4))

    assert torch.autograd.gradcheck(operator, (coefficients,))


def test_order_repeats_padding_and_vocabulary_renaming() -> None:
    contexts = torch.tensor([[-1, -1, 1, 2], [1, 2, 1, 2]])
    encoded = amplitudes(contexts, 8)
    torch.testing.assert_close(encoded.abs().square().sum(1), torch.ones(2, dtype=torch.float64))
    assert not torch.allclose(encoded[0], amplitudes(torch.tensor([[-1, -1, 2, 1]]), 8)[0])
    permutation = torch.tensor([4, 2, 6, 0, 1, 7, 3, 5])
    renamed = torch.where(contexts >= 0, permutation[contexts.clamp_min(0)], -1)
    torch.testing.assert_close(amplitudes(renamed, 8)[:, permutation], encoded)


@pytest.mark.parametrize("energy_scale", [0.0, 1.0])
def test_lowrank_action_and_gradients_match_dense_exponential(energy_scale: float) -> None:
    seed_random(71)
    factors = torch.randn(8, 3, 2, dtype=torch.float64, requires_grad=True)
    energies = (torch.randn(3, dtype=torch.float64) * energy_scale).requires_grad_(True)
    states = torch.randn(4, 8, dtype=torch.complex128)
    basis = orthonormal_columns(factors)
    hamiltonian = (basis * energies) @ basis.mH
    actual = spectral_action(states, factors, energies)
    expected = states @ torch.matrix_exp(-1j * hamiltonian).T
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    cotangent = torch.randn_like(states)
    first = torch.autograd.grad(
        (actual * cotangent.conj()).real.sum(), (factors, energies), retain_graph=True
    )
    second = torch.autograd.grad((expected * cotangent.conj()).real.sum(), (factors, energies))
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)
    torch.testing.assert_close(actual.abs().square().sum(1), states.abs().square().sum(1))


def test_target_spectral_probability_matches_full_state_gradient() -> None:
    seed_random(31)
    states = torch.randn(3, 32, dtype=torch.complex128, requires_grad=True)
    factors = torch.randn(2, 32, 4, 2, dtype=torch.float64, requires_grad=True)
    energies = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 6, 6])
    actual = target_spectral_probability(states, factors, 1, energies, targets, 8)
    full = spectral_action(states, factors[1], energies).abs().square().reshape(3, 4, 8).sum(1)
    expected = full[torch.arange(3), targets]
    torch.testing.assert_close(actual, expected)
    inputs = (states, factors, energies)
    want = torch.autograd.grad(expected.sum(), inputs)
    got = torch.autograd.grad(actual.sum(), inputs)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("kind", ["hamiltonian", "dephased"])
def test_dense_target_probability_matches_full_distribution(
    kind: Literal["hamiltonian", "dephased"],
) -> None:
    model = HamiltonianModel(ModelConfig(kind, 8, 4))
    contexts = torch.tensor([[1, 2, 1, 2], [-1, -1, 1, 3]])
    targets = torch.tensor([2, 3])
    expected = model(contexts).gather(1, targets[:, None]).flatten()
    actual = model.target_probabilities(contexts, targets)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    want = torch.autograd.grad(expected.sum(), parameters)
    got = torch.autograd.grad(actual.sum(), parameters)
    for result, reference in zip(got, want, strict=True):
        torch.testing.assert_close(result, reference, rtol=1e-10, atol=1e-11)
