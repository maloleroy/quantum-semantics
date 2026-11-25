"""Unitary gate-menu interpolation and exact measurement/reset branches."""

import torch
from torch import Tensor

from .quantum import qubits, rotate

GATE_MENU = ("I", "RX", "RY", "RZ", "H", "CX", "CX_reverse")


def menu_operators() -> Tensor:
    """Four-dimensional operators with the first qubit as the low-order bit."""
    identity = torch.eye(2, dtype=torch.complex128)
    x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
    z = torch.diag(torch.tensor([1, -1], dtype=torch.complex128))
    basis = torch.eye(4, dtype=torch.complex128)
    return torch.stack(
        (
            basis,
            torch.kron(identity, x),
            torch.kron(identity, y),
            torch.kron(identity, z),
            torch.kron(identity, (x + z) / 2**0.5),
            basis[:, [0, 1, 3, 2]],
            basis[:, [0, 3, 2, 1]],
        )
    )


def menu_unitaries(angles: Tensor, choices: Tensor, operators: Tensor) -> Tensor:
    """Compose fractional gates in menu order, with exact one-hot gate limits."""
    scale = choices[..., 1:]
    half_angles = torch.cat(
        (angles * scale[..., :3] / 2, scale[..., 3:].expand_as(angles) * (torch.pi / 2)), -1
    )
    c = half_angles.cos()[..., None, None]
    s = half_angles.sin()[..., None, None]
    # H and both CNOTs are Hermitian involutions. This phase makes U(1) exactly G.
    phase = torch.cat(
        (
            torch.ones_like(half_angles[..., :3]),
            torch.exp(1j * half_angles[..., 3:]),
        ),
        -1,
    )[..., None, None]
    factors = phase * (c * operators[0] - 1j * s * operators[1:])
    unitary = factors[..., 0, :, :]
    for index in range(1, len(GATE_MENU) - 1):
        unitary = factors[..., index, :, :] @ unitary
    return unitary


def pair_action(states: Tensor, unitary: Tensor, first: int, second: int) -> Tensor:
    """Apply a batched two-qubit gate to every branch in a little-endian register."""
    count = qubits(states.shape[-1])
    axes = (count + 1 - second, count + 1 - first)
    groups = states.reshape(*states.shape[:2], *([2] * count)).movedim(axes, (-2, -1))
    updated = groups.reshape(len(states), -1, 4) @ unitary.transpose(-1, -2)
    return updated.reshape(groups.shape).movedim((-2, -1), axes).reshape_as(states)


def reset_branches(states: Tensor, qubit: int, feedback: Tensor) -> Tensor:
    """Measure the high ancilla in Z, reset it to zero, and rotate on each outcome.

    Input contains a single branch. The two output branches retain their Born
    weights in their squared norms. No normalization or postselection is needed.
    """
    measured = states.reshape(len(states), 2, -1)
    angles = feedback.expand(len(states), -1).reshape(-1)
    corrected = rotate(measured.reshape(len(angles), -1), qubit, angles, "y")
    corrected = corrected.reshape_as(measured)
    return torch.cat((corrected, torch.zeros_like(corrected)), dim=-1)
