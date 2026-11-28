"""Unitary gate-menu interpolation and exact measurement/reset branches."""

import torch
from torch import Tensor

from .quantum import local_gate_product, qubits, rotate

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


def pair_layer(states: Tensor, gates: Tensor, pairs: tuple[tuple[int, int], ...]) -> Tensor:
    """Apply one brickwork layer, handling the ring's wraparound gate separately."""
    first, second = pairs[-1]
    if second == 0:
        if len(pairs) > 1:
            states = local_gate_product(states, gates[:, :-1], pairs[0][0])
        return pair_action(states, gates[:, -1], first, second)
    return local_gate_product(states, gates, pairs[0][0])


def measured_pair_layer(states: Tensor, gates: Tensor, first: int, targets: Tensor) -> Tensor:
    """Return the target's Born probability in each branch of a final brickwork layer.

    Each measured row of a layer of disjoint gates is a tensor product. Split
    that row in two and contract each half against the state. Only the two
    possible final ancilla outcomes are needed. The low half is shared by both.
    """
    batch, branches, dimension = states.shape
    count = qubits(dimension)
    slots = gates.shape[1]
    outcomes = torch.stack((targets, targets + dimension // 2), dim=1)
    if first:
        # The shifted layer starts at wire 1 and may wrap to wire 0.
        states = states.reshape(batch, branches, -1, 2).transpose(2, 3)
        outcomes = (outcomes >> 1) | ((outcomes & 1) << (count - 1))
    ids = torch.arange(slots, device=states.device)
    rows = (outcomes[:, :, None] >> (2 * ids)) & 3
    examples = torch.arange(batch, device=states.device)[:, None, None]
    selected = gates[examples, ids, rows]
    split = slots // 2
    low = states.new_ones(batch, 1)
    for row in selected[:, 0, :split].unbind(1):
        low = (row[:, :, None] * low[:, None, :]).flatten(1)
    high = states.new_ones(batch, 2, 1)
    for row in selected[:, :, split:].unbind(2):
        high = (row[..., None] * high[:, :, None, :]).flatten(2)
    if count % 2:
        bit = outcomes >> (count - 1)
        spectator = torch.stack((1 - bit, bit), dim=-1)
        high = (spectator[..., None] * high[:, :, None, :]).flatten(2)
    partial = states.reshape(batch, -1, low.shape[-1]) @ low[:, :, None]
    amplitudes = partial.reshape(batch, branches, -1) @ high.transpose(1, 2)
    return amplitudes.abs().square().sum(-1)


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
