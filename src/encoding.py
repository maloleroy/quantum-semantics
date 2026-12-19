"""Fixed recency amplitudes, three-stream angle pooling and depth-1 product states."""

import math

import torch
from torch import Tensor
from torch.nn.functional import embedding_bag


def amplitudes(
    contexts: Tensor, size: int, decay: float = 0.7, position_phase: float = math.pi / 2
) -> Tensor:
    """Fixed recency-weighted complex amplitudes for the dense Hamiltonian baseline."""
    if contexts.ndim != 2 or torch.any(contexts < -1) or torch.any(contexts >= size):
        raise ValueError("Expected word IDs and -1 padding")
    if not 0 < decay <= 1:
        raise ValueError("Decay must lie in (0,1]")
    ages = torch.arange(contexts.shape[1] - 1, -1, -1, dtype=torch.float64, device=contexts.device)
    weights = (decay**ages).sqrt() * torch.exp(1j * position_phase * ages)
    state = torch.zeros((len(contexts), size), dtype=torch.complex128, device=contexts.device)
    state.scatter_add_(1, contexts.clamp_min(0), (contexts >= 0) * weights)
    norm = state.abs().square().sum(dim=1, keepdim=True).sqrt()
    if torch.any(norm < 1e-12):
        raise ValueError("Empty or cancelled context")
    return state / norm


def pooled_angles(contexts: Tensor, table: Tensor, recent: int = 4) -> Tensor:
    """Pool learned token vectors across last, recent (.7 decay) and older (.97 decay) streams."""
    if (
        contexts.ndim != 2
        or table.ndim != 4
        or table.shape[1] != 3
        or not 1 <= recent <= contexts.shape[1]
        or torch.any(contexts < -1)
        or torch.any(contexts >= table.shape[2])
    ):
        raise ValueError("Expected valid contexts and a stage/three-stream/token/feature table")
    last, near, far = contexts[:, -1:], contexts[:, -recent:-1], contexts[:, :-recent]
    stages: list[Tensor] = []
    for stage in range(table.shape[0]):
        angles = table[stage, 0, last[:, 0].clamp_min(0)] * (last >= 0)
        for stream, (ids, decay) in enumerate(((near, 0.7), (far, 0.97)), start=1):
            if not ids.shape[1]:
                continue
            ages = torch.arange(ids.shape[1] - 1, -1, -1, dtype=table.dtype, device=contexts.device)
            weights = (decay**ages) * (ids >= 0)
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
            angles = angles + embedding_bag(
                ids.clamp_min(0).contiguous(),
                table[stage, stream],
                mode="sum",
                per_sample_weights=weights,
            )
        stages.append(angles)
    return torch.stack(stages, dim=1)


def factor_product(zero: Tensor, one: Tensor) -> Tensor:
    """Tensor product of local zero/one amplitudes, with little-endian qubits."""
    if zero.ndim != 2 or zero.shape != one.shape or zero.shape[1] < 1:
        raise ValueError("Expected matching nonempty local amplitude arrays")
    # Grow two half-registers first so only the final outer product touches 2^n amplitudes.
    halves: list[Tensor] = []
    for start, end in ((0, zero.shape[1] // 2), (zero.shape[1] // 2, zero.shape[1])):
        states = zero.new_ones(len(zero), 1)
        for q in range(start, end):
            states = torch.cat((states * zero[:, q, None], states * one[:, q, None]), dim=1)
        halves.append(states)
    return (halves[1][:, :, None] * halves[0][:, None, :]).flatten(1)


def product_states(angles: Tensor, *, dtype: torch.dtype = torch.complex128) -> Tensor:
    """Prepare independent local RY rotations of |0...0>, in little-endian order."""
    if angles.ndim != 2 or angles.shape[1] < 1:
        raise ValueError("Expected one RY angle per example and qubit")
    half = angles / 2
    return factor_product(half.cos(), half.sin()).to(dtype)
