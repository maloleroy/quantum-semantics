"""Fixed word amplitudes and the original QCSE numerical-ID context encodings."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn.functional import embedding_bag

from .quantum import local_gate_product, qubits, rx_gates

ContextMethod = Literal["exponential", "diagonal", "phase", "hash", "angular"]


def amplitudes(
    contexts: Tensor, size: int, decay: float = 0.7, position_phase: float = math.pi / 2
) -> Tensor:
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


@dataclass(frozen=True)
class ContextConfig:
    method: ContextMethod = "exponential"
    alpha: float = 1.0
    omega: float = 1.0
    delta: float = 1.0
    prime: int = 31
    hash_size: int = 997


def context_matrices(ids: Tensor, size: int, config: ContextConfig) -> Tensor:
    if ids.ndim != 2 or not ids.numel() or torch.any(ids < 0) or torch.any(ids >= size):
        raise ValueError("Context matrices need nonempty, unpadded word IDs")
    if min(config.alpha, config.omega, config.delta, config.hash_size) <= 0:
        raise ValueError("Context constants must be positive")
    theta = ids.double() * (2 * math.pi / size)
    positions = torch.arange(ids.shape[1], dtype=torch.float64, device=ids.device)
    decay = torch.exp(-config.alpha * (positions[:, None] - positions[None]).abs())
    if config.method == "angular":
        side = math.ceil(math.sqrt(ids.shape[1]))
        padding = torch.zeros(
            (len(ids), side**2 - ids.shape[1]), dtype=torch.float64, device=ids.device
        )
        return torch.cat((config.omega * theta, padding), 1).reshape(len(ids), side, side)
    if config.method == "exponential":
        return (
            decay
            * torch.sin(config.omega * theta)[:, :, None]
            * torch.cos(config.omega * theta)[:, None]
            + theta[:, :, None]
        )
    if config.method == "diagonal":
        matrix = decay * torch.sin(config.omega * theta)[:, :, None] + theta[:, :, None]
        diagonal = torch.arange(ids.shape[1], device=ids.device)
        matrix[:, diagonal, diagonal] = torch.log1p(ids.double())
        return matrix
    modulation = (
        config.delta * theta
        if config.method == "phase"
        else (ids * config.prime) % config.hash_size
    )
    return (
        decay * torch.sin((config.omega * positions + modulation)[:, :, None]) + theta[:, :, None]
    )


def qcse_states(contexts: Tensor, size: int, config: ContextConfig | None = None) -> Tensor:
    config = config or ContextConfig()
    count = qubits(size)
    if contexts.ndim != 2 or torch.any(contexts < -1) or torch.any(contexts >= size):
        raise ValueError("Expected word IDs and -1 padding")
    lengths = (contexts >= 0).sum(1)
    if torch.any(lengths == 0):
        raise ValueError("QCSE needs at least one preceding token")
    result = torch.zeros((len(contexts), size), dtype=torch.complex128, device=contexts.device)
    # Undo the entire ascending CNOT ladder in one permutation. Each input
    # bit is the XOR of its output bit and the preceding output bit.
    basis = torch.arange(size, device=contexts.device)
    permutation = basis ^ ((basis << 1) % size)
    for length in sorted(set(map(int, lengths.cpu().numpy()))):
        rows = torch.where(lengths == length)[0]
        ids = contexts[rows, -length:]
        flat = context_matrices(ids, size, config).flatten(1)
        padding = torch.zeros(
            (len(rows), (-flat.shape[1]) % (2 * count)), dtype=torch.float64, device=contexts.device
        )
        angles = torch.cat((flat, padding), 1).reshape(len(rows), -1, count, 2)
        state = torch.full(
            (len(rows), size), size**-0.5, dtype=torch.complex128, device=contexts.device
        )
        for layer in angles.unbind(1):
            phase = torch.exp(-0.5j * layer[..., 1])
            rz = torch.stack((phase, phase.conj()), dim=-1)
            gates = rz[..., None] * rx_gates(layer[..., 0])
            state = local_gate_product(state, gates, 0)[:, permutation]
        result.index_copy_(0, rows, state)
    return result


def segmented_amplitudes(contexts: Tensor, size: int, recent: int = 4) -> Tensor:
    """Separate normalized recent/older streams in an extra sector qubit.

    Use fixed .7/.97 population decays. If older context is absent, all
    probability stays in the recent sector; padding never fabricates a token.
    """
    if not 1 <= recent <= contexts.shape[1]:
        raise ValueError("Recent window must fit the context")
    near = amplitudes(contexts[:, -recent:], size, decay=0.7)
    older = contexts[:, :-recent]
    rows = torch.where((older >= 0).any(dim=1))[0]
    far = torch.zeros_like(near)
    if rows.numel():
        far = far.index_copy(0, rows, amplitudes(older[rows], size, decay=0.97))
    combined = torch.cat((near, far), dim=1)
    return combined / combined.abs().square().sum(1, keepdim=True).sqrt()


def pooled_angles(
    contexts: Tensor,
    table: Tensor,
    recent: int = 4,
    position_logits: Tensor | None = None,
    content_logits: Tensor | None = None,
) -> Tensor:
    """Pool learned local angles for last word, other recent words and older words.

    Table axes are interleaving stage, stream, token and qubit. Fixed .7/.97
    population decays retain order within the two longer streams. Empty streams
    contribute zero, including padding; there is no learned classical word head.
    Optional stage/position/feature log weights modify the two decays separately
    for each feature. Zero logits reproduce fixed pooling; the last token needs
    no position parameter. Optional example/position content scores add a shared
    bias to those feature-specific log weights before stream normalization.
    """
    if (
        contexts.ndim != 2
        or table.ndim != 4
        or table.shape[1] != 3
        or not 1 <= recent <= contexts.shape[1]
        or torch.any(contexts < -1)
        or torch.any(contexts >= table.shape[2])
    ):
        raise ValueError("Expected valid contexts and a stage/three-stream/token/qubit table")
    if position_logits is not None and position_logits.shape != (
        table.shape[0],
        contexts.shape[1] - 1,
        table.shape[-1],
    ):
        raise ValueError("Position logits must match stages, context excluding last, and features")
    if content_logits is not None and (
        position_logits is None or content_logits.shape != (len(contexts), contexts.shape[1] - 1)
    ):
        raise ValueError(
            "Content logits need position weights and example/context-minus-last shape"
        )
    last, near, far = contexts[:, -1:], contexts[:, -recent:-1], contexts[:, :-recent]
    positions = (
        slice(0, 0),
        slice(contexts.shape[1] - recent, None),
        slice(0, contexts.shape[1] - recent),
    )
    stages: list[Tensor] = []
    for stage in range(table.shape[0]):
        angles = table[stage, 0, last[:, 0].clamp_min(0)] * (last >= 0)
        for stream, (ids, decay) in enumerate(((near, 0.7), (far, 0.97)), start=1):
            if not ids.shape[1]:
                continue
            ages = torch.arange(ids.shape[1] - 1, -1, -1, dtype=table.dtype, device=contexts.device)
            if position_logits is None:
                weights = (decay**ages) * (ids >= 0)
                weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
                angles = angles + embedding_bag(
                    ids.clamp_min(0).contiguous(),
                    table[stage, stream],
                    mode="sum",
                    per_sample_weights=weights,
                )
            else:
                # Mask before softmax; an empty row is made finite then zeroed.
                base = (ages * math.log(decay))[:, None]
                logits = base + position_logits[stage, positions[stream]]
                valid = (ids >= 0)[:, :, None]
                expanded = logits[None].expand(len(ids), -1, -1)
                if content_logits is not None:
                    expanded = expanded + content_logits[:, positions[stream], None]
                masked = expanded.masked_fill(~valid, -torch.inf)
                masked = torch.where(valid.any(1, keepdim=True), masked, 0.0)
                weights = masked.softmax(1) * valid
                angles = angles + (table[stage, stream, ids.clamp_min(0)] * weights).sum(1)
        stages.append(angles)
    return torch.stack(stages, dim=1)


def context_content_scores(contexts: Tensor, queries: Tensor, keys: Tensor) -> Tensor:
    """Classical query from ordered last tokens, dotted with each older token key.

    Query axes are recent slot/token/feature; keys are token/feature. The padded
    query is zero. Pooling later masks padded keys, independently in each stream.
    No predicted token or held-out statistics enter these context-only scores.
    """
    if (
        contexts.ndim != 2
        or queries.ndim != 3
        or keys.ndim != 2
        or queries.shape[1:] != keys.shape
        or not 1 <= queries.shape[0] <= contexts.shape[1]
        or keys.shape[1] < 1
        or torch.any(contexts < -1)
        or torch.any(contexts >= keys.shape[0])
    ):
        raise ValueError(
            "Expected valid contexts and matching slot/token/feature query and key tables"
        )
    ids = contexts[:, -queries.shape[0] :]
    valid = ids >= 0
    slots = torch.arange(queries.shape[0], device=contexts.device)
    query = (queries[slots, ids.clamp_min(0)] * valid[:, :, None]).sum(1)
    query = query / valid.sum(1, keepdim=True).clamp_min(1)
    vectors = keys[contexts[:, :-1].clamp_min(0)]
    return (vectors * query[:, None]).sum(-1) / keys.shape[1] ** 0.5


def product_states(angles: Tensor, *, dtype: torch.dtype = torch.complex128) -> Tensor:
    """Prepare independent RY rotations of zero qubits, in little-endian order."""
    if angles.ndim != 2 or angles.shape[1] < 1:
        raise ValueError("Expected one RY angle per example and qubit")
    half = angles / 2
    return factor_product(half.cos(), half.sin()).to(dtype)


def local_ry_rz(zero: Tensor, one: Tensor, y: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
    """Apply RY then RZ to independent single-qubit amplitudes."""
    cosine, sine = (y / 2).cos(), (y / 2).sin()
    phase = torch.exp(-0.5j * z)
    return (cosine * zero - sine * one) * phase, (sine * zero + cosine * one) * phase.conj()


def sequential_factors(
    contexts: Tensor,
    table: Tensor,
    offsets: Tensor,
    scale: float = 1.0,
    decay: float = 0.97,
    pooled: bool = False,
) -> tuple[Tensor, Tensor]:
    """Local RY/RZ token gates, oldest first; simulate separable factors exactly.

    Tables have axes (RY/RZ, token, qubit). A token of age a has angle weight
    decay**a, without normalization. Padding is identity. The pooled control
    sums each axis's weighted angles before applying one RY/RZ pair.
    """
    if (
        contexts.ndim != 2
        or table.ndim != 3
        or table.shape[0] != 2
        or offsets.shape != (2, table.shape[-1])
        or not 0 < decay <= 1
        or scale < 0
        or torch.any(contexts < -1)
        or torch.any(contexts >= table.shape[1])
    ):
        raise ValueError("Expected valid contexts, two-axis token table and local offsets")
    zero = torch.ones((len(contexts), table.shape[-1]), dtype=torch.complex128, device=table.device)
    one = torch.zeros_like(zero)
    zero, one = local_ry_rz(zero, one, offsets[0], offsets[1])
    ages = torch.arange(contexts.shape[1] - 1, -1, -1, dtype=table.dtype, device=table.device)
    weights = scale * (decay**ages) * (contexts >= 0)
    angles = table[:, contexts.clamp_min(0)] * weights[None, :, :, None]
    if pooled:
        totals = angles.sum(2)
        zero, one = local_ry_rz(zero, one, totals[0], totals[1])
    else:
        for position in range(contexts.shape[1]):
            zero, one = local_ry_rz(zero, one, angles[0, :, position], angles[1, :, position])
    return zero, one


def factor_product(zero: Tensor, one: Tensor) -> Tensor:
    """Tensor product of local zero/one amplitudes, with little-endian qubits."""
    if zero.ndim != 2 or zero.shape != one.shape or zero.shape[1] < 1:
        raise ValueError("Expected matching nonempty local amplitude arrays")
    # Grow two half-registers first. Only the final outer product touches
    # the full state, in both the forward and the backward pass.
    halves: list[Tensor] = []
    for start, end in ((0, zero.shape[1] // 2), (zero.shape[1] // 2, zero.shape[1])):
        states = zero.new_ones(len(zero), 1)
        for q in range(start, end):
            states = torch.cat((states * zero[:, q, None], states * one[:, q, None]), dim=1)
        halves.append(states)
    return (halves[1][:, :, None] * halves[0][:, None, :]).flatten(1)


def bloch_coordinates(zero: Tensor, one: Tensor) -> Tensor:
    """Physical single-qubit state features, invariant to each factor's global phase."""
    cross = zero.conj() * one
    return torch.stack(
        (2 * cross.real, 2 * cross.imag, zero.abs().square() - one.abs().square()), -1
    )
