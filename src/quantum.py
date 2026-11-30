"""Differentiable CPU/CUDA statevectors, small gates and exact Hermitian evolution."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from shutil import which
from typing import Literal, Protocol, cast

import torch
from torch import Tensor

Axis = Literal["x", "y", "z"]


class _LinearAlgebra(Protocol):
    def cholesky_ex(self, matrix: Tensor, *, upper: bool) -> tuple[Tensor, Tensor]: ...
    def solve_triangular(self, matrix: Tensor, rhs: Tensor, *, upper: bool) -> Tensor: ...
    def eigvalsh(self, matrix: Tensor) -> Tensor: ...
    def eigh(self, matrix: Tensor) -> tuple[Tensor, Tensor]: ...
    def qr(self, matrix: Tensor, mode: str = "reduced") -> tuple[Tensor, Tensor]: ...


# The public LAPACK binding lacks a complete Pyright signature in PyTorch.
_linalg = cast(_LinearAlgebra, torch.linalg)


def seed_random(seed: int) -> None:
    torch.random.set_rng_state(torch.Generator().manual_seed(seed).get_state())
    torch.cuda.manual_seed_all(seed)


def qubits(dimension: int) -> int:
    if dimension < 2 or dimension & (dimension - 1):
        raise ValueError("State dimension must be a power of two >=2")
    return dimension.bit_length() - 1


def hermitian(coefficients: Tensor, dimension: int) -> Tensor:
    if coefficients.shape != (dimension**2,):
        raise ValueError("A d-dimensional Hermitian matrix needs d**2 real coordinates")
    rows, columns = torch.triu_indices(dimension, dimension, 1, device=coefficients.device)
    count = len(rows)
    entries = torch.complex(
        coefficients[dimension : dimension + count], coefficients[dimension + count :]
    )
    upper = torch.zeros((dimension, dimension), dtype=torch.complex128, device=coefficients.device)
    upper = upper.index_put((rows, columns), entries)
    return torch.diag(coefficients[:dimension]).to(torch.complex128) + upper + upper.mH


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


class _Evolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _Context, matrix: Tensor) -> Tensor:
        values, vectors = _linalg.eigh(matrix)
        ctx.save_for_backward(values, vectors)
        return (vectors * torch.exp(-1j * values)) @ vectors.mH

    @staticmethod
    def backward(ctx: _Context, *grad_outputs: Tensor) -> Tensor:
        gradient = grad_outputs[0]
        values, vectors = ctx.saved_tensors
        difference = values[:, None] - values[None, :]
        midpoint = (values[:, None] + values[None, :]) / 2
        # The sinc form has a finite derivative even at repeated eigenvalues.
        divided = -1j * torch.exp(-1j * midpoint) * torch.sinc(difference / (2 * torch.pi))
        result = vectors @ (divided.conj() * (vectors.mH @ gradient @ vectors)) @ vectors.mH
        return (result + result.mH) / 2


def evolve(matrix: Tensor) -> Tensor:
    """Exact exp(-iH); first-order derivatives only."""
    return cast(Tensor, _Evolution.apply(matrix))


def rotate(states: Tensor, qubit: int, angle: Tensor, axis: Axis) -> Tensor:
    count = qubits(states.shape[1])
    if not 0 <= qubit < count or angle.numel() not in (1, len(states)):
        raise ValueError("Rotation dimensions do not match the states")
    values = states.reshape(len(states), -1, 2, 1 << qubit)
    a, b = values[:, :, 0], values[:, :, 1]
    c, s = torch.cos(angle / 2).reshape(-1, 1, 1), torch.sin(angle / 2).reshape(-1, 1, 1)
    if axis == "x":
        left, right = c * a - 1j * s * b, c * b - 1j * s * a
    elif axis == "y":
        left, right = c * a - s * b, s * a + c * b
    else:
        left, right = (c - 1j * s) * a, (c + 1j * s) * b
    return torch.stack((left, right), dim=2).reshape_as(states)


def local_gate_product(states: Tensor, gates: Tensor, first: int) -> Tensor:
    """Apply adjacent disjoint gates ordered from low to high qubit.

    Group up to four wires into a small Kronecker product. Each batched GEMM
    writes the contracted wires at the high end, exposing the next group at
    the low end without repacking a full statevector between contractions.
    Leading state dimensions after the batch (e.g. reset branches) are spectators.
    """
    gate_batches, slots, width, _ = gates.shape
    batch = len(states)
    wires = width.bit_length() - 1
    low = 1 << first
    span = width**slots
    blocks = states.reshape(batch, -1, span, low).transpose(2, 3)
    spectators = blocks.shape[1]
    group_size = 4 // wires
    for start in range(0, slots, group_size):
        group = gates[:, start : start + group_size]
        matrix = group[:, 0]
        for high in group.unbind(1)[1:]:
            matrix = (high[:, :, None, :, None] * matrix[:, None, :, None, :]).reshape(
                gate_batches, high.shape[1] * matrix.shape[1], -1
            )
        vectors = blocks.reshape(batch, -1, matrix.shape[1])
        blocks = matrix @ vectors.transpose(1, 2)
    return blocks.reshape(batch, span, spectators, low).permute(0, 2, 1, 3).reshape_as(states)


def rx_gates(angles: Tensor) -> Tensor:
    half = angles / 2
    cosine, sine = half.cos(), -1j * half.sin()
    return torch.stack((cosine, sine, sine, cosine), -1).reshape(*angles.shape, 2, 2)


def cnot(states: Tensor, control: int, target: int) -> Tensor:
    count = qubits(states.shape[1])
    if control == target or min(control, target) < 0 or max(control, target) >= count:
        raise ValueError("Invalid CNOT pair")
    indices = torch.arange(states.shape[1], device=states.device)
    permutation = indices ^ (((indices >> control) & 1) << target)
    return states[:, permutation]


def ansatz(states: Tensor, weights: Tensor) -> Tensor:
    count = qubits(states.shape[1])
    if weights.ndim != 2 or weights.shape[1] != 3 * count - 1:
        raise ValueError("Expected RX/RZ/CRZ weights for each layer")
    indices = torch.arange(states.shape[1], device=states.device)
    bits = ((indices[:, None] >> torch.arange(count, device=states.device)) & 1).double()
    z = 1 - 2 * bits
    phase_basis = torch.cat((z, bits[:, :-1] * z[:, 1:]), dim=1)
    phases = torch.cat((weights[:, 1 : 2 * count : 2], weights[:, 2 * count :]), dim=1)
    phases = torch.exp(-0.5j * (phases @ phase_basis.T))
    rotations = rx_gates(weights[:, : 2 * count : 2])
    for rotation, phase in zip(rotations.unbind(), phases.unbind(), strict=True):
        states = local_gate_product(states, rotation[None], 0) * phase
    return states


def readout(states: Tensor, angles: Tensor) -> Tensor:
    if angles.shape != (qubits(states.shape[1]), 2):
        raise ValueError("Readout needs RX/RY angles for each measured qubit")
    for q, pair in enumerate(angles):
        states = rotate(states, q, pair[0], "x")
        states = rotate(states, q, pair[1], "y")
    return states


def independent_bits(probabilities: Tensor, targets: Tensor | None = None) -> Tensor:
    """Classical marginal decoder; not the circuit's joint one-shot distribution."""
    count = qubits(probabilities.shape[1])
    ids = torch.arange(probabilities.shape[1], device=probabilities.device)
    bits = ((ids[:, None] >> torch.arange(count, device=probabilities.device)) & 1).bool()
    marginals = probabilities @ bits.double()
    if targets is not None:
        return torch.where(bits[targets], marginals, 1 - marginals).prod(-1)
    joint = probabilities.new_ones(len(probabilities), 1)
    for bit in marginals.unbind(1):
        one = bit[:, None]
        joint = torch.cat((joint * (1 - one), joint * one), dim=1)
    return joint


def graph_hamiltonian(counts: Tensor, directed: bool = False) -> Tensor:
    """Training-count association graph, or Hermitian source/target dilation."""
    if directed:
        prior = (counts + 0.5) / (counts.sum(1, keepdim=True) + 0.5 * counts.shape[1])
        coupling = prior.sqrt()
        zero = torch.zeros_like(coupling)
        matrix = torch.cat((torch.cat((zero, coupling), 1), torch.cat((coupling.T, zero), 1)), 0)
        norm = _linalg.eigh(coupling.T @ coupling)[0][-1].sqrt()
        return (matrix / norm).to(torch.complex128)
    adjacency = counts + counts.T
    adjacency = adjacency - torch.diag(torch.diag(adjacency))
    degree = adjacency.sum(1).clamp_min(1).rsqrt()
    return (degree[:, None] * adjacency * degree[None]).to(torch.complex128)


def orthonormal_columns(factors: Tensor) -> Tensor:
    """Reduced complex QR for a full-column-rank spectral parameterization."""
    basis, triangular = _linalg.qr(torch.view_as_complex(factors.contiguous()))
    if torch.any(triangular.diagonal().abs() < 1e-10):
        raise ValueError("Rank-deficient Hamiltonian factors; QR gradients are undefined")
    return basis


class _Gram(torch.autograd.Function):
    """A†A with a single tall GEMM for its adjoint."""

    @staticmethod
    def forward(ctx: _Context, columns: Tensor) -> Tensor:
        ctx.save_for_backward(columns)
        return columns.mH @ columns

    @staticmethod
    def backward(ctx: _Context, *grad_outputs: Tensor) -> Tensor:
        (columns,) = ctx.saved_tensors
        gradient = grad_outputs[0]
        return columns @ (gradient + gradient.mH)


@dataclass(frozen=True)
class _SpectralBasis:
    columns: Tensor
    inverse_r: Tensor | None = None


def _spectral_basis(factors: Tensor) -> _SpectralBasis:
    dimension, rank = factors.shape[:2]
    if factors.is_cuda and dimension >= max(1024, 8 * rank):
        columns = torch.view_as_complex(factors.contiguous())
        gram = cast(Tensor, _Gram.apply(columns))
        triangular, info = _linalg.cholesky_ex(gram, upper=True)
        # The ordered QR columns are unique up to phase, which cancels in
        # Q diag(phase) Q†. Check the actual orthogonality before using this
        # faster factorization; Gram formation can lose precision near rank loss.
        if bool((info == 0) & (triangular.diagonal().real.min() > 2e-10)):
            eye = torch.eye(rank, dtype=columns.dtype, device=columns.device)
            inverse = _linalg.solve_triangular(triangular, eye, upper=True)
            with torch.no_grad():
                basis = columns @ inverse
                error = (basis.mH @ basis - eye).abs().sum(1).max()
                eigenvalues = _linalg.eigvalsh(gram)
                # Gram squares the condition number. Bound amplification in the
                # two small coordinate transforms as well as checking Q itself.
                conditioned = eigenvalues[-1] < 128**2 * eigenvalues[0]
            if bool((error < 1e-12) & conditioned):
                if not torch.is_grad_enabled() or not factors.requires_grad:
                    return _SpectralBasis(basis)
                return _SpectralBasis(columns, inverse)
    return _SpectralBasis(orthonormal_columns(factors))


def _layer_basis(factors: Tensor, layer: int) -> _SpectralBasis:
    return _spectral_basis(factors[layer])


_basis: ContextVar[Callable[[Tensor, int], _SpectralBasis]] = ContextVar(
    "layer_basis", default=_layer_basis
)


def _dense_operator(coefficients: Tensor, dimension: int, layer: int | None) -> Tensor:
    values = coefficients if layer is None else coefficients[layer]
    return evolve(hermitian(values, dimension))


_dense: ContextVar[Callable[[Tensor, int, int | None], Tensor]] = ContextVar(
    "dense_operator", default=_dense_operator
)


def dense_operator(coefficients: Tensor, dimension: int, layer: int | None = None) -> Tensor:
    # Large dense models can have several operators. Keep the memory cost
    # bounded by caching only operators up to 16 MiB apiece.
    operation = _dense.get() if dimension <= 1024 else _dense_operator
    return operation(coefficients, dimension, layer)


@contextmanager
def fixed_spectral_bases() -> Generator[None, None, None]:
    """Reuse dense evolutions and spectral bases during one fixed-weight evaluation."""
    with torch.no_grad():
        token = _basis.set(cache(_layer_basis))
        dense_token = _dense.set(cache(_dense_operator))
        try:
            yield
        finally:
            _dense.reset(dense_token)
            _basis.reset(token)


def _spectral_coefficients(states: Tensor, basis: _SpectralBasis, energies: Tensor) -> Tensor:
    columns = basis.columns
    if states.is_complex():
        projected = states @ columns.conj()
    else:
        # Real preparations need only one real GEMM, including when the
        # trailing ancilla sectors are implicitly zero.
        packed = torch.view_as_real(columns[: states.shape[1]].contiguous()).flatten(1)
        projected = torch.view_as_complex((states @ packed).reshape(len(states), -1, 2)).conj()
    inverse = basis.inverse_r
    if inverse is not None:
        projected = projected @ inverse.conj()
    shifted = projected * (torch.exp(-1j * energies) - 1)
    return shifted if inverse is None else shifted @ inverse.T


def _phase_update(initial: Tensor, update: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """Real component form of (initial + update) * high * low for kernel fusion."""
    real, imag = update.reshape(len(initial), high.shape[1], low.shape[1], 2).unbind(-1)
    real = real + initial.reshape_as(real)
    lr, li = low[:, None, :, 0], low[:, None, :, 1]
    hr, hi = high[:, :, None, 0], high[:, :, None, 1]
    cosine, sine = hr * lr - hi * li, hr * li + hi * lr
    return torch.stack((cosine * real - sine * imag, sine * real + cosine * imag), -1).reshape_as(
        update
    )


_PhaseUpdate = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


@cache
def _compiled_phase_update() -> _PhaseUpdate:
    return torch.compile(_phase_update, dynamic=True)


@cache
def _can_fuse_phase(device: torch.device) -> bool:
    return (
        torch.version.cuda is not None
        and torch.cuda.get_device_capability(device)[0] >= 8
        and find_spec("triton") is not None
        and which("c++") is not None
    )


def first_spectral_phase(
    initial: Tensor, factors: Tensor, energies: Tensor, angles: Tensor, signs: Tensor
) -> Tensor:
    """First spectral evolution and interleaved local RZs for a real preparation."""
    basis = _basis.get()(factors, 0)
    update = _spectral_coefficients(initial, basis, energies) @ basis.columns.T
    if initial.shape[1] < update.shape[1]:
        initial = torch.nn.functional.pad(initial, (0, update.shape[1] - initial.shape[1]))
    # Each half-register contributes its own diagonal phase. Only O(sqrt(D))
    # trigonometric values are needed per example.
    split = angles.shape[1] // 2
    stride = 1 << split
    low = torch.exp(-0.5j * (angles[:, :split] @ signs[:stride, :split].T))
    high = torch.exp(-0.5j * (angles[:, split:] @ signs[::stride, split:].T))
    if (
        initial.is_cuda
        and initial.numel() >= 2**20
        and torch.is_grad_enabled()
        and _can_fuse_phase(initial.device)
    ):
        merged = _compiled_phase_update()(
            initial, torch.view_as_real(update), torch.view_as_real(low), torch.view_as_real(high)
        )
        return torch.view_as_complex(merged)
    return (initial + update) * (high[:, :, None] * low[:, None, :]).flatten(1)


def spectral_action(
    states: Tensor,
    factors: Tensor,
    energies: Tensor,
    *,
    layer: int | None = None,
    rows: Tensor | None = None,
) -> Tensor:
    """Apply exp(-i Q diag(energies) Q†), optionally returning selected output rows."""
    basis = _spectral_basis(factors) if layer is None else _basis.get()(factors, layer)
    projected = _spectral_coefficients(states, basis, energies)
    if rows is None:
        return torch.addmm(states, projected, basis.columns.T)
    return states.gather(1, rows) + (projected[:, None] * basis.columns[rows]).sum(-1)


def target_spectral_probability(
    states: Tensor, factors: Tensor, layer: int, energies: Tensor, targets: Tensor, size: int
) -> Tensor:
    """Contract only the target word across all auxiliary measurement outcomes."""
    sectors = torch.arange(0, states.shape[1], size, device=targets.device)
    rows = targets[:, None] + sectors
    amplitudes = spectral_action(states, factors, energies, layer=layer, rows=rows)
    return amplitudes.abs().square().sum(1)
