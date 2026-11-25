"""Shared context features and matched prediction heads for the larger WikiText fits."""

from typing import cast

import torch
from torch import Tensor, nn
from torch.nn.functional import embedding_bag

from .gate_search import GATE_MENU, menu_operators, menu_unitaries, pair_action, reset_branches
from .quantum import qubits, rotate, spectral_action


class ContextFeatures(nn.Module):
    """Pool six distance bands, then learn nonlinear features jointly with the head."""

    def __init__(self, vocabulary: int, window: int, width: int, hidden: int) -> None:
        super().__init__()
        boundaries = (0, *(age for age in (1, 4, 16, 32, 64) if age < window), window)
        self.bands = tuple(
            slice(window - end, window - start)
            for start, end in zip(boundaries[:-1], boundaries[1:], strict=True)
        )
        self.tokens = nn.Parameter(torch.randn(vocabulary, width, dtype=torch.float64) * 0.1)
        self.network = nn.Sequential(
            nn.Linear(len(self.bands) * width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
            nn.GELU(),
        ).double()

    def forward(self, contexts: Tensor) -> Tensor:
        portions: list[Tensor] = []
        for band in self.bands:
            ids = contexts[:, band]
            valid = (ids >= 0).to(self.tokens.dtype)
            weights = valid / valid.sum(1, keepdim=True).clamp_min(1)
            portions.append(
                embedding_bag(
                    ids.clamp_min(0).contiguous(),
                    self.tokens,
                    mode="sum",
                    per_sample_weights=weights,
                )
            )
        return cast(Tensor, self.network(torch.cat(portions, dim=1)))

    @staticmethod
    def hidden_width(
        vocabulary: int, window: int, width: int, budget: int | None, head_count: int
    ) -> int:
        if budget is None:
            return 4 * width
        bands = 1 + sum(age < window for age in (1, 4, 16, 32, 64))
        hidden = (budget - vocabulary * width - width - head_count) // ((bands + 1) * width + 1)
        if hidden < 1:
            raise ValueError("Parameter budget is too small for the context table and head")
        return hidden


def small_projection(width: int, outputs: int) -> nn.Linear:
    layer = nn.Linear(width, outputs).double()
    with torch.no_grad():
        layer.weight.mul_(0.01)
        layer.bias.zero_()
    return layer


def word_measurement(states: Tensor, size: int) -> Tensor:
    return states.abs().square().reshape(*states.shape[:-1], 2, size).sum(-2)


class GateHead(nn.Module):
    """Fixed, global learned or contextual gates, with an optional measured ancilla."""

    operators: Tensor

    def __init__(self, size: int, layers: int, width: int, kind: str) -> None:
        super().__init__()
        count = qubits(size * 2)
        slots = count // 2
        self.size = size
        self.pairs = tuple(
            tuple(
                ((q + layer % 2) % count, (q + layer % 2 + 1) % count)
                for q in range(0, count - 1, 2)
            )
            for layer in range(layers)
        )
        self.angles = small_projection(width, layers * slots * 3)
        logits = torch.tensor([0, 0, 0, 0, -4, -4, -4], dtype=torch.float64)
        self.gates = nn.Parameter(
            logits.repeat(layers, slots, 1), requires_grad=kind != "scaled_gate_fixed"
        )
        self.context_gates = (
            nn.Linear(width, layers * slots * len(GATE_MENU), bias=False).double()
            if kind == "scaled_gate_context"
            else None
        )
        if self.context_gates is not None:
            with torch.no_grad():
                self.context_gates.weight.zero_()
        self.reset = (
            nn.Parameter(torch.zeros((), dtype=torch.float64))
            if kind in {"scaled_gate_reset", "scaled_gate_feedback"}
            else None
        )
        self.correction = (
            nn.Parameter(
                torch.zeros(2 if kind == "scaled_gate_feedback" else 1, dtype=torch.float64)
            )
            if self.reset is not None
            else None
        )
        self.register_buffer("operators", menu_operators(), persistent=False)
        # Use the same controller width for all five gate ablations.
        self.budget_count = (
            self.angles.weight.numel() + self.angles.bias.numel() + (width + 1) * self.gates.numel()
        )

    def forward(self, states: Tensor, features: Tensor) -> Tensor:
        angles = self.angles(features).reshape(len(features), *self.gates.shape[:-1], 3)
        logits = self.gates
        if self.context_gates is not None:
            logits = logits + self.context_gates(features).reshape(len(features), *logits.shape)
        unitaries = menu_unitaries(angles, logits.softmax(-1), self.operators)
        states = states[:, None]
        weights = states.real.new_ones(1)
        for layer, pairs in enumerate(self.pairs):
            for slot, (first, second) in enumerate(pairs):
                states = pair_action(states, unitaries[:, layer, slot], first, second)
            if layer + 1 == len(self.pairs) // 2 and self.reset is not None:
                assert self.correction is not None
                offset = self.correction[0]
                contrast = self.correction[1:].sum()
                branches = reset_branches(
                    states,
                    qubits(self.size) - 1,
                    torch.stack((offset - contrast, offset + contrast)),
                )
                states = torch.cat((states, branches), dim=1)
                weights = torch.stack((-self.reset, self.reset, self.reset)).sigmoid()
        return (word_measurement(states, self.size) * weights[None, :, None]).sum(1)


def z_signs(dimension: int) -> Tensor:
    bits = (torch.arange(dimension)[:, None] >> torch.arange(qubits(dimension))) & 1
    return (1 - 2 * bits).double()


class QCSEHead(nn.Module):
    """Contextual RX/RZ/CRZ angles in the original fixed gate order."""

    phase_basis: Tensor

    def __init__(self, size: int, layers: int, width: int) -> None:
        super().__init__()
        self.size = size
        self.layers = layers
        self.count = qubits(size * 2)
        self.weights = small_projection(width, layers * (3 * self.count - 1))
        z = z_signs(size * 2)
        crz = (1 - z[:, :-1]) * z[:, 1:] / 2
        self.register_buffer(
            "phase_basis", torch.cat((z, crz), dim=1).T.contiguous(), persistent=False
        )

    def forward(self, states: Tensor, features: Tensor) -> Tensor:
        weights = self.weights(features).reshape(len(features), self.layers, -1)
        for layer in weights.unbind(dim=1):
            for q in range(self.count):
                states = rotate(states, q, layer[:, 2 * q], "x")
            phase = (
                torch.cat((layer[:, 1 : 2 * self.count : 2], layer[:, 2 * self.count :]), dim=1)
                @ self.phase_basis
            )
            states = states * torch.exp(-0.5j * phase)
        return word_measurement(states, self.size)


class HamiltonianHead(nn.Module):
    """Contextual eigenphase shifts and interleaved local RZ phases."""

    signs: Tensor

    def __init__(self, size: int, layers: int, width: int, rank: int) -> None:
        super().__init__()
        self.size = size
        self.rank = min(rank, size * 2)
        self.factors = nn.Parameter(
            torch.randn(layers, size * 2, self.rank, 2, dtype=torch.float64) / (size * 2) ** 0.5
        )
        self.controls = small_projection(
            width, layers * self.rank + (layers - 1) * qubits(size * 2)
        )
        self.register_buffer("signs", z_signs(size * 2).T.contiguous(), persistent=False)

    def forward(self, states: Tensor, features: Tensor) -> Tensor:
        controls = self.controls(features)
        energies = controls[:, : len(self.factors) * self.rank].reshape(
            len(features), len(self.factors), self.rank
        )
        rotations = controls[:, len(self.factors) * self.rank :].reshape(
            len(features), len(self.factors) - 1, self.signs.shape[0]
        )
        for layer, factors in enumerate(self.factors):
            states = spectral_action(states, factors, energies[:, layer])
            if layer < len(self.factors) - 1:
                states = states * torch.exp(-0.5j * (rotations[:, layer] @ self.signs))
        return word_measurement(states, self.size)
