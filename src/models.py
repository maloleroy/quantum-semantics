"""Lean quantum Hamiltonian predictors and parameter-matched classical controls."""

from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor, nn

from .data import Dataset, bigram_probabilities
from .device import execution_device
from .encoding import amplitudes, pooled_angles, product_states
from .quantum import (
    dense_operator,
    first_spectral_phase,
    qubits,
    seed_random,
    spectral_action,
    target_spectral_probability,
)

ModelKind = Literal[
    "adaptive",
    "adaptive_mlp",
    "hamiltonian",
    "dephased",
    "mlp",
    "bigram",
    "unigram",
]
MODEL_KINDS: tuple[ModelKind, ...] = (
    "adaptive",
    "adaptive_mlp",
    "hamiltonian",
    "dephased",
    "mlp",
    "bigram",
    "unigram",
)


@dataclass(frozen=True)
class ModelConfig:
    kind: ModelKind
    size: int
    window: int
    layers: int = 2
    ancilla_size: int = 2
    rank: int = 32
    recent_window: int = 4
    freeze_core: bool = False

    def __post_init__(self) -> None:
        qubits(self.size)
        if self.ancilla_size != 1:
            qubits(self.ancilla_size)
        if self.kind not in MODEL_KINDS or min(self.window, self.layers, self.rank) < 1:
            raise ValueError("Invalid model configuration")
        if self.kind in {"adaptive", "adaptive_mlp"} and not 1 <= self.recent_window <= self.window:
            raise ValueError("Recent window must lie within [1, window]")
        if self.kind in {"adaptive_mlp", "mlp", "bigram", "unigram"} and self.freeze_core:
            raise ValueError("Freezing the quantum core is only defined for quantum models")


class WordModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, contexts: Tensor) -> Tensor:
        raise NotImplementedError

    def target_probabilities(self, contexts: Tensor, targets: Tensor) -> Tensor:
        return self(contexts).gather(1, targets[:, None]).squeeze(1)

    @property
    def protocol(self) -> str:
        if self.config.kind in {"hamiltonian", "dephased"}:
            return "joint Born measurement"
        if self.config.kind == "adaptive":
            return (
                "joint Born measurement"
                if self.config.ancilla_size == 1
                else "one vocabulary-register measurement; auxiliary register ignored"
            )
        return "classical categorical sampling; argmax is also available"


class HamiltonianModel(WordModel):
    """Exact dense exp(-iH) on fixed recency amplitudes, with a dephased control."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.coefficients = nn.Parameter(
            torch.randn(config.size**2, dtype=torch.float64) * 0.03,
            requires_grad=not config.freeze_core,
        )

    def target_probabilities(self, contexts: Tensor, targets: Tensor) -> Tensor:
        return self(contexts, targets)

    def forward(self, contexts: Tensor, targets: Tensor | None = None) -> Tensor:
        states = amplitudes(contexts, self.config.size)
        operator = dense_operator(self.coefficients, self.config.size)
        if targets is not None:
            rows = operator[targets]
            if self.config.kind == "dephased":
                return (states.abs().square() * rows.abs().square()).sum(1)
            return (states * rows).sum(1).abs().square()
        if self.config.kind == "dephased":
            return states.abs().square() @ operator.abs().square().T
        return (states @ operator.T).abs().square()


class ClassicalMLP(WordModel):
    """Parameter-matched classical MLP seeing the same fixed amplitudes as HamiltonianModel."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        hidden = max(1, (config.size**2 - config.size) // (3 * config.size + 1))
        self.network = nn.Sequential(
            nn.Linear(2 * config.size, hidden), nn.Tanh(), nn.Linear(hidden, config.size)
        ).double()

    def forward(self, contexts: Tensor) -> Tensor:
        states = amplitudes(contexts, self.config.size)
        return cast(Tensor, self.network(torch.cat((states.real, states.imag), 1))).softmax(-1)


def product_inputs(
    contexts: Tensor,
    table: Tensor,
    offsets: Tensor,
    config: ModelConfig,
    *,
    dtype: torch.dtype = torch.complex128,
) -> tuple[Tensor, Tensor]:
    controls = offsets + pooled_angles(contexts, table, config.recent_window)
    return product_states(controls[:, 0], dtype=dtype), controls[:, 1:]


def spectral_controls(contexts: Tensor, table: Tensor, config: ModelConfig) -> Tensor:
    """Pooled context features shifting each stage's Hamiltonian eigenvalues."""
    return pooled_angles(contexts, table, config.recent_window)[:, 0]


class AdaptiveModel(WordModel):
    """Depth-1 product preparation, adaptive low-rank Hamiltonians, direct Born readout."""

    basis_z: Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.dimension = config.size * config.ancilla_size
        count = qubits(self.dimension)
        rank = min(config.rank, self.dimension)
        train_core = not config.freeze_core
        self.factors = nn.Parameter(
            torch.randn(config.layers, self.dimension, rank, 2, dtype=torch.float64)
            / self.dimension**0.5,
            requires_grad=train_core,
        )
        self.energies = nn.Parameter(
            torch.empty(config.layers, rank, dtype=torch.float64).uniform_(-torch.pi, torch.pi),
            requires_grad=train_core,
        )
        self.token_angles = nn.Parameter(
            torch.randn(config.layers, 3, config.size, count, dtype=torch.float64) * 0.1
        )
        self.control_offsets = nn.Parameter(torch.zeros(config.layers, count, dtype=torch.float64))
        self.spectral_angles = nn.Parameter(
            torch.zeros(1, 3, config.size, rank, dtype=torch.float64),
            requires_grad=train_core,
        )
        indices = torch.arange(self.dimension)
        self.register_buffer(
            "basis_z",
            1 - 2 * ((indices[:, None] >> torch.arange(count)) & 1).double(),
        )

    def word_probabilities(self, states: Tensor) -> Tensor:
        return (
            states.abs()
            .square()
            .reshape(len(states), self.config.ancilla_size, self.config.size)
            .sum(1)
        )

    def target_probabilities(self, contexts: Tensor, targets: Tensor) -> Tensor:
        return self(contexts, targets)

    def forward(self, contexts: Tensor, targets: Tensor | None = None) -> Tensor:
        initial, controls = product_inputs(
            contexts, self.token_angles, self.control_offsets, self.config, dtype=torch.float64
        )
        shifts = spectral_controls(contexts, self.spectral_angles, self.config)
        if self.config.layers == 1:
            energies = self.energies[0] + shifts
            if targets is not None:
                return target_spectral_probability(
                    initial, self.factors, 0, energies, targets, self.config.size
                )
            states = spectral_action(initial, self.factors, energies, layer=0)
            return self.word_probabilities(states)
        states = first_spectral_phase(
            initial, self.factors, self.energies[0] + shifts, controls[:, 0], self.basis_z
        )
        for layer in range(1, self.config.layers):
            energies = self.energies[layer] + shifts
            if targets is not None and layer == self.config.layers - 1:
                return target_spectral_probability(
                    states, self.factors, layer, energies, targets, self.config.size
                )
            states = spectral_action(states, self.factors, energies, layer=layer)
            if layer < self.config.layers - 1:
                states = states * torch.exp(-0.5j * (controls[:, layer] @ self.basis_z.T))
        return self.word_probabilities(states)


class AdaptiveMLP(WordModel):
    """Parameter-matched classical MLP seeing the same features as AdaptiveModel."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        dimension = config.size * config.ancilla_size
        count = qubits(dimension)
        rank = min(config.rank, dimension)
        self.token_angles = nn.Parameter(
            torch.randn(config.layers, 3, config.size, count, dtype=torch.float64) * 0.1
        )
        self.control_offsets = nn.Parameter(torch.zeros(config.layers, count, dtype=torch.float64))
        self.spectral_angles = nn.Parameter(
            torch.zeros(1, 3, config.size, rank, dtype=torch.float64)
        )
        budget = config.layers * (2 * dimension + 1) * rank
        features = dimension + (config.layers - 1) * count + rank
        hidden = max(1, (budget - config.size) // (features + config.size + 1))
        self.network = nn.Sequential(
            nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, config.size)
        ).double()

    def forward(self, contexts: Tensor) -> Tensor:
        states, controls = product_inputs(
            contexts, self.token_angles, self.control_offsets, self.config, dtype=torch.float64
        )
        shifts = spectral_controls(contexts, self.spectral_angles, self.config)
        inputs = torch.cat((states, controls.flatten(1), shifts), 1)
        return cast(Tensor, self.network(inputs)).softmax(-1)


class CountModel(WordModel):
    """Parameter-free training-count bigram and unigram baselines."""

    prior: Tensor
    unigram: Tensor

    def __init__(self, config: ModelConfig, dataset: Dataset) -> None:
        super().__init__(config)
        counts = torch.tensor(bigram_probabilities(dataset.transitions, dataset.unigram))
        unigram = torch.tensor(dataset.unigram)
        # Final row handles -1 padding via unigram fallback.
        self.register_buffer("prior", torch.cat((counts, unigram[None]), dim=0))
        self.register_buffer("unigram", unigram)

    @property
    def device(self) -> torch.device:
        return self.unigram.device

    def forward(self, contexts: Tensor) -> Tensor:
        if self.config.kind == "unigram":
            return self.unigram.expand(len(contexts), -1)
        return self.prior[contexts[:, -1]]


def build_model(
    config: ModelConfig, dataset: Dataset, seed: int, device: str | torch.device = "cpu"
) -> WordModel:
    if config.size != dataset.size or config.window != dataset.window:
        raise ValueError("Model and dataset dimensions differ")
    target = execution_device(device)
    seed_random(seed)
    model: WordModel
    if config.kind == "adaptive":
        model = AdaptiveModel(config)
    elif config.kind == "adaptive_mlp":
        model = AdaptiveMLP(config)
    elif config.kind in {"hamiltonian", "dephased"}:
        model = HamiltonianModel(config)
    elif config.kind == "mlp":
        model = ClassicalMLP(config)
    else:
        model = CountModel(config, dataset)
    return model.to(target)
