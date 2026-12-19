# Quantum language experiments

A lean CPU/CUDA simulator for trainable quantum Hamiltonians and
parameter-matched classical controls. The goal is a demonstrable quantum
advantage over strong classical models—not trainability alone.

Start with [research direction](docs/research.md) and the curated
[experimental proofs](docs/experiments/findings.md). In short: exact Hamiltonian
learning works and beats dephasing on small controlled tasks and Tatoeba
(6.76% vs 5.71% one-shot success), while strong classical baselines (MLP, GRU)
beat every quantum model tested so far (e.g., on 11.7M held-out Simple English
Wikipedia test targets, 35.5M-parameter `adaptive_mlp` reaches 2.756 NLL /
41.57% sampling success vs 3.218 / 30.66% for the 16-qubit `adaptive`
Hamiltonian).

## Layout

```text
src/                 typed simulator, models, data, metrics, training and CLI
tests/               scientific physics, gradient, leakage and CUDA parity tests
data/                source dataset download instructions and checksum manifests
docs/                research contract, dataset/DGX guides and curated CSV proofs
output/              ignored local datasets, run checkpoints, histories and plots
```

## Setup

```bash
uv sync --locked
uv run qcse --help
```

Laptop dependencies use CPU PyTorch (`cpu` group). For CUDA on the DGX A100,
install `--no-group cpu --extra cuda`; see [docs/dgx.md](docs/dgx.md).

## Models

| Kind | Description |
|---|---|
| `adaptive` | Depth-1 local $R_Y$ product state, $L$ low-rank spectral Hamiltonian stages with adaptive eigenvalues and interleaved local $R_Z$ phases, direct token-register Born readout |
| `adaptive_mlp` | Parameter-matched classical MLP seeing the same features as `adaptive` |
| `hamiltonian` | Dense exact $\exp(-iH)$ on fixed recency amplitudes with direct Born readout |
| `dephased` | Diagonal-dephased control for `hamiltonian` |
| `mlp` | Parameter-matched classical MLP seeing the same amplitudes as `hamiltonian` |
| `bigram`, `unigram` | Zero-parameter training-count baselines |

## Run an experiment

Prepare a dataset (train-only tokenizer/statistics, duplicate-safe article splits;
see [docs/datasets.md](docs/datasets.md)):

```bash
uv run qcse prepare --data data/simple-wikipedia-20231101 --tokenizer byte-bpe \
  --vocabulary 512 --window 16
```

Train and lock validation-selected checkpoints without scoring held-out test:

```bash
uv run qcse train --dataset output/dataset-.../dataset.npz \
  --models adaptive adaptive_mlp bigram --rank 128 --layers 2 --ancilla-size 2 \
  --epochs 30 --batch-size 512 --lr 0.003 --seeds 11
```

Score locked fits once on held-out test, sample/generate, or plot history:

```bash
uv run qcse evaluate --run output/run-...
uv run qcse predict --run output/run-... --fit adaptive-s11 --text "The history of "
uv run qcse generate --run output/run-... --fit adaptive-s11 --text "The history of " --steps 64
uv run qcse plot --history output/run-.../adaptive-s11/history.csv
```

Use `--freeze-core` on `adaptive` or `hamiltonian` for frozen-dynamics
attribution controls, `--lr-schedule cosine` for cosine decay, and
`--epoch-examples N` for fixed-budget logical epochs over a larger pool.

## Development

```bash
uv run ruff format .
uv run ruff check .
uv run pyright .
uv run pytest -q
```
