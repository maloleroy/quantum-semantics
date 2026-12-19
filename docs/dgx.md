# Running CUDA experiments on the DGX A100

Use SSH alias `dgx` (account `quantum-ml-2026`). All models, training,
evaluation, prediction, and generation run on both CPU and CUDA. Laptop commands
default to CPU; `dgx.sbatch` enforces CUDA and fails fast rather than falling
back to CPU.

## Setup and submission

Sync code and source corpus to a clean checkout on the DGX, install the locked
CUDA environment once, and verify with the test suite:

```bash
rsync -aR --exclude=__pycache__ src tests data/wikitext-2-raw-v1 README.md \
  pyproject.toml uv.lock .python-version dgx.sbatch dgx:quantum-semantics-cuda/
ssh dgx
cd ~/quantum-semantics-cuda
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked --no-group cpu --extra cuda
mkdir -p output/slurm
sbatch --wait --job-name=qcse-tests dgx.sbatch
```

For strict Pyright on a DGX without system Node, bootstrap Node once via
`PYRIGHT_PYTHON_NODE_VERSION=22.16.0 uv run --no-sync pyright .`.

## Resource policy

`dgx.sbatch` defaults to `prod10` with one `nvidia_a100_1g.10gb` MIG slice, 4
CPUs, and 30 minutes. Keep this default unless measured memory or a documented
compute/time budget requires a full 80 GB A100; when escalating, override both
`--partition` and `--gres` together and never alter a scientific batch or update
budget just to fit:

```bash
sbatch --partition=prod80 --gres=gpu:nvidia_a100-sxm4-80gb:1 \
  --job-name=qcse-train --time=02:00:00 dgx.sbatch uv run qcse train \
  --dataset output/DATASET/dataset.npz --output output/dgx-runs \
  --models adaptive adaptive_mlp --rank 128 --recent-window 16 \
  --epochs 30 --batch-size 512 --lr 0.003 --seeds 11 --device cuda --threads 4
```

After submitting a Slurm job, run `dgx start` on the local laptop (or
`bash -ic 'dgx start'` in non-interactive shells) to get notified when the queue
empties. Verify `sacct` exit status `0:0`, `device: cuda` in `fit.json`, and
artifact hashes before claiming results.

## Verified CUDA simulator optimizations

All optimizations in `src/quantum.py` and `src/training.py` (Gram-Cholesky fast
QR with conditioning and orthogonality fallback to Householder QR, real-GEMM
first-stage projection with half-register phase fusion, target-only final
contraction, cached fixed bases during evaluation/generation, resident `int16`
contexts, and fused CUDA Adam) match unoptimized double-precision references to
≤1.5×10⁻¹⁵ in probabilities and ≤4.6×10⁻¹⁶ in gradients.

On one 10 GB A100 MIG slice (16-qubit, rank-128 `adaptive`, batch 512, double
precision; [dgx-hamiltonian-optimization.csv](experiments/dgx-hamiltonian-optimization.csv)):

- Update time: 527.69 ms → 244.38 ms (2.16× faster)
- Peak allocated VRAM: 4,829 MiB → 3,685 MiB
- 32-token generation: 6.26 s → 0.35 s (17.9× faster)
