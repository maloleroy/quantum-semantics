# Running CUDA experiments on the DGX A100

Use SSH alias `dgx` (account `quantum-ml-2026`). The simulator supports CUDA for
all model families, training, evaluation, prediction and generation. Laptop
commands still default to CPU PyTorch. Intensive DGX work must use GPU; CPU
comparisons are limited to explicitly requested, bounded benchmarks.

## Install and submit

From the local checkout, copy code and the small source corpus to the separate
CUDA checkout used for verification:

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

The `cpu` dependency group is enabled by default for the laptop. Disable it when
selecting the conflicting `cuda` extra, which installs locked PyTorch 2.14.0+cu130
on Linux. This follows [uv's optional accelerator configuration](https://docs.astral.sh/uv/guides/integration/pytorch/).
Install dependencies before submitting; never copy the laptop's `.venv`.
For strict Pyright on a DGX without system Node, bootstrap a stable version once:
`PYRIGHT_PYTHON_NODE_VERSION=22.16.0 uv run --no-sync pyright .`.
This avoids nodeenv selecting an unsupported alpha release.

`dgx.sbatch` defaults to `prod10`, one `nvidia_a100_1g.10gb` A100 MIG slice,
four CPUs and 30 minutes. Prefer this allocation for future tests and experiments
to reduce queue pressure; use `prod80` only when needed.
It sets `QCSE_DEVICE=cuda`, requires CUDA tests, preserves Slurm's
`CUDA_VISIBLE_DEVICES`, and verifies a real GPU tensor allocation before running.
It exports `UV_NO_SYNC=1` so plain `uv run` uses the prepared CUDA environment
instead of reverting to the default CPU dependency group. Outside the batch
script, use `uv run --no-sync ... --device cuda` after CUDA setup. Missing CUDA
raises an error; there is no silent CPU fallback.

The full A100 is the verified performance configuration. The 10 GB MIG slice has
fewer compute resources; the speedups below do not establish its speed. Before
escalating, check peak GPU memory and representative forward/backward throughput
on `prod10` using the declared dataset, model and batch size. Use `prod80` when
measured memory needs exceed the slice or a documented compute/time requirement
justifies a full GPU. Record the reason in the experiment protocol. Preserve the
scientific batch/update budget when choosing resources.

Override both the partition and GPU type when a full A100 is justified:

```bash
sbatch --partition=prod80 --gres=gpu:nvidia_a100-sxm4-80gb:1 \
  --job-name=qcse-train --time=02:00:00 dgx.sbatch uv run qcse train \
  --dataset output/DATASET/dataset.npz --output output/dgx-runs \
  --models adaptive adaptive_mlp --rank 128 --recent-window 16 \
  --epochs 30 --seeds 11 --batch-size 1024 \
  --loss nll --selection nll --device cuda --threads 4
```

Slurm command-line options override the script defaults. Historical protocols,
results and retained scripts under `output/` may still name `prod80`; review their
resource requests before reusing them. Keep running jobs and their source
checkouts unchanged.
Logs must exist before submission because Slurm opens them before running the script.

## Run an experiment

Copy prepared NPZ data explicitly, or prepare a corpus in an allocation. To use
[Simple English Wikipedia](../data/simple-wikipedia-20231101/README.md), copy its
three exported JSONL files to `data/simple-wikipedia-20231101` in the DGX checkout
and pass that directory as `--data`.

```bash
sbatch --wait --job-name=qcse-prepare dgx.sbatch uv run qcse prepare \
  --data data/wikitext-2-raw-v1 --tokenizer byte-bpe \
  --output output/dgx-data --vocabulary 512 --window 128 \
  --train-limit 256 --validation-limit 64 --test-limit 64
```

For research fits, use the declared dataset, model configuration and budget.
For example, with a prepared 512-token, 128-context WikiText dataset:

```bash
sbatch --job-name=qcse-train --time=02:00:00 dgx.sbatch uv run qcse train \
  --dataset output/DATASET/dataset.npz --output output/dgx-runs \
  --models adaptive adaptive_mlp --rank 128 --recent-window 16 \
  --epochs 30 --seeds 11 --batch-size 1024 \
  --loss nll --selection nll --device cuda --threads 4
```

This is a command template, not a new research protocol: changing batch size
changes optimizer updates and must be declared before a scientific comparison.
Use adequately sized batches for GPU throughput. Tiny tests or single-token
inference can be slower on GPU because launch overhead dominates.

`--threads` controls CPU support threads, not GPU parallelism. Keep models and
forward/backward tensors on CUDA. Custom Python runners must explicitly pass
`device="cuda"` to `train`, `fit`, `build_model` or `load_predictor`; their API
default stays CPU. Training data are resident on the selected device; reduce
data/batch size if the dataset and model exceed VRAM. Legacy CPU-only launchers
must be updated before using them for intensive DGX work.

Training locks validation-selected weights without scoring test. After completion,
use the printed run path:

```bash
sbatch --wait --job-name=qcse-evaluate dgx.sbatch uv run qcse evaluate \
  --run output/dgx-runs/run-REPLACE --device cuda --threads 4
sbatch --wait --job-name=qcse-predict dgx.sbatch uv run qcse predict \
  --run output/dgx-runs/run-REPLACE --fit adaptive-s11 --text 'The history of' \
  --device cuda --threads 4
```

Declare selection before training and lock weights before held-out scoring.
`evaluate` refuses to overwrite test scores. Sampling success, argmax accuracy
and NLL remain distinct. Checkpoints are portable CPU/GPU NPZ inference weights;
optimizer resume is not implemented. Keep the matching source checkout for each
run: evaluation/prediction check source and weight hashes. Do not change code or
dependencies beneath a running job.

## Completion notifications

After submitting a Slurm job, run `dgx start` on the laptop. It uses the local
systemd watchdog to notify when the user's Slurm queue becomes empty. Do not use
codex-long-jobs for new work. The helper is an interactive Bash function; from a
non-interactive command runner, use `bash -ic 'dgx start'`. `dgx status` shows the
watchdog status. This notification does not establish successful exit or artifact
integrity; inspect Slurm accounting and verify the results after it fires.

## Inspect and retrieve

```bash
squeue -u "$USER"
sacct -j JOBID --format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS
tail -f output/slurm/qcse-train-JOBID.out
cat output/slurm/qcse-train-JOBID.err
```

Require `COMPLETED` and exit `0:0`, then check fit/run metadata for `device: cuda`
and the accelerator name. Logs use job name and ID. From the laptop:

```bash
rsync -a dgx:quantum-semantics-cuda/output/dgx-runs/run-REPLACE/ output/dgx-result/
rsync -a dgx:quantum-semantics-cuda/output/slurm/ output/dgx-slurm/
```

For several commands in one allocation, use a `set -euo pipefail` shell script
under `output/` and submit `sbatch dgx.sbatch bash output/experiment.sh`.

## Training and generation on the 10 GB slice, 28 November 2026

On one A100 MIG 1g.10gb, the eight measured models trained **1.24–11.06× faster per
update** with the optimized simulator. The largest improvement was raw QCSE with eight
layers, from 964 to 87 ms. The contextual gate circuit improved from 231 to 61 ms
and the feedback circuit from 456 to 105 ms. Their peak allocated memory fell from
2,084 to 1,113 MiB and 4,195 to 1,944 MiB respectively.
[Per-model update times and peak memory](experiments/dgx-training-optimization.csv).

Jobs 12439 and 12441 compared revisions `903fa6a` and `e4a0279` with PyTorch
2.14.0+cu130, seed 11, double precision, and 512 examples per update. Both used
the same 18 consecutive training batches from the 4,096-token WikiText dataset.
Times are medians of five synchronized blocks of three updates after three warmup
updates. Peak allocations include the model, optimizer and those resident batches.
The scaled models use their four-million-parameter screen configurations.
The adaptive pair uses 16 qubits and rank 128. Raw QCSE uses its 16-token encoder
and marginal readout. A separate full-depth probe completed seven 64-layer updates
at batch 512 with 524,288 resident training contexts, peaking at **8.36 GiB
allocated** and 8.53 GiB reserved on the same MIG profile (job 12436).

Two complete two-epoch fits on 4,096 training and 1,024 validation examples
included model construction, validation, selection, training-set scoring and file
writes. Feedback took 13.37 s before and 5.43 s after. Scaled QCSE took 16.59 s
before and 5.73 s after. Both selected the same epoch in each implementation,
and their saved per-example validation scores differed by at most 6.1e-14.
A separate CUDA comparison loaded the same perturbed weights into all 53 model
kinds. Maximum absolute differences were 1.3e-15 for word probabilities and
2.5e-15 for parameter gradients (rounded up).

Generating 32 tokens on the adaptive model took 6.26 s before and 0.35 s after.
The scaled MLP took 42.7 ms before and 24.8 ms after. These are medians of three
runs after warmup. Both reproduced their respective sampled sequences at seed 42
(jobs 12442 and 12443). Benchmark inputs, scripts and logs are identified in
the local `output/optimization/` tools and the DGX checkout `~/qcse-perf-20261128/`.

## Hamiltonian follow-up on the 10 GB slice

The 16-qubit, rank-128 adaptive Hamiltonian improved from 527.69 to 244.38 ms per
update. Peak allocated memory fell from 4,829 to 3,685 MiB. The rank-eight scaled
Hamiltonian improved from 24.73 to 18.32 ms. Both measurements use batch 512,
double precision, identical WikiText inputs and the update timing procedure above.
[Hamiltonian update measurements](experiments/dgx-hamiltonian-optimization.csv).

Profiling attributed 189 ms of the adaptive update to the two QR decompositions.
For tall CUDA factors, the new path uses a small Gram matrix and Cholesky
factorization. It checks orthogonality and conditioning before using the result,
with Householder QR for factors outside those bounds. The first evolution projects
the real input directly and forms its interleaved RZ phase from two half-registers.
Supported CUDA configurations compile the large elementwise phase update, which
adds a one-time compilation cost on a cold cache.

Three-epoch fits on 8,192 training and 1,024 validation examples took 42.43 to
38.07 s for adaptive and 2.98 to 3.73 s for scaled Hamiltonian, including startup
and checkpoint writing (jobs 12456–12457). Both implementations selected the
same epochs. The largest difference in saved validation arrays was 7.4e-12.
These short wall-clock measurements include costs outside steady-state updates.

The steady-state timings come from job 12458. During development, job 12453
replayed trained weights for both models and compared against the previous path.
The largest absolute differences were 1.5e-15 for word probabilities and 4.6e-16
for gradients. Raw measurements are in the DGX checkout
`~/qcse-hperf-20261128/`.

## Verified execution and performance, 2–3 November 2026

Slurm job **10773**, `prod80`, full A100, 16 allocated CPU threads, Python 3.12.3,
PyTorch 2.14.0+cu130 / CUDA 13.0. Final job **10843** on 3 November passed
**109 tests**, Ruff, strict Pyright and the prepare/train/evaluate/predict/generate/plot
CLI workflow. All four CLI fits and test metadata record CUDA execution.
CPU/GPU probabilities and gradients agree across all 33 model kinds; locked
training, scoring, checkpoint portability and repeatable GPU generation pass.
The laptop separately passes 75 CPU tests and skips the 34 CUDA checks.

Three repeats per device used identical existing WikiText data (first 8,192 train and
first 1,024 validation rows), vocabulary 512, context 128, rank 128, two layers, seed 11,
two epochs, batches 1,024, Adam .001 and NLL selection. Both devices retain
float64/complex128. Timings synchronize CUDA and alternate device order. The
reported CPU baseline is the faster median of four and sixteen threads; GPU uses
four CPU support threads. All selected checkpoints agree within tolerance.

| Model | CPU fit median | CUDA fit median | Speedup | Update speedup |
|---|---:|---:|---:|---:|
| Adaptive quantum | 5.586 s | 1.348 s | **4.14×** | 5.09× |
| Matched adaptive MLP | 3.988 s | 1.210 s | **3.30×** | 2.88× |

Fit wall time includes model construction, transfers, optimization, validation,
selected-training scoring and artifact writing. It excludes interpreter startup,
input dataset loading/preparation, scheduler delay and CUDA context warmup.
Update timings separately use three warmup updates and three blocks of eight
synchronized updates. Profiling records 743/593 GPU kernels, including GPU matrix
products, for one quantum/MLP update; observed peak allocation stays below 326 MB.
The profiler's start/stop stderr messages are informational.

These are simulator throughput measurements, not quantum hardware speedup or new
predictive evidence. Benchmark test partitions were not scored. Compact evidence:
[fit timings](experiments/dgx-cuda-fits.csv), [update timings](experiments/dgx-cuda-steps.csv).
Raw logs, weights, arrays, hashes and generated benchmark tools are retained in
ignored `output/dgx-cuda/` and remote `~/quantum-semantics-cuda/output/`.
To repeat using the retained inputs/tools on the DGX:

```bash
sbatch --wait --partition=prod80 --gres=gpu:nvidia_a100-sxm4-80gb:1 \
  --cpus-per-task=16 dgx.sbatch uv run python -m output.cuda_tools.benchmark
```

The benchmark creates `output/cuda-benchmark`; move an existing benchmark directory
aside before repeating. This command needs the retained `output/cuda-input/full.npz`
and generated tool; neither is a tracked source dataset or packaged CLI command.
The explicit full-GPU request reproduces the historical hardware comparison;
ordinary submissions use the `prod10` default.
