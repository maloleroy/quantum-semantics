# Four-million-parameter WikiText-2 comparison

## Data and optimization

Use the official WikiText-2 Raw article partitions and the verified 4,096-token
training byte-BPE codec from the [12+4-qubit run](scale-12-4.md). Expand the
deterministic preparation to 1,048,576 training positions and 32,768 validation
positions, with 128 preceding tokens. The count tables use the full training
partition. Audits compare the count tables and the stored 8,192 test positions
to the pinned archive. Test evaluation is excluded from this protocol.

Use seeds 11, 22 and 33, with matching training permutations within a seed.
Sample 524,288 positions without replacement each epoch from the training pool.
Fit for 12 epochs at batch 512, totaling 12,288 Adam updates and 6,291,456 token
exposures per model and seed. Train in double precision using a cosine schedule
from 0.001 to 0.0001 and gradient norm clipping at 5. Use token NLL for training
and choose the minimum validation NLL checkpoint, including epoch zero. Break
ties by higher expected sampling success and then earlier epoch.

## Models and parameter budgets

The shared controller architecture learns token embeddings, pools six context
distance bands, and maps their concatenation through two GELU layers. Every
model learns its own embeddings, feature map and prediction parameters from
scratch. The primary readout uses 4,096 output tokens. Quantum models prepare
the square roots of the training bigram and use a 12-qubit token register with
one ancilla. They use context features to control gates or Hamiltonians. The
MLP adds logits to the same bigram prior using a learned projection and tied
token embeddings.

The total trainable budget is near four million per arm. Fit head-dependent
hidden widths to that budget using the count of trainable weights. The five
gate variants use the same width and controller initialization. Report the
controller and prediction-head counts independently. The fixed bigram table
and nontrainable buffers are excluded from these counts.

| Arm | Prediction head |
|---|---|
| Contextual gate menu | Four layers, learned angles and context-dependent gate-type logits |
| Hamiltonian | Two joint rank-eight Hamiltonian stages, contextual eigenphase shifts and interleaved local phases |
| MLP | Contextual logit correction and tied token embeddings |
| QCSE-style | Four contextual RX/RZ/CRZ layers and the product of token-bit marginals |
| Fixed gate menu | Four layers with fixed menu weights and contextual rotation angles |
| Learned gate menu | Four layers with learned global type logits and contextual rotation angles |
| Learned menu with measure/reset | Optional mid-circuit ancilla measurement and reset with shared correction |
| Learned menu with feed-forward | The same instrument and a learned outcome-dependent correction |

Raw QCSE has 35 independent angles per layer at 4,096 tokens. It would require
114,286 layers to reach four million angles. The scaled QCSE-style arm retains
the fixed gate sequence and marginal readout and uses the shared learned
contextual input instead of the raw short-context encoder. Marginal sampling
remains a product of bit marginals. For the Born arms the simulator sums the
unobserved ancilla outcomes. The two dynamic arms also sum the exact skip and
measurement branches. The original [smaller screen](gate-search.md) gives the
gate menu and dynamic instrument definitions.

## Execution and reporting

Use CUDA on one `prod10` A100 10 GB MIG slice per fit. Before scientific
training, run full-batch probes for each arm and verify finite CUDA gradients,
parameter updates, probability mass and resource use. Preflight parameters
are discarded. Each fit retains locked weights, validation arrays and learning
histories, and logs validation metrics each epoch. Use paired article intervals
on seed-averaged differences. Report aggregate and non-whitespace NLL, bits
per byte, expected sampling success and argmax separately. Evaluate the training
bigram as a fixed count reference.

## DGX run

The prepared dataset SHA-256 is
`61fe0be257362c6512713dda82a2ad17e167a1dc6e49250f0d50950a5c600751`.
The pinned corpus has 4,996,569 eligible training targets. The sampled training
pool contains 1,048,576 of them. The new validation sample draws from all 60
official validation articles and uses the same training-only vocabulary and
counts as the 12+4 archive.

CUDA preflight **12182** passed 61 tests and completed seven full-size forward,
backward and Adam steps for each arm. Every arm fit a 10 GB slice. Parameter
counts are within 1.11% of one another.

| Arm | Controller parameters | Head parameters | Total | Peak reserved GiB |
|---|---:|---:|---:|---:|
| Contextual gate menu | 3,937,355 | 61,680 | 3,999,035 | 3.20 |
| Hamiltonian | 3,729,367 | 269,597 | 3,998,964 | 1.92 |
| MLP | 3,933,769 | 65,792 | 3,999,561 | 1.41 |
| QCSE-style | 3,960,664 | 39,064 | 3,999,728 | 5.92 |
| Fixed gate menu | 3,937,355 | 18,504 | 3,955,859 | 3.21 |
| Learned gate menu | 3,937,355 | 18,672 | 3,956,027 | 3.21 |
| Learned menu with measure/reset | 3,937,355 | 18,674 | 3,956,029 | 5.49 |
| Learned menu with feed-forward | 3,937,355 | 18,675 | 3,956,030 | 5.49 |

Slurm array **12183** runs 24 fits, with up to four concurrent tasks. The first
wave runs the contextual circuit, Hamiltonian, MLP and QCSE-style arm. Slurm
job **12184** depends on successful completion of all fits and replays the
checkpoints on CUDA before generating results and paired intervals. The laptop
DGX notifier is active.

Audit **12184** was cancelled while pending on 25 November 2026. The three
remaining fits in array **12183** continued running.

The batch probes project roughly 24 GPU-hours of optimizer updates, plus
validation, checkpoint scoring and queue time. The isolated DGX checkout is
`~/quantum-semantics-scaled-gates-20261125`. The matching local artifacts,
launch manifests, runner and retrieval script are under `output/scaled-gate-search/`.

[Full CUDA preflight data](scaled-gate-search-preflight.csv)

## Completed validation comparison

All 24 fit tasks finished with Slurm exit code `0:0`. An offline audit checked
the dataset and weight hashes, source locks, 12,288 updates per fit, best-epoch
selection and alignment of the saved validation targets and scores. The
cancelled GPU audit was not requeued. Results below summarize the saved
validation predictions from 32,768 targets. The held-out test remains unscored.

| Predictor | NLL (nats) | Bits/byte | One-draw success | Argmax |
| --- | ---: | ---: | ---: | ---: |
| MLP | 2.938 | 1.933 | 42.41% | 50.76% |
| Hamiltonian | 3.119 | 2.053 | 38.52% | 48.32% |
| Fixed gate menu | 3.427 | 2.255 | 37.22% | 45.44% |
| Learned menu with feed-forward | 3.428 | 2.256 | 37.22% | 45.44% |
| Learned menu with measure/reset | 3.428 | 2.256 | 37.21% | 45.45% |
| Learned gate menu | 3.431 | 2.258 | 37.22% | 45.40% |
| Contextual gate menu | 3.432 | 2.258 | 37.23% | 45.61% |
| Training bigram | 3.453 | 2.272 | 37.05% | 44.62% |
| QCSE-style | 4.700 | 3.093 | 26.93% | 44.04% |

Trained entries are means across seeds 11, 22 and 33. The MLP leads the
Hamiltonian by **0.182 nats per token**, **3.90 percentage points of one-draw
success** and **2.44 points of argmax accuracy** on the full validation sample.
The MLP leads on all three metrics at each seed. The paired 95% article
intervals for its success and argmax gains are [3.68, 4.12] and [2.13, 2.75]
percentage points.
On non-whitespace targets, the MLP reaches **9.50%** one-draw success and
**18.72%** argmax, versus **5.52%** and **13.74%** for the Hamiltonian.

The five gate-menu arms cluster between **3.427 and 3.432 nats**. Learning
global gate-type weights worsens NLL relative to the fixed menu by 0.0038
nats on average and at each seed. The contextual menu improves aggregate
argmax by 0.22 points over global weights, with the sign reversing at seed 22.
Measure/reset reduces NLL by 0.0023 nats relative to global weights. The
additional feed-forward correction changes NLL by −0.0005 nats relative to
measure/reset, with a paired 95% article interval of [−0.0017, +0.0007].
These differences are small relative to the gap between the menu arms and the
Hamiltonian. The QCSE-style model trails the training bigram on all four
aggregate metrics and takes about 2 h 26 min per fit, versus about 8 min for
the Hamiltonian and under 4 min for the MLP on the same slice class.

The paired intervals resample validation articles after averaging differences
across the three locked seeds. Validation also drove checkpoint selection, so
these intervals describe the saved validation comparisons conditional on the
fits.

[Per-seed scores](scaled-gate-search-scores.csv) ·
[Mean scores](scaled-gate-search-means.csv) ·
[Paired article intervals](scaled-gate-search-paired.csv)
