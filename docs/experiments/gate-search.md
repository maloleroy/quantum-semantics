# Trainable gate types and ancilla reuse on WikiText-2

The [matched parameter comparison](#matched-parameter-comparison) covers
the contextual circuit, Hamiltonian and MLP at 23,660–24,582 trainable parameters.

## Designs

Each circuit starts with the square roots of the training-bigram probabilities
for the last token, with unigram fallback for a padded last position. Trainable
angles pool the last token, the preceding recent tokens and the older tokens
using the existing three-stream encoding (recent window 16). The 512-token word
register has nine qubits and one additional qubit starts in zero. Four layers
alternate adjacent pairs around a ring. Each layer has five two-qubit slots.
There is one joint token-register measurement per prediction and no classical
vocabulary head.

- **Learn the gate type.** Each slot has logits over identity, RX, RY, RZ,
  Hadamard and CNOT in either direction. The softmax coordinates scale the angles
  or powers of the corresponding unitary gates, composed in menu order. A
  one-hot vector recovers the named operation exactly. For Hadamard and CNOT,
  the fractional gate is $G^s=I+(e^{i\pi s}-1)(I-G)/2$, with $s$ given by the
  corresponding softmax coordinate. Fixing the fractions at
  their initial values gives a control with identical initial predictions and
  trainable rotation angles. Its fractional H and CNOTs remain active.
- **Choose gates by context.** A second model uses the same pooled three angles
  at a slot to shift its gate-type logits through a learned linear map. The
  map starts at zero, so this model and the static learned-menu model start
  with identical predictions for each seed.
- **Learn when to measure and reuse a qubit.** A trainable Bernoulli probability
  enables an optional Z measurement after layer two. When enabled, reset the
  ancilla to zero and apply a shared RY correction to the highest token qubit.
  The feedback variant also learns an opposite-signed correction for the two
  outcomes. The measurement probability starts at one half and both corrections
  start at zero. Both models then reuse the same ancilla in the remaining layers.
  Simulation retains a skip branch and one branch for each measurement outcome.
  The measurement branches keep their Born weights in their squared norms.
  The models sum all outcomes, so the resulting process is a linear channel on
  the density matrix for a fixed set of classical controls. The extra flexibility
  comes from a context-dependent input circuit, nonunitary reset and conditional
  control inside the circuit.

This uses a differentiable architecture-search idea with a small fixed hardware
schedule. The relaxation is a product of unitaries even away from a discrete
choice. An argmax projection at each slot is evaluated on the selected weights as
a separate diagnostic, without retraining. It can discard several rotations
used by the continuous model. Selecting a physical gate sequence at inference is
also context-dependent in the contextual variant. See the
[original differentiable quantum architecture search paper](https://arxiv.org/abs/2010.08561)
for a related approach based on sampling discrete circuits.

## Fixed comparison

Take 131,072 sorted training row IDs sampled without replacement with NumPy seed
20261125 from the [archived 2,097,152-row pool](coverage-seeds.md#fixed-inputs-and-exposure).
Preserve the training-only byte BPE, count tables and official article boundaries.
Use 512 tokens and 128-token contexts, with 4,096 validation targets and no test
scoring. Train seeds 11, 22 and 33 for eight logical epochs of 32,768 positions,
batch 512 (512 Adam updates each). Within a seed, all fits share the row
permutations. Use constant Adam 0.003, gradient norm clipping at 5, NLL training
and minimum validation NLL selection including epoch zero. Break ties by sampling
success and then earliest epoch.

Compare with the archived QCSE recipe (64 RX/RZ/CRZ layers, two-token encoder,
independent-bit readout), a contextual 3-stage rank-32 Hamiltonian (`prior`), its
approximately parameter-matched MLP (`prior_mlp`), and the fixed training bigram.
The Hamiltonian and MLP see the same count prior and all 128 input tokens, with
their own learned controls. They have larger trainable budgets than the local
circuits. QCSE uses its short encoder because the historical 16- and 128-token
controls failed to learn. Its reported sampling score is for the product of
estimated bit marginals. Relate this pilot to the
[longer-budget archived comparison](qcse-wikitext.md) separately.

Report aggregate and non-whitespace validation NLL, expected sampling success and
argmax accuracy. Use paired article intervals on the mean per-target differences
over seeds. Attribute an NLL improvement to trainable types only if the learned
menu beats the fixed-menu fit. Assess reset against the unitary learned menu and
the outcome-dependent term against shared correction with the same optional
measurement. Use one A100 1g.10gb slice per task in `prod10`, with CUDA
normalization, gradient and update checks on eight real full-size batches per
configuration before training. The elapsed-time and memory probes refer to a
single full-size update or forward batch, with checks included.

The supplementary compact baselines use two rank-one stages. They preserve the
bigram input and training schedule at roughly the trainable parameter count of
the local circuits. These fits were added during the pilot to check sensitivity
to the larger original reference budgets.

## Run and artifacts

The prepared dataset has SHA-256
`700a69de07748b20e0cf57bdd949837cb9f8ddbe8c1b7ff4ff11cc9716086739`.
The fixed row IDs, dataset manifest, Slurm scripts, locked weights, per-target
validation arrays, histories and audit code are under `output/gate-search/`.
The DGX checkout is `~/quantum-semantics-gate-search-20261125`. Array 12157 fit
the original screen, job 12162 fit the compact controls, and job 12164 was
submitted for CUDA replay and analysis.

After preparing the dataset and the CUDA environment, a single contextual-menu
fit can be reproduced through the DGX launcher.

```bash
sbatch dgx.sbatch uv run python -m src.cli train --dataset output/gate-search/dataset.npz \
  --output output/gate-search/reproduce --models gate_search_context \
  --layers 4 --recent-window 16 --seeds 11 --epochs 8 --epoch-examples 32768 \
  --batch-size 512 --lr 0.003 --loss nll --selection nll --device cuda --threads 4
```

## Matched parameter comparison

The contextual circuit retains four layers and one ancilla. The Hamiltonian
and MLP use the existing `prior` and `prior_mlp` models with two rank-three
stages and a 512-dimensional configuration. Control rank and register size
were chosen by parameter count before fitting. The three models share the
fixed training bigram, three pooled context streams, 128-token window, training
row schedules, eight epochs of 64 Adam updates and minimum validation NLL
selection.

All nine fits completed on DGX A100 10 GB MIG slices in array 12175. CUDA audit
12179 reproduced all nine selected validation records exactly. A laptop CPU refit
during the VPN outage independently matched the DGX results to a maximum
per-target difference of 2.15 × 10⁻¹¹. Evaluation uses the same 4,096
validation targets and three seeds as the original pilot.

| Model | Trainable parameters | Validation NLL | Expected sampling success | Argmax accuracy |
|---|---:|---:|---:|---:|
| Contextual gate menu | 23,660 | 3.05207 | 23.09% | 34.08% |
| Hamiltonian | 24,582 | 2.99432 | 23.41% | 34.94% |
| MLP | 24,129 | 2.99033 | 24.40% | 35.13% |

The Hamiltonian has 3.90% more trainable parameters than the circuit, and the
MLP has 1.98% more. Both beat the contextual circuit on all three metrics at
each seed. The Hamiltonian's mean NLL difference against the circuit is
−0.05776 with a paired 95% article interval [−0.06710, −0.04763].
The MLP's difference is −0.06174 [−0.07433, −0.04891]. On non-whitespace
targets the contextual circuit reaches 4.14341 NLL versus 4.06368 for the
Hamiltonian and 4.07529 for the MLP.

Raw QCSE in the original pilot has 1,664 trainable angles and uses a two-token
encoder. Achieving 23,660 trainable angles requires 910 layers at 26 angles per
layer. At batch 512, DGX probe 12178 measured 2.61, 5.12 and 7.62 GiB peak reserved
memory at 64, 128 and 192 layers. Linear extrapolation to 910 layers gives about
36 GiB. The 910-layer preflight, job 12180, waited for a full 80 GB A100 and
was canceled while queued when the work moved to the
[four-million-parameter comparison](scaled-gate-search.md).

[Matched per-seed metrics](gate-search-matched-scores.csv) ·
[Matched paired article intervals](gate-search-matched-contrasts.csv)

## Original pilot results

Three-seed means on 4,096 targets from 60 WikiText-2 validation articles.

| Model | Trainable parameters | NLL (nats) | Expected sampling success | Argmax accuracy |
|---|---:|---:|---:|---:|
| Fixed menu | 23,100 | 3.07318 | 22.86% | 33.98% |
| Learned menu | 23,240 | 3.05792 | 23.05% | 34.03% |
| Contextual menu | 23,660 | **3.05207** | 23.09% | 34.08% |
| Learned menu with measure/reset | 23,242 | 3.05792 | 23.05% | 34.03% |
| Learned menu with measure/reset and feed-forward | 23,243 | 3.05792 | 23.05% | 34.03% |
| Compact Hamiltonian | 20,994 | 3.02172 | 23.29% | 34.82% |
| Compact MLP | 20,516 | 2.99465 | 24.33% | 34.92% |
| Hamiltonian | 276,576 | 2.93247 | 23.74% | 35.56% |
| MLP | 276,398 | 2.92475 | 24.88% | 36.10% |
| QCSE | 1,664 | 5.29183 | 2.31% | 29.71% |
| Training bigram | 0 | 3.05926 | 23.16% | 34.03% |

Learning the menu improves NLL at every seed. Its mean change against the fixed
menu is −0.01527 nats with a paired 95% article interval [−0.01863, −0.01241].
Contextual gate selection contributes another −0.00584 [−0.00775, −0.00397].
The contextual menu improves on the training bigram by −0.00718
[−0.01187, −0.00286] nats. Both beat the fixed menu on expected sampling, and the
bigram still leads the contextual menu by 0.0715 percentage points on that metric.
The compact Hamiltonian and compact MLP beat the contextual menu by 0.03036
[0.02330, 0.03683] and 0.05742 [0.04610, 0.06851] nats, respectively.

The measure/reset arm shifts NLL by +0.0000047 nats against the unitary menu
[−0.0000123, +0.0000180]. Outcome-dependent feedback shifts NLL by +0.0000027
against shared correction [−0.0000071, +0.0000104]. The identical argmax scores and
near-identical sampling scores also show no practically detectable benefit in
this configuration.

### Discrete gates and sampling

Projecting each contextual slot to its highest-scoring gate raises NLL from
3.05207 to 3.06484 and lowers expected sampling from 23.09% to 22.86%.
This projection uses the learned angles without further training. The contextual
choices agree with each slot's modal gate on 99.11% of validation decisions and
select identity on 43.46%. No Hadamard or CNOT wins outright in the projected
menu. Those gates contribute through fractional powers in the continuous circuit.

The dynamic arms learn mean measurement probabilities of 47.28% with shared
correction and 45.42% with feed-forward. The near-zero performance differences
persist even with measurement enabled on a substantial fraction of runs.
Averaging measurement outcomes preserves a linear channel at fixed controls.

On the 2,851 non-whitespace targets, the contextual menu reaches 4.14341 NLL,
3.89% expected sampling and 6.61% argmax. The compact MLP reaches 4.08229,
4.38% and 8.21%, respectively. Two 32-token samples per selected seed-11 model
remain fragmented. One sampled continuation from each of the three sampled
gate models contains a NUL byte.

### Execution audit

All Slurm tasks completed with exit code 0. Circuit fits averaged 27 seconds
per unitary arm and 42 seconds per dynamic arm including selected-checkpoint
scoring. Full-batch preflight peak reserved memory was 0.315 GiB or less on
unitary arms and 0.561 GiB or less on dynamic arms. QCSE averaged just over
six minutes per fit. CUDA replay passed 51 focused tests and reproduced all 33
locked validation arrays exactly. The test split was excluded from scoring.

The per-target paired article intervals are conditional on these reused
validation articles and the three training seeds. The four-layer ring,
gate order and measurement location constrain the circuit search.

[Per-seed metrics](gate-search-scores.csv) · [Paired article intervals](gate-search-contrasts.csv)
