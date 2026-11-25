# Trainable gate types and ancilla reuse on WikiText-2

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
  one-hot vector recovers the named operation exactly. Fixing the fractions at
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
  outcomes. Both models then reuse the same ancilla in the remaining layers.
  Simulation retains three branches: skip, measure zero, and measure one.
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
