# Research direction and experimental contract

## Objective

Identify whether a quantum predictor—or a hybrid with a demonstrably essential
quantum mechanism—can outperform competitive classical models at comparable
parameter count or inference budget under an explicit physical cost model.

Current status from [experimental proofs](experiments/findings.md):
- Exact Hamiltonian learning and a coherence benefit are established on small
  controlled tasks (modular addition, UCI digits) and on Tatoeba's 8-qubit
  fixed-amplitude word baseline.
- No advantage over strong classical models (MLP or GRU), no coherence benefit
  on scaled language models, no long-context utility past ~16 tokens, and no
  coherent text generation have been demonstrated.

## Active model family

The repository keeps only the minimal set of models justified by large,
unambiguous experimental effects:

| Model kind | Description | Role |
|---|---|---|
| `adaptive` | Depth-1 local $R_Y$ product-state preparation on $n=\log_2(VA)$ qubits, $L$ low-rank spectral Hamiltonian stages $H_\ell(C)=Q_\ell\operatorname{diag}(e_\ell+s(C))Q_\ell^\dagger$ ($Q_\ell^\dagger Q_\ell=I_r$) interleaved with context-dependent local $R_Z$ phases, direct token-register Born measurement tracing out $A$ ancilla states | Lean scaled quantum predictor |
| `adaptive_mlp` | Parameter-matched classical MLP seeing the exact same product-state preparation, local $R_Z$ angles, and spectral shifts | Primary matched classical control |
| `hamiltonian` | Single dense $U=\exp(-iH)$ on fixed recency amplitudes with direct Born readout | Small-qubit exact reference |
| `dephased` | Same dense $H$ parameterization with diagonal input dephasing $\rho\mapsto\operatorname{diag}(\rho)$ before evolution | Pure-coherence ablation |
| `mlp` | Parameter-matched classical MLP seeing the same fixed complex amplitudes | Classical control for `hamiltonian` |
| `bigram`, `unigram` | Zero-parameter smoothed training-count distributions | Statistical floor |

In `adaptive`, each retained piece corresponds to a large verified effect:
1. Low-rank spectral evolution $H_\ell = Q_\ell\operatorname{diag}(e_\ell+s(C))Q_\ell^\dagger$
   cuts simulator complexity from $O(D^3)$ to $O(D r^2)$, enabling 10–16 qubit runs.
2. Traced-out ancilla qubits ($A \ge 2$) lift measurement from rank-1 basis
   projection to rank-$A$ POVM readout (−0.24 nats at matched parameters).
3. Depth-1 local $R_Y$ product-state preparation beats fixed recency amplitudes by
   −1.08 nats on byte-BPE while staying separable (depth 1 on hardware).
4. Context-dependent $R_Z$ interleaving and adaptive eigenvalue shifts beat
   parameter-matched static Hamiltonians (−0.055 nats, +1.15 pp S).

All small/confounded classical-preprocessing additions (`prior` count-amplitude
tables, per-feature softmax lag tables, query/key selectors) and all disproven
families (raw QCSE, differentiable gate menus, mid-circuit measure/reset/feedback,
rotated readout, sequential prep, block streaming, sector segmentation, direct
success loss, older-context dropout, post-Adam factor normalization) have been
removed from `src/`. See [findings](experiments/findings.md) for the raw data
justifying each removal.

## Experimental contract

Every future experiment must satisfy these rules before claiming an improvement:

1. Separate metrics: train on NLL (proper scoring rule), and always report NLL,
   bits per byte, expected one-shot sampling success
   $S = N^{-1}\sum_i p_\theta(y_i\mid C_i)$, and argmax accuracy separately.
   Never treat argmax accuracy as a single-shot quantum measurement score.
2. Slice out trivial tokens: always report non-whitespace (and known-word)
   buckets alongside aggregates so standalone spaces (30–42% in separate-space
   BPE) or UNK (41.8% in small word vocabularies) cannot mask failure.
3. No data leakage or silent test reuse: fit tokenizers, vocabularies, and count
   statistics on training articles only; enforce normalized article/sentence-group
   disjoint splits; lock checkpoint selection before scoring held-out test once.
   Do not run long sequential architecture searches on a single tiny reused
   validation slice.
4. Honest attribution: pair every quantum change with independently retrained
   controls (dephased control, `--freeze-core`, parameter-matched same-input
   classical baseline, and strong classical reference such as MLP or GRU). Count
   all classical preprocessing tables, embeddings, state-preparation costs, and
   hardware compilation overhead explicitly.
5. Physical realism: a statevector has $2^n$ amplitudes and a dense Hermitian
   matrix has $4^n$ real parameters. Exact classical gradients and general unitary
   compilation are simulator tools, not free hardware primitives.

## Open scientific bottlenecks

Future research should attack these core blockers rather than adding small
classical preprocessing tweaks:

1. Coherence deficit in language: dephasing beat coherence on ancilla, segmented,
   and persistent-memory language models. Identifying *why* off-diagonal phase
   terms fail to help (or hurt) next-token likelihood is prerequisite to any
   genuine quantum advantage.
2. Born-rule sharpness gap: quantum models consistently trail matched classical
   models by 10–15 pp on non-whitespace sampling success even when NLL gaps are
   smaller, because unitary quadratic forms $p(y)=|\langle y|U|\psi\rangle|^2$
   struggle to concentrate probability mass like a softmax head.
3. Context horizon: both pooled-context Hamiltonians and 4–5 qubit dissipative
   routed quantum memories saturate at ~16 tokens while classical GRUs keep
   improving to 128 tokens.
4. Cleaner tokenization: adopt whitespace-aware BPE (merging leading spaces into
   subwords, cutting standalone spaces from ~37% to ~3–5%) before running new
   large-scale language benchmarks.
