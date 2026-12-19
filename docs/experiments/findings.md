# Experimental proofs

Curated ledger of significant experimental results from this repository. Every
number below comes directly from the raw CSV tables retained in this directory.
Incremental tweaks that gave small (<1–2.5%), confounded, or non-detrimental
changes were demoted and pruned from the active codebase; they are audited in
Section 3 so they are not accidentally rediscovered or overstated.

Notation: NLL is negative log-likelihood in nats (lower is better), S is ideal
expected one-draw sampling success $N^{-1}\sum_i p_\theta(y_i\mid C_i)$ (higher
is better), and argmax is top-1 accuracy (higher is better). Scores across
different corpora or tokenizers are not directly comparable.

## 1. Established positive proofs

### 1.1 Trainable Hamiltonian evolution uses coherence on controlled tasks

Locked held-out test means across five seeds ([controlled-test.csv](controlled-test.csv)):

| Task | Qubits / params | Coherent H NLL / Top-1 | Dephased H NLL / Top-1 | Matched MLP NLL / Top-1 |
|---|---:|---:|---:|---:|
| Modular $(a+b)\bmod 16$ | 4 / 256 | 0.0001 / 100.00% | 2.8049 / 8.33% | 2.8134 / 5.42% |
| UCI handwritten digits | 6 / 4,096 | 1.0475 / 91.96% | 1.7683 / 61.88% | 0.1821 / 95.43% |

On digits, coherent NLL (1.0475) strictly beats the analytical lower bound
(1.3301) for any completely dephased input under the same rank-4 readout. Both
tasks verify that exact Hermitian gradient learning exploits phase interference;
neither establishes superiority over general classical algorithms.

### 1.2 Basic Hamiltonian learning and coherence transfer to small-vocabulary language

Tatoeba locked held-out test (8,192 targets, 7,225 sentence groups, $V=256$
words, $W=4$, 8 qubits, three confirmation seeds; [tatoeba-test.csv](tatoeba-test.csv)):

| Predictor | Params | Test NLL | Test S | Test argmax |
|---|---:|---:|---:|---:|
| Initial coherent H | 65,536 | 6.5861 | 1.91% | 2.57% |
| Trained coherent H | 65,536 | 3.5974 | 6.76% | 24.21% |
| Retrained dephased H | 65,536 | 3.6683 | 5.71% | 19.51% |
| Training bigram | 0 | 2.6877 | 19.90% | 34.46% |
| Matched classical MLP | 64,852 | 2.6205 | 24.77% | 38.29% |

Coherent H beats retrained dephased H by −0.0709 nats (95% group bootstrap
[−0.0830, −0.0594]) and +1.05 pp S ([+0.99, +1.11] pp), while trailing both the
bigram and matched MLP by ~1 nat and 18 pp S.

### 1.3 Four structural design choices produce large within-quantum gains

These four changes produced clear, substantial improvements and form the entire
retained `adaptive` model in `src/models.py`:

| Design choice | Comparison (WikiText-2 validation, 4,096 targets) | NLL change | S change | Raw data |
|---|---|---:|---:|---|
| Low-rank spectral H ($H=Q\operatorname{diag}(e)Q^\dagger$) | Exact subspace unitary; cuts $O(D^3)$ to $O(D r^2)$, enabling 10–16 qubit models | — | — | [lowrank-validation.csv](lowrank-validation.csv), [dgx-hamiltonian-optimization.csv](dgx-hamiltonian-optimization.csv) |
| Traced-out ancilla qubit | 10-qubit ancilla vs 9-qubit word-only at matched 262k params (words, $V=512$) | −0.2365 (3.8744 → 3.6379) | +2.43 pp (11.58% → 14.01%) | [lowrank-validation.csv](lowrank-validation.csv), [ancilla-validation.csv](ancilla-validation.csv) |
| Learned depth-1 local RY product state | Replaces fixed recency amplitudes on byte-BPE ($V=512$, $W=128$) | −1.0798 (4.2773 → 3.1975) | +16.11 pp (5.68% → 21.79%) | [product-validation.csv](product-validation.csv) |
| Adaptive spectral eigenvalues + learned RZ interleaving | Parameter-matched adaptive vs static rank-176 (752k params, BPE $V=512$) | −0.0551 (2.7558 → 2.7007) | +1.15 pp (24.62% → 25.77%) | [adaptive-spectrum-validation.csv](adaptive-spectrum-validation.csv), [adaptive-spectrum-paired.csv](adaptive-spectrum-paired.csv) |

In addition, expanding unique training positions at fixed update count produced
large, consistent NLL reductions: −0.1208 nats from 131k to 524k unique targets
(2.9077 → 2.7870; [product-coverage-validation.csv](product-coverage-validation.csv))
and −0.0701 nats from 524k to 2.1M unique targets (2.5355 → 2.4655 across three
seeds; [coverage-seeds-seed-summary.csv](coverage-seeds-seed-summary.csv)). In
both cases, the equally exposed MLP improved by a larger margin.

### 1.4 Tokenization determines whether metrics measure language or whitespace

Word-level $V=512$ on WikiText-2 maps 41.80% of validation targets to `<unk>`
([ancilla-validation.csv](ancilla-validation.csv)). Standard separate-space byte
BPE eliminates UNK, but leaves standalone single-space tokens as 30.05% ($V=512$
WikiText-2), 41.82% ($V=4096$ WikiText-2), and 33.61% ($V=4096$ Simple English)
of all targets ([product-success-validation.csv](product-success-validation.csv),
[simple-wikipedia-report-scores.csv](simple-wikipedia-report-scores.csv)).
Merging leading spaces into subwords (whitespace-aware BPE) cuts standalone
spaces to 2.67% and reduces token density from 58.1–64.6 down to 37.9–43.6
tokens per 100 bytes ([simple-tokenizer-rates.csv](simple-tokenizer-rates.csv)).

### 1.5 Sequential routed quantum memory: thermodynamic laws and speedups

A separate branch (`routed-experts`, commit `79dfa06`) tested replacing
full-circuit-per-token context pooling with a persistent $P$-qubit quantum
memory register ($P=3\text{--}5$) and classically routed unitary experts on
normalized Simple English Wikipedia ($V=1024$ whitespace-aware ASCII BPE). Three
structural results are unambiguous ([routed-experts-validation.csv](routed-experts-validation.csv),
[routed-experts-speed.csv](routed-experts-speed.csv)):

1. Unitality constraint: purely unital updates on memory (`Q=0`, no swap cooling
   into freshly reset pure token qubits) cannot reduce memory entropy and yield
   zero context gain (`p2_unital_p4q0r4_bg`: NLL 4.075 at both ctx 1 and 128).
2. Cooling bandwidth condition: overwriting a $P$-qubit memory requires channel
   bandwidth $d_{\mathrm{chan}} \ge 2^P$; under-cooled registers saturate near
   maximally mixed states (purity 0.067–0.089 vs 0.416–0.434 when $d_{\mathrm{chan}} \ge 2^P$).
3. Simulator throughput: sparse token routing (14 qubits, 33.55M params) matches
   the 16-qubit full-circuit `adaptive` model's held-out NLL (3.5454 vs 3.5349)
   with zero classical context pooling, 6.7× faster training (50.2 vs 335.1 min),
   and 331× GPU / 1,737× CPU faster steady-state decoding (0.591 / 0.359 ms/tok
   vs 195.5 / 623.5 ms/tok). It was not merged into `src/` because dephasing its
   memory beat the coherent version (Section 2.2).

## 2. Established negative proofs

### 2.1 Classical predictors beat every quantum model tested at matched budgets

Full Simple English Wikipedia locked held-out test across all 11,736,548 unseen
targets (241,787 articles, $V=4096$ byte BPE, seed 11, 35.5M params each,
30,720 updates; [simple-wikipedia-report-scores.csv](simple-wikipedia-report-scores.csv),
[simple-wikipedia-report-paired.csv](simple-wikipedia-report-paired.csv)):

| Predictor | Test NLL | Bits/byte | Test S | Test argmax | Non-ws S | Non-ws argmax |
|---|---:|---:|---:|---:|---:|---:|
| Matched `adaptive_mlp` | 2.7560 | 1.748 | 41.57% | 49.88% | 17.30% | 25.17% |
| 16-qubit `adaptive` | 3.2179 | 2.041 | 30.66% | 44.20% | 6.18% | 15.45% |
| Training bigram | 3.7327 | 2.368 | 28.79% | 38.11% | 3.21% | 6.74% |
| Always space | ∞ | ∞ | 33.61% | 33.61% | 0.00% | 0.00% |

The MLP leads by 0.462 nats, +10.91 pp S ([10.64, 11.18]), +5.69 pp argmax
([5.56, 5.81]), and trains 4.4× faster (1h18m vs 5h43m).

Normalized Simple English locked held-out test across 16,384 unseen targets
(7,606 unseen articles, $V=1024$ whitespace-aware BPE;
[routed-experts-test.csv](routed-experts-test.csv),
[routed-experts-test-paired.csv](routed-experts-test-paired.csv)):

| Predictor | Params | Test NLL | Bits/byte | Test S | Test argmax |
|---|---:|---:|---:|---:|---:|
| Classical GRU (`p3b_gru_25m`) | 23.81M | 2.4388 | 1.482 | 36.37% | 47.89% |
| Classical GRU (`p3b_gru_h256`) | 1.31M | 2.7932 | 1.698 | 29.94% | 41.87% |
| `adaptive_mlp` (16-q baseline) | 34.05M | 2.9208 | 1.775 | 29.90% | 39.38% |
| Dephased routed (`ec256_deph`) | 33.55M | 3.4789 | 2.114 | 15.24% | 27.91% |
| 16-qubit `adaptive` | 34.05M | 3.5349 | 2.149 | 13.63% | 29.24% |
| Coherent routed (`ec256`) | 33.55M | 3.5454 | 2.155 | 14.40% | 28.20% |
| Training bigram | 0 | 3.8512 | 2.341 | 9.21% | 18.95% |

On the smaller 524k-row WikiText-2 4,096-token run (three seeds, 4,096 reused
validation targets; [scale-12-4-replication-neural.csv](scale-12-4-replication-neural.csv)),
the 35.5M MLP overfit after epoch 3–4 under the unregularized fixed LR recipe
yet still beat 16-qubit `adaptive` by +4.67 pp S (41.99% vs 37.32%) and +1.20 pp
non-whitespace argmax (15.72% vs 14.52%) with statistically tied NLL (3.158 vs
3.179). That overfitting artifact disappeared completely on the 14.5M-position
Simple English test above.

### 2.2 Coherence hurts or fails to help on every scaled language architecture

Unlike Tatoeba's 8-qubit fixed-amplitude word state, removing coherence improved
NLL in every richer language architecture tested:

- Word-level ancilla ([ancilla-validation.csv](ancilla-validation.csv)):
  dephased NLL 3.5954 beats coherent 3.6379 (−0.0425 nats) and improves known-word S.
- Segmented recent/older streams, three seeds ([segmented-large-summary.csv](segmented-large-summary.csv)):
  removing cross-sector coherence improves NLL from 3.5655 to 3.4884 (−0.0771 nats).
- Persistent quantum memory, locked held-out test across four matched pairs and
  two seeds ([routed-experts-test.csv](routed-experts-test.csv),
  [routed-experts-test-paired.csv](routed-experts-test-paired.csv)): completely
  dephasing the memory register between tokens improves NLL by −0.051 to −0.069
  nats and S by +0.53 to +0.96 pp in every pair (all four 95% CIs exclude zero;
  best pair 3.4789 vs 3.5454 NLL, 15.24% vs 14.40% S).

### 2.3 Raw QCSE, differentiable gate menus, and mid-circuit feedback fail

- Raw QCSE (numerical-ID encoding + RX/RZ/CRZ ansatz + independent-bit marginal
  readout) stays near uniform on WikiText-2 $V=4096$: three-seed NLL 8.1721
  (uniform $\ln 4096 = 8.318$), S 0.04%, argmax 3.74%
  ([scale-12-4-replication-qcse.csv](scale-12-4-replication-qcse.csv)).
- At 4M trainable parameters on 32,768 WikiText-2 validation targets (three
  seeds, $V=4096$; [scaled-gate-search-means.csv](scaled-gate-search-means.csv),
  [scaled-gate-search-paired.csv](scaled-gate-search-paired.csv)):
  - `scaled_mlp`: 2.938 NLL / 42.41% S / 50.76% argmax
  - `scaled_hamiltonian`: 3.119 NLL / 38.52% S / 48.32% argmax
  - All five differentiable gate-menu / measure-reset / feedback circuits
    cluster at 3.427–3.432 NLL / 37.21–37.23% S — within 0.026 nats of the
    0-parameter bigram (3.453 NLL). Learning gate types worsens NLL vs fixed
    gates (3.431 vs 3.427); measure/reset and feed-forward shift NLL by ≤0.002
    nats (and <5×10⁻⁶ nats at $V=512$).
  - `scaled_qcse` (with 3.96M-param neural controller): 4.700 NLL / 26.93% S
    (worse than bigram and ~18× slower to train than Hamiltonian).
- Repeated mid-circuit parity measurement and feedback on the frozen 16-qubit
  Hamiltonian worsens NLL (3.1791 → 3.1808), and postselection degrades
  per-attempt NLL to 3.7175 and S to 22.67%
  ([hamiltonian-feedback-cascade.csv](hamiltonian-feedback-cascade.csv)).

### 2.4 Rejected architectural and optimization variants

Every mechanism below was tested with controls and rejected on unambiguous data:

| Rejected mechanism | Measured outcome | Raw data |
|---|---|---|
| Local rotated measurement basis (`--decoder rotated`) | Rank-128 NLL 2.9279 vs 2.9281 (−0.00025 nats), S drops 23.20% → 23.11%, ~4× slower | [product-readout-validation.csv](product-readout-validation.csv) |
| Direct one-shot success training (`--loss success`) | Quantum NLL collapses 2.928 → 8.097 (repetitive outputs); MLP collapses to 100% spaces (NLL 21.14) | [product-success-validation.csv](product-success-validation.csv) |
| Sequential token-ordered local RY/RZ prep | NLL regresses 2.967 → 3.117, S drops 23.17% → 21.32%, 3.44 h/fit | [sequence-validation.csv](sequence-validation.csv) |
| Chronological context-block streaming | NLL regresses 2.973 → 3.298, S drops 23.49% → 20.79% | [stream-validation.csv](stream-validation.csv) |
| Fixed random context phases | Worsens or ties static NLL (4.260 vs 4.011 dense; 3.883 vs 3.874 low-rank) | [lowrank-validation.csv](lowrank-validation.csv) |
| Post-Adam QR factor column normalization | Worsens NLL +0.2315 constant (2.432 → 2.664) and +0.0708 cosine (2.430 → 2.501) | [factor-norm-validation.csv](factor-norm-validation.csv) |
| Cosine LR schedule for quantum | Exact null: 2.7021 → 2.7013 (30 epochs), 2.4322 → 2.4299 (90 epochs); helps MLP (2.439 → 2.408) | [dgx-cosine-validation.csv](dgx-cosine-validation.csv), [factor-norm-validation.csv](factor-norm-validation.csv) |
| Long context beyond 16 tokens | 128-token pooled models lost or tied 16-token refits in 13 of 14 comparisons; routed quantum memory saturates completely at ctx 16 while GRU keeps improving to ctx 128 | [dgx-cosine-validation.csv](dgx-cosine-validation.csv), [position-seeds-seed-summary.csv](position-seeds-seed-summary.csv), [content-seeds-seed-summary.csv](content-seeds-seed-summary.csv), [depth-seeds-seed-summary.csv](depth-seeds-seed-summary.csv), [routed-experts-context.csv](routed-experts-context.csv) |

Autoregressive generation across every quantum model tested remains semantically
incoherent over 64 tokens.

## 3. Demoted incremental tweaks (pruned from active code)

A long sequential hill-climbing chain on WikiText-2 repeatedly reused the same
4,096 validation targets (60 articles) without scoring held-out test. Auditing
its raw three-seed summaries shows why those layers were pruned from `src/`:

| Pruned addition | Matched NLL delta | Relative NLL | Tradeoff / confound | Raw data |
|---|---:|---:|---|---|
| Bigram count-amplitude init (`prior` vs `adaptive`) | −0.0337 (2.7015 → 2.6678) | −1.25% | Hurts S (−0.23 pp: 25.74% → 25.51%); introduces an uncounted $V^2$ classical table and replaces depth-1 local RY prep with arbitrary-amplitude loading | [prior-seeds-seed-summary.csv](prior-seeds-seed-summary.csv) |
| Per-feature learned lag weights (`prior_position` vs capacity) | −0.0640 (2.6673 → 2.6033) | −2.40% | Classical softmax pooling; diagnostics show 96.1% recent weight collapsed onto lags 2–4 (vs 66.0% for decay 0.7), and 16-token short still beat 128-token (2.5949 vs 2.6033) | [position-seeds-seed-summary.csv](position-seeds-seed-summary.csv), [prior-position-profile.csv](prior-position-profile.csv) |
| Classical query/key selector (`prior_content` vs capacity) | −0.0254 (2.6012 → 2.5759) | −0.98% | Classical Q/K attention bolted onto context pooling; 16-token short still beat 128-token (2.5625 vs 2.5759) | [content-seeds-seed-summary.csv](content-seeds-seed-summary.csv) |
| 3rd stage vs matched width (`layers=3` vs rank 176) | −0.0291 (2.5646 → 2.5355) | −1.13% | Already a `--layers` hyperparameter (no extra code); 16-token short still won (2.5181); 4th stage vs width was null (−0.0015 nats, 2.4091 vs 2.4105) | [depth-seeds-seed-summary.csv](depth-seeds-seed-summary.csv), [depth-four-validation.csv](depth-four-validation.csv) |
| Full 128 vs 16 tokens on 2M pool (30 epochs) | −0.0120 (2.4775 → 2.4655) | −0.48% | Short still won S (28.60% vs 28.52%) and argmax (44.47% vs 44.10%); the NLL edge vanished back into noise at 90 epochs | [coverage-seeds-seed-summary.csv](coverage-seeds-seed-summary.csv) |

Even combining every one of those classical-preprocessing additions (`prior` +
learned positions + Q/K selector + 3–4 stages + 2M pool + 90 epochs) left the
quantum model trailing the simpler 750k-parameter `adaptive_mlp` by 0.24 nats
and 11–12 pp sampling success (2.465 vs 2.223 at 30 epochs; 2.409 vs 2.166 at
90 epochs).

## 4. Forensic recovery

Pruned historical reports, intermediate pilots, and unmerged prototypes remain
recoverable from Git history without cluttering `main`:

- Pre-remodel `main` (all 50 experiment reports and 53 models): commit `9376bd1`
- Sequential routed quantum experts code (`src/routed.py`): branch `routed-experts`, commit `79dfa06`
- Earlier Tatoeba/QCSE/graph studies: commits `fde4934` and `fb71a4a`
