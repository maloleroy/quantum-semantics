# Routed Quantum Token Circuit with Persistent Memory

Declared and executed 27 November 2026 on branch `routed-experts` (isolated DGX checkout `~/quantum-semantics-routed-20261127`). This study moves from the project's full-circuit-per-token Hamiltonian architecture (`adaptive`, 16 qubits, classical context pooling over 128 tokens, benchmarked against the 27 November baseline prior to `main`'s 28–30 November CUDA optimizations) to the sequential **routed quantum expert token circuit** with a persistent quantum memory register, mid-circuit token measurement/reset, and classical routing into post-reset unitary experts.

**Decision (not adopted into `main` model code):** Despite large simulator throughput gains, this architecture does not yield a genuine quantum modeling improvement over the current best Hamiltonian model: held-out NLL is tied (`3.5454` vs `3.5349`), Top-1 accuracy is lower (`28.20%` vs `29.24%`), completely dephasing the memory register between tokens *improves* both NLL (`3.4789`, `−0.0665` nats) and one-draw sampling (`15.24%`, `+0.84 pp`) across all four matched pairs and two seeds, classical recurrent baselines remain far ahead (`2.4388` NLL for a matched-parameter GRU), and generated text remains incoherent. Only the theoretical constraints, measurements, and documentation are retained in `docs/`; the experimental model code stays unmerged (archived on local branch `routed-experts`, commit `79dfa06`).

All experiments use the pinned normalized Simple English Wikipedia snapshot (241,787 articles: 193,927 train, 23,956 validation, 23,904 test) with the training-fitted 1,024-entry whitespace-aware ASCII BPE tokenizer (`output/simple_ascii16/data/manifest.json`, verified by SHA-256).

## 1. Architecture and Theoretical Design Rules

At each token step $t$, an $N$-qubit token register $A$ ($V = 2^N = 1024$, $N=10$) interacts with a persistent $P$-qubit memory register $M$ ($D_M = 2^P$):

1. **Prompt phase (Mode P, non-conditioned)**: $A$ is reset to $|0\rangle_A$, prepared into $|x_t\rangle_A = X_{x_t}|0\rangle_A$, evolved jointly with $M$ under a classically routed unitary $U_{r(x_t)}$, and traced out to leave the next memory state $\rho_M^{(t+1)} = \operatorname{Tr}_A\!\left(U_{r(x_t)}(|x_t\rangle\langle x_t|_A \otimes \rho_M^{(t)})U_{r(x_t)}^\dagger\right)$.
2. **Generation phase (Mode G, conditioned)**: $A$ is measured directly in the computational basis with Born distribution $p(y \mid x_t, \rho_M^{(t)}) = \operatorname{Tr}_M\!\left(\langle y|_A U_{r(x_t)}(|x_t\rangle\langle x_t|_A \otimes \rho_M^{(t)}) U_{r(x_t)}^\dagger |y\rangle_A\right)$. Observing $y_t$ collapses $M$ to the conditioned post-measurement state $\rho_M^{(t+1)} = K_{x_t, y_t} \rho_M^{(t)} K_{x_t, y_t}^\dagger / p(y_t)$, and $|y_t\rangle_A$ feeds straight into the next expert $U_{r(y_t)}$ with no classical context pooling.

Five concrete expert families were implemented and verified against brute-force dense $(V D_M)\times(V D_M)$ unitaries (exact to $<10^{-12}$) and CUDA/CPU parity (all 208 tests passing in job 12311):

| Family | Key (branch `routed-experts`, `src/routed.py`) | Expert structure $U_{r(x)}$ | Step cost (train / decode) |
| --- | --- | --- | --- |
| Factorized swap-cooled expert | `routed_factorized` | $(U^{\mathrm{emit}}_{r_C(x)} \otimes I_{M_{\mathrm{keep}}})(I_{A_{\mathrm{rest}}} \otimes U^{\mathrm{mem}}_{r_G(x)})(X_x \otimes I_M)$ on $Q$ interface qubits ($d_Q = 2^Q$) and $R$ readout-control qubits | $O(B d_Q D_M^2)$ / $O(V d_Q + d_Q D_M)$ |
| Dephased-memory control | `routed_dephased` | Exact same operators as `routed_factorized`, with diagonal memory dephasing $\rho_M \mapsto \operatorname{diag}(\rho_M)$ after every token | Identical to `routed_factorized` |
| Genuinely shared block expert | `routed_shared`, `routed_shared_dephased` | $E$ experts each shared by $K = V/E$ tokens via unitary $(C_e \otimes I_M) G_e$ acting directly on $|x\rangle_A \otimes \rho_M$ without cancelling $X_x$ | $O(B K d_Q D_M^2)$ / $O(V d_Q + d_Q D_M)$ |
| Unrestricted Stinespring ceiling | `routed_stinespring` | Full Stinespring isometry $W_{r(x)} \in \mathrm{St}(V D_M, D_M)$ via Liouville superoperators | $O(B D_M^4)$ |
| Hardware-native gate circuit | `routed_gate` | Parameterized `RY`, `RZ`, bidirectional partial-SWAP (`XX+YY`), and `CNOT` ring generalizing the 5-qubit seed circuit | $O(B L V D_M)$ |
| Fast Walsh-Hadamard spectral | `routed_spectral` | $H^{\otimes N}$ on $A$ interleaved with low-rank spectral Hamiltonian stages on $A \otimes M$ | $O(B R V D_M)$ |

Analysis and controlled screens established three structural constraints governing any sequential routed quantum token circuit:

1. **Unitality / Entropy-Pumping Theorem**: If an expert updates $M$ only via $x$-controlled unitaries on $M$ (as in `Q=0` or the 5-qubit seed prototype), then $\Phi_x(\rho_M)$ is a unital CPTP map, so von Neumann entropy $S(\rho_M)$ is non-decreasing and memory cannot overwrite old information with new pure tokens. Empirically, `p2_unital_p4q0r4_bg` (`Q=0, R=4`) achieved zero context gain (`ctx1=4.075 -> ctx128=4.075`, NLL `4.075`, purity stagnating at `1.0` without writing context). Bidirectional interaction with the freshly reset pure token qubits $|x\rangle_A$ is mandatory to dump entropy into $A$ before reset.
2. **Kraus-Rank Cooling Bandwidth Condition ($d_{\mathrm{chan}} \ge D_M = 2^P$)**: To overwrite a $P$-qubit memory register ($D_M=2^P$) in a single step, the channel bandwidth $d_{\mathrm{chan}} = d_Q = 2^Q$ (or $K d_Q$ in `routed_shared`) must satisfy $d_{\mathrm{chan}} \ge D_M$. Under-cooled models saturate near maximally mixed memory (`p2_fact_p4q2_rand`, $d_Q/D_M = 4/16$: end purity `0.067`, normalized entropy `99.2%`, NLL `3.914`; `p2_fact_p4q3_bg`, $8/16$: purity `0.089`, entropy `93.4%`, NLL `3.755`). Once $d_{\mathrm{chan}} \ge D_M$, memory maintains a stable non-equilibrium steady state across 128 tokens (`p3c_fact_p4q5_ec256`, $32/16$: end purity `0.416`, entropy `49.7%`, coherence `0.166`; `p3b_fact_p5q5_ec64_f32`, $32/32$: end purity `0.372`, entropy `46.0%`, coherence `0.120`).
3. **Universal Capacity Bound and Born-Rule QR Geometry**: For any unitary $U_{r(x)}$ on $N+P$ qubits, $\sum_{y=0}^{V-1} \max_{\rho_M} p(y \mid x, \rho_M) \le D_M = 2^P$, bounding the number of distinct next-token distributions accessible from one memory state. Optimization of 1,024-dimensional QR-orthonormalized Born frames at uniform high Adam learning rates (`5e-3`) oscillates near zero amplitudes; unit-norm QR initialization, split learning rates (`lr_mem = 3e-3..4e-3`, `lr_emit = 1e-3..1.2e-3`), and shared emission experts (`E_C = 64..256` via `zipf_cluster` or `bigram_cluster`) resolved this instability cleanly.

## 2. Iterative DGX Campaigns (Phases 1 to 3C)

All GPU experiments ran on `prod10` (`NVIDIA A100-SXM4-80GB MIG 1g.10gb`, 4 CPUs, 8 GiB host RAM) with verified CUDA execution, replay audits (`max_nll_diff < 1e-10` in float64 and `< 1e-5` in float32), and locked selection by minimum Mode P NLL on the exact 4,096 validation targets of `simple_ascii16`.

- **Phase 1 (job 12313, 13-arm architecture & speed screen)**: Measured preflight throughput rejected full-statevector step simulators (`routed_gate`: projected 6.61 h for 0.4M tokens; `routed_spectral`: projected 1.47 h for 0.4M tokens) as 20–100× slower than factorized, shared-block, and Stinespring channel contractions (4–7 min for 3.15M tokens). Also exposed Born-rule QR overshooting at uniform `lr=5e-3`.
- **Phase 2 (job 12326, 16/16 `COMPLETED 0:0`, 8.39M token budget)**: Established unit-norm QR + split LR stability, confirmed the Unitality Theorem (`p2_unital_p4q0r4_bg`: `4.075` NLL vs `p2_fact_p4q3_bg`: `3.755` NLL), showed bigram-initialized sparse `E_C=1024` under-cooled models stall near epoch 0 while shared `E_C` / `routed_shared` (`3.742`) learn strongly from random initialization, and verified `float32` training with exact `float64` evaluation.
- **Phase 3A (job 12342, 10/12 `COMPLETED 0:0`, 8.39M token budget, full cooling $d_{\mathrm{chan}} \ge D_M$)**:
  - Scaling memory from $P=3 \to P=4$ improved both families cleanly (`p3a_fact_p4q5_ec64` `3.6357` vs `p3a_fact_p3q5_ec64` `3.6872`, `-0.0515` nats, CI `[-0.0629, -0.0405]`; `p3a_shared_e64_p4q1` `3.7470` vs `p3a_shared_e64_p3q1` `3.7836`, `-0.0366` nats, CI `[-0.0511, -0.0222]`).
  - Training directly in Mode G (`p3a_fact_p4q5_ec64_cond`, dividing by $\sqrt{p(y_t)}$ per step) degraded both Mode P (`4.2656`) and Mode G (`4.0600`) relative to contractive Mode P training (`3.6357` P / `3.6880` G). Mode P training transfers to Mode G generation with only `+0.02` to `+0.09` nats shift and slightly *higher* one-draw sampling success $S$.
  - Two `float64` $P=5$ arms OOM'd at batch 128 on 10 GiB MIG and were moved to `float32` training / `float64` eval at batch 64 in Phase 3B.
- **Phase 3B (job 12354, 8/8 tasks / 11 models `COMPLETED 0:0`) & Phase 3C (job 12366, 4/4 `COMPLETED 0:0`)**: Matched the exact 30-epoch budget of `simple_ascii16` (15,728,640 sequence slots, 14,681,415 non-pad target exposures vs `simple_ascii16`'s 14,459,318 unique positions). Scaling `E_C` across `64 -> 128 -> 256` monotonically improved both coherent (`3.5719 -> 3.5182 -> 3.4683` validation NLL) and dephased (`3.5141 -> 3.4811 -> 3.4091`) 14-qubit routed models. At matched parameter count (`33.55M` vs `34.05M`), `p3c_fact_p4q5_ec256` beat the old 16-qubit Hamiltonian (`3.4806` NLL, `14.40%` S) on validation NLL (`3.4683`) and one-draw sampling success (`15.26%` P / `15.53%` G) in 50.2 min instead of 5h 35m. Independent `seed=22` runs replicated the `E_C=128` coherent-vs-dephased ordering.

### Validation Summary at Matched 30-Epoch Budget (4,096 Targets)

| Model | Qubits | Params | Train time (`prod10`) | Peak VRAM | Val NLL (P) | Val bpb (P) | Val S (P / G) | Val Top-1 (P / G) | End purity / coh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training bigram | — | 0 | — | — | 3.781 | 2.340 | 9.92% | 19.21% | — |
| Old `adaptive` (full circuit/tok) | 16 | 34.05M | 335.1 min | 6.64 GiB | 3.4806 | 2.154 | 14.40% | 30.22% | — |
| Old `adaptive_mlp` | — | 34.05M | 73.0 min | 3.51 GiB | 2.8852 | 1.785 | 30.32% | 39.55% | — |
| `p3c_fact_p4q5_ec256` (coherent) | 14 | 33.55M | 50.2 min | 5.85 GiB | 3.4683 | 2.146 | 15.26% / 15.53% | 28.96% / 27.51% | 0.416 / 0.166 |
| `p3c_fact_p4q5_ec256_deph` | 14 | 33.55M | 50.4 min | 5.85 GiB | 3.4091 | 2.109 | 15.92% / 16.10% | 28.44% / 27.98% | 0.359 / 0.000 |
| `p3b_fact_p4q5_ec128` (seed 11) | 14 | 25.17M | 41.1 min | 5.79 GiB | 3.5182 | 2.177 | 14.91% / 15.12% | 28.34% / 26.76% | 0.434 / 0.148 |
| `p3b_fact_p4q5_ec128_deph` (s11) | 14 | 25.17M | 41.2 min | 5.79 GiB | 3.4811 | 2.154 | 15.20% / 15.28% | 27.49% / 27.37% | 0.354 / 0.000 |
| `p3c_fact_p4q5_ec128_s22` (s22) | 14 | 25.17M | 41.3 min | 5.68 GiB | 3.5434 | 2.193 | 14.63% / 14.94% | 27.98% / 26.98% | 0.432 / 0.171 |
| `p3c_fact_p4q5_ec128_deph_s22` | 14 | 25.17M | 41.3 min | 5.68 GiB | 3.4699 | 2.147 | 15.31% / 15.22% | 27.98% / 27.10% | 0.321 / 0.000 |
| `p3b_fact_p5q5_ec64_f32` | 15 | 20.97M | 52.5 min | 6.51 GiB | 3.5853 | 2.218 | 14.65% / 14.98% | 26.68% / 25.95% | 0.372 / 0.120 |
| `p3b_fact_p5q5_ec64_deph_f32` | 15 | 20.97M | 52.6 min | 6.51 GiB | 3.5433 | 2.192 | 15.63% / 15.80% | 26.88% / 26.93% | 0.279 / 0.000 |
| `p3b_shared_e32_p3q1` | 13 | 12.58M | 29.7 min | 2.25 GiB | 3.5790 | 2.215 | 13.24% / 13.05% | 26.49% / 25.27% | 0.530 / 0.110 |
| `p3b_gru_h16` ($h=D_M$) | — | 0.04M | 3.5 min | 0.14 GiB | 4.1628 | 2.576 | 11.68% | 20.48% | — |
| `p3b_routed_rnn_h16` | — | 2.79M | 9.8 min | 0.85 GiB | 3.2565 | 2.015 | 21.55% | 33.33% | — |
| `p3b_gru_h256` ($h=D_M^2$) | — | 1.31M | 5.0 min | 0.49 GiB | 2.7526 | 1.703 | 30.70% | 42.33% | — |
| `p3b_gru_25m` (param-matched) | — | 23.81M | 18.5 min | 1.67 GiB | 2.4371 | 1.508 | 36.71% | 47.44% | — |

## 3. Locked Held-Out Test Results (16,384 Targets, 7,606 Unseen Articles)

After locking all model selections and fixing a zero-measure Mode G conditioning normalization guard (`prob <= 1e-24` fallback preserving exact state norm), job `12371` (`COMPLETED 0:0`, 12:05) evaluated all locked checkpoints once on 16,384 held-out targets from 7,606 unseen test articles (15,481 non-whitespace, 903 whitespace), alongside the locked `simple_ascii16` seed-11 `adaptive` and `adaptive_mlp` checkpoints and training bigram.

| Model | Mode | All NLL | All bpb | All S | All Top-1 | Non-ws NLL | Non-ws S | Non-ws Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training bigram | fixed | 3.8512 | 2.3408 | 9.21% | 18.95% | 3.9605 | 8.16% | 17.41% |
| Old 16-q `adaptive` | full_circuit | 3.5349 | 2.1486 | 13.63% | 29.24% | 3.6584 | 11.88% | 26.65% |
| Old `adaptive_mlp` | full_circuit | 2.9208 | 1.7753 | 29.90% | 39.38% | 3.0290 | 27.96% | 37.34% |
| `p3c_fact_p4q5_ec256` | prompt | 3.5454 | 2.1549 | 14.40% | 28.20% | 3.6638 | 12.87% | 25.85% |
| `p3c_fact_p4q5_ec256` | conditioned | 3.6270 | 2.2045 | 14.65% | 26.78% | 3.7484 | 13.06% | 24.44% |
| `p3c_fact_p4q5_ec256_deph` | prompt | 3.4789 | 2.1145 | 15.24% | 27.91% | 3.5930 | 13.71% | 25.68% |
| `p3c_fact_p4q5_ec256_deph` | conditioned | 3.5047 | 2.1302 | 15.33% | 27.61% | 3.6192 | 13.77% | 25.40% |
| `p3b_fact_p4q5_ec128` (s11) | prompt | 3.5976 | 2.1867 | 13.96% | 27.53% | 3.7222 | 12.25% | 25.12% |
| `p3b_fact_p4q5_ec128_deph` (s11) | prompt | 3.5461 | 2.1554 | 14.49% | 27.32% | 3.6639 | 12.93% | 25.05% |
| `p3c_fact_p4q5_ec128_s22` (s22) | prompt | 3.6142 | 2.1967 | 13.72% | 27.15% | 3.7362 | 12.09% | 24.90% |
| `p3c_fact_p4q5_ec128_deph_s22` | prompt | 3.5455 | 2.1550 | 14.50% | 27.29% | 3.6658 | 12.76% | 25.05% |
| `p3b_fact_p5q5_ec64_f32` | prompt | 3.6737 | 2.2329 | 13.68% | 26.07% | 3.8005 | 11.91% | 23.71% |
| `p3b_fact_p5q5_ec64_deph_f32` | prompt | 3.6179 | 2.1990 | 14.64% | 26.79% | 3.7439 | 12.79% | 24.50% |
| `p3b_shared_e32_p3q1` | prompt | 3.6422 | 2.2138 | 12.46% | 26.15% | 3.7435 | 11.53% | 23.95% |
| `p3b_gru_h16` | prompt | 4.1937 | 2.5490 | 11.29% | 20.51% | 4.3411 | 9.66% | 17.75% |
| `p3b_routed_rnn_h16` | prompt | 3.3192 | 2.0175 | 20.93% | 33.03% | 3.4356 | 19.11% | 30.89% |
| `p3b_gru_h256` | prompt | 2.7932 | 1.6977 | 29.94% | 41.87% | 2.9017 | 27.87% | 39.73% |
| `p3b_gru_25m` | prompt | 2.4388 | 1.4824 | 36.37% | 47.89% | 2.5322 | 34.46% | 45.93% |

### Paired 95% Article-Bootstrap Contrasts on Held-Out Test (Mode P, All Targets)

| Candidate minus Reference | $\Delta$ NLL (nats) | $\Delta$ One-draw S (pp) | $\Delta$ Top-1 (pp) |
| --- | ---: | ---: | ---: |
| `p3c_fact_p4q5_ec256` − `old_adaptive` | +0.0104 [−0.0059, +0.0281] | **+0.77 [+0.48, +1.04]** | −1.04 [−1.64, −0.44] |
| `p3c_fact_p4q5_ec256_deph` − `old_adaptive` | **−0.0561 [−0.0771, −0.0356]** | **+1.60 [+1.24, +1.94]** | −1.33 [−1.98, −0.66] |
| `p3c_fact_p4q5_ec256` − `bigram` | **−0.3059 [−0.3472, −0.2654]** | **+5.18 [+3.88, +6.61]** | **+9.25 [+8.39, +10.08]** |
| `p3c_fact_p4q5_ec256` − `p3c_fact_p4q5_ec256_deph` | +0.0665 [+0.0563, +0.0771] | −0.84 [−0.98, −0.69] | +0.29 [−0.11, +0.71] |
| `p3b_fact_p4q5_ec128` − `p3b_fact_p4q5_ec128_deph` (s11) | +0.0514 [+0.0435, +0.0598] | −0.53 [−0.64, −0.42] | +0.21 [−0.21, +0.63] |
| `p3c_fact_p4q5_ec128_s22` − `p3c_fact_p4q5_ec128_deph_s22` | +0.0687 [+0.0607, +0.0767] | −0.78 [−0.88, −0.68] | −0.14 [−0.54, +0.25] |
| `p3b_fact_p5q5_ec64_f32` − `p3b_fact_p5q5_ec64_deph_f32` | +0.0558 [+0.0476, +0.0650] | −0.96 [−1.25, −0.69] | −0.72 [−1.09, −0.33] |
| `p3c_fact_p4q5_ec256` − `p3b_fact_p4q5_ec128` | **−0.0522 [−0.0661, −0.0383]** | **+0.44 [+0.32, +0.56]** | **+0.67 [+0.26, +1.05]** |
| `p3c_fact_p4q5_ec256` − `old_adaptive_mlp` | +0.6245 [+0.5978, +0.6521] | −15.50 [−16.15, −14.84] | −11.18 [−11.82, −10.50] |
| `p3c_fact_p4q5_ec256` − `p3b_gru_h256` | +0.7522 [+0.7253, +0.7797] | −15.54 [−16.19, −14.91] | −13.67 [−14.33, −13.03] |
| `p3c_fact_p4q5_ec256` − `p3b_gru_25m` | +1.1065 [+1.0667, +1.1460] | −21.97 [−22.56, −21.41] | −19.70 [−20.47, −18.87] |

Key scientific takeaways from the locked held-out test:

1. **Quantum architectural milestone**: Moving from a full 16-qubit circuit per token (`old_adaptive`, 34.05M params, classical 128-token context pooling) to the 14-qubit sequential routed quantum expert (`p3c_fact_p4q5_ec256`, 33.55M params, zero classical context pooling) achieves statistically equivalent held-out NLL (`3.5454` vs `3.5349`, CI crosses zero) and **significantly higher one-draw sampling success** (`14.40%` P / `14.65%` G vs `13.63%`, `+0.77 pp` P; non-whitespace `12.87%` vs `11.88%`), while training **6.7× faster** and decoding **331× faster** per token on GPU.
2. **Coherence attribution is decisively negative for NLL and sampling**: Across all four locked held-out pairs (`ec256`, `ec128 s11`, `ec128 s22`, `p5q5`), completely dephasing the memory register between tokens *improves* held-out NLL by `0.051–0.069` nats and one-draw sampling success by `0.53–0.96 pp` (all four 95% CIs exclude zero), with `p3c_fact_p4q5_ec256_deph` outright beating `old_adaptive` on both NLL (`3.4789`, `-0.0561` nats) and sampling (`15.24%`, `+1.60 pp`). Top-1 differences at $P=4$ are statistically unresolved (`-0.14` to `+0.29 pp`, CIs include zero) and favor dephased at $P=5$. Retaining off-diagonal quantum coherence between tokens does not currently help language modeling in this architecture.
3. **Strong classical recurrent models remain decisively ahead**: While `p3c_fact_p4q5_ec256` beats the training bigram (`3.8512`) and the tiny unrouted `p3b_gru_h16` (`4.1937`), every classical architecture with nonlinear activations and softmax output—including the 2.79M `p3b_routed_rnn_h16` (`3.3192`), 1.31M `p3b_gru_h256` (`2.7932`), 34.05M `old_adaptive_mlp` (`2.9208`), and 23.81M `p3b_gru_25m` (`2.4388`)—retains a large lead on all predictive metrics.
4. **Effective context horizon**: Context-length curves (`routed-experts-context.csv`) show strong drop from 1 to 16 tokens (`4.14 -> 3.55 -> 3.47` NLL for `p3c_fact_p4q5_ec256`) followed by saturation between 16 and 128 tokens, reflecting the contraction timescale of a finite 4- to 5-qubit dissipative quantum Markov channel.
5. **Generation quality**: Direct Born-rule samples (`routed-experts-samples.csv`) exhibit valid ASCII subwords and short local phrases (`he was a`, `a member of`, `football player`), but remain semantically incoherent over 64 tokens, and greedy argmax decoding falls into repetitive Wikipedia-table loops (`|| |-id=473`).

## 4. Training and Inference Speed Benchmarks (GPU and CPU)

Head-to-head latency and throughput were measured on both `prod10` (`NVIDIA A100-SXM4-80GB MIG 1g.10gb`, job 12370) and the 8-thread local laptop CPU (generating 64 tokens from a 32-token prompt, plus 128-token prompt batching). End-to-end routed latency (`gen64_total_ms`) includes fresh QR orthogonalization of all expert matrices on every call; steady-state per-token decode (`gen64_ms_per_token`) reflects deployed inference with frozen pre-materialized unitaries.

| Model | Params | Train (`prod10`) | GPU `gen64` total | GPU decode (ms/tok) | GPU tok/s | CPU `gen64` total | CPU decode (ms/tok) | CPU tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old `adaptive` (16-q) | 34.05M | 335.1 min | 12,510.5 ms | 195.48 | 5.1 | 39,902.1 ms | 623.47 | 1.6 |
| Old `adaptive_mlp` | 34.05M | 73.0 min | 283.0 ms | 4.42 | 226.1 | 682.8 ms | 10.67 | 93.7 |
| `p3c_fact_p4q5_ec256` | 33.55M | 50.2 min | **274.6 ms** | **0.591** | **1,692** | **409.0 ms** | **0.359** | **2,786** |
| `p3b_fact_p4q5_ec128` | 25.17M | 41.1 min | 229.7 ms | 0.587 | 1,704 | 317.0 ms | 0.380 | 2,634 |
| `p3b_fact_p5q5_ec64_f32` | 20.97M | 52.5 min | 157.0 ms | 0.589 | 1,697 | 374.5 ms | 0.928 | 1,078 |
| `p3b_shared_e32_p3q1` | 12.58M | 29.7 min | 134.7 ms | 0.553 | 1,808 | 262.2 ms | 0.425 | 2,352 |
| `p3b_routed_rnn_h16` | 2.79M | 9.8 min | 40.9 ms | 0.488 | 2,048 | 4.1 ms | 0.050 | 20,196 |
| `p3b_gru_h256` | 1.31M | 5.0 min | 19.8 ms | 0.293 | 3,418 | 18.6 ms | 0.245 | 4,075 |
| `p3b_gru_25m` | 23.81M | 18.5 min | 47.0 ms | 0.596 | 1,677 | 464.3 ms | 5.849 | 171 |

Because sparse token routing activates only one memory expert and one emission expert per token (~0.25% of parameters at 33.55M), `p3c_fact_p4q5_ec256` accelerates steady-state generation by **331× on GPU** and **1,737× on CPU** relative to `old_adaptive`, matches the dense 23.8M GRU on GPU (`0.591` vs `0.596` ms/tok), and runs **16.3× faster per decoded token on CPU** than the dense 23.8M GRU (`0.359` vs `5.849` ms/tok).

## 5. Artifacts and Data Tables

- [All 44 completed validation runs](routed-experts-validation.csv)
- [Locked held-out test scores (16,384 targets)](routed-experts-test.csv)
- [Paired 95% article-bootstrap held-out test intervals](routed-experts-test-paired.csv)
- [GPU and CPU speed benchmarks](routed-experts-speed.csv)
- [Context-length curves (1 to 128 tokens)](routed-experts-context.csv)
- [Quantum memory purity, entropy, and coherence trajectories](routed-experts-memory.csv)
- [Generated continuations](routed-experts-samples.csv)
