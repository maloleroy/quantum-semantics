# Full Simple English Wikipedia evaluation of the 4,096-token models

Declared 25 November 2026. Repeat the Hamiltonian and matched MLP portion of the
report's [4,096-token comparison](scale-12-4-replication.md)
on all 241,787 articles in the pinned 2023-11-01 Simple English Wikipedia
Parquet snapshot. The [corpus README](../../data/simple-wikipedia-20231101/README.md)
identifies the source revision and checksum and specifies the article split.
The complete snapshot uses that split rule without the 10,000-article sampling
step. Each article stays within one partition, and exact normalized duplicates
share a partition and bootstrap group.

Fit the 4,096-token byte BPE and count baselines on all training articles.
Keep the existing whitespace and non-whitespace chunking, byte IDs, merge
ordering and UNK policy. The accelerated data preparation reproduces all 3,839
merges in the archived WikiText-2 tokenizer and checks an exact round trip for
each Simple English article. Store compact token streams and construct causal
contexts inside each article as batches are loaded.

## Training and scoring

| Model | Configuration | Training GPU |
| --- | --- | --- |
| Hamiltonian | 12 vocabulary qubits plus 4 ancillas, two rank-128 stages, 128-token context, Born readout | 10 GiB A100 MIG |
| Matched MLP | Same type of input features and 128-token context, 480 hidden units, softmax readout | 10 GiB A100 MIG |

Use seed 11 for both models, batch 512, Adam at constant learning rate 0.003 with
gradient clipping at 5, and NLL loss. Each fit has 30 epochs of 524,288 distinct
training positions drawn from the full training pool, for 30,720 updates. Draw
independently at each epoch and share row order across model families. Track the
number of distinct targets seen across all epochs.

Select among epochs 0 to 30 by minimum NLL on a fixed sample of 4,096 validation
targets, breaking ties by higher sampling success and then by earlier epoch.
Score every eligible target in the validation and held-out test partitions
after both selections are locked. Use the training-count bigram and unigram
and the deterministic single-space predictor as baselines.

Report token NLL, bits per byte, expected one-draw success and argmax accuracy
on all targets and separately on whitespace and other tokens. Report both fits
and paired 95% article-bootstrap intervals conditional on the locked seed-11
checkpoints. The metrics characterize this corpus and its own training-fitted
tokenization.

## Execution

Use the isolated DGX checkout `~/quantum-semantics-simple-report-20261125`.
Scripts, logs, data hashes, weights, per-article score sums and CSV summaries
are under `output/simple_report/`. Every training task first verifies CUDA
parameters, forward probabilities, gradients and an Adam weight update at
the full batch size. It records measured timing, host RSS and peak GPU memory,
then resets the model to its declared seed.

## Submission and resource estimates

Preparation finished in 6.4 minutes and peaked at 2.51 GiB host RSS. The full
split contains 193,927 train articles, 23,956 validation articles and 23,904
test articles, with 94,655,629, 11,720,280 and 11,736,548 eligible targets
respectively.

| Model | Train job | Full validation and test job | Estimated hours per seed, training + scoring | Peak reserved training VRAM |
| --- | ---: | ---: | ---: | ---: |
| Matched MLP | 12219_11 | 12222_11 | 1.3 + 0.5 | 3.29 GiB |
| Hamiltonian | 12220_11 | 12223_11 | 5.9 + 4.0 | 6.82 GiB |

Training resource estimates use the Simple English CUDA preflight for MLP
seed 11 and the previous measured report fits for the queued Hamiltonian jobs.
The MLP preflight reached 1.73 GiB process RSS. Full-scoring
estimates extrapolate batch-512 CUDA measurements from job 12218 on a
10 GiB slice. All jobs request four CPU threads and 8 GiB host RAM. The
two fits total approximately 12 GPU-hours with full validation and test
scoring, before Slurm queue delays. Baseline scoring is job 12225 and the
summary is job 12226. The local DGX notifier is active.

The raw QCSE training and scoring arrays (12221 and 12224) and the seed-22 and
seed-33 MLP and Hamiltonian tasks were cancelled before those tasks started.
Slurm releases scoring after both seed-11 training tasks succeed and releases
the summary after all scoring jobs succeed.

## Held-out results

Both seed-11 fits, both full scoring jobs, the baseline job and the aggregate
summary finished with Slurm exit code `0:0`. The dataset, source and checkpoint
hashes matched. The two histories each contain 30,720 updates and select epoch
30 by validation NLL. Both fits saw the same 14,528,887 distinct training
positions across epochs. The score archive accounts for every eligible target
in each validation and test article group.

| Predictor | Test NLL (nats) | Test bits/byte | Test one-draw success | Test argmax |
| --- | ---: | ---: | ---: | ---: |
| Matched MLP | 2.756 | 1.748 | 41.57% | 49.88% |
| 16-qubit Hamiltonian | 3.218 | 2.041 | 30.66% | 44.20% |
| Training bigram | 3.733 | 2.368 | 28.79% | 38.11% |
| Training unigram | 5.294 | 3.358 | 11.44% | 33.61% |
| Always space | ∞ | ∞ | 33.61% | 33.61% |

Across the 11,736,548 test targets, the MLP improves over the Hamiltonian by
**0.462 nats per token**, **0.293 bits per byte**, **10.91 percentage points in
one-draw success** and **5.69 points in argmax**. Paired article-bootstrap
95% intervals for the success and argmax gains are **[10.64, 11.18]** and
**[5.56, 5.81]** points. These intervals describe variation across test
articles conditional on the two seed-11 fits.

On the 7,428,047 non-whitespace test targets, the MLP achieves **17.30%** one-draw
success and **25.17%** argmax against **6.18%** and **15.45%** for the
Hamiltonian. The MLP leads by **11.12** and **9.72** points respectively. The
Hamiltonian leads on whitespace argmax (**93.76%** versus **92.48%**) and
beats the training bigram on all four aggregate test metrics. The deterministic
space baseline has higher aggregate one-draw success than the Hamiltonian
because the single-space token occurs in 33.61% of test positions. It assigns
zero probability to every other target.

Full validation gives the same ordering on all four aggregate metrics.
MLP training took **1:18:04** and Hamiltonian training **5:43:20**, a **4.4×**
ratio on 10 GiB slices. Full scoring took **0:29:30** and **4:01:06**. This
proof of concept compares two locked fits with matched budgets. The article
intervals do not quantify variation across training seeds. The report's
WikiText-2 experiment differs in corpus, tokenization, exposure to distinct
positions, checkpoint epochs and scoring split.

[Full validation and test scores](simple-wikipedia-report-scores.csv) ·
[Paired article intervals](simple-wikipedia-report-paired.csv)

## Normalized Simple English and 1,024-entry whitespace-aware BPE

Jobs 12283 and 12284 completed with Slurm exit `0:0`. They used seed 11,
128-token context inputs and the same 30,720-update training budget. The
Hamiltonian allocates 10 token qubits and six auxiliary qubits. It has
34,046,240 trainable parameters, and its matched MLP has 34,045,191. Both fits
saw the same 14,459,318 unique training positions. Training took 5:35:26 and
1:13:15, respectively, on 10 GiB slices.

The full source contains 241,787 articles. ASCII normalization lowercases and
folds accents and typographic punctuation, collapses whitespace, and replaces
remaining unsupported characters with a question mark. The 1,024-entry
tokenizer was fitted on training articles only and can attach a leading space
to a word or subword. All prior article split assignments were preserved.
There were 89,288,397 eligible training targets.

| Predictor | Selected epoch | Validation NLL | Bits/byte | One-draw success | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched MLP | 28 | 2.885 | 1.785 | 30.32% | 39.55% |
| 16-qubit Hamiltonian | 29 | 3.481 | 2.154 | 14.40% | 30.22% |
| Training bigram | Fixed | 3.781 | 2.340 | 9.92% | 19.21% |

The 4,096 validation targets were used for checkpoint selection. The dataset
and checkpoint hashes and selection histories agree with the saved scores.
The held-out test and full validation split remain unscored. The Hamiltonian
exceeds the bigram by 11.01 percentage points in top-1 accuracy and trails
the MLP by 9.33 points. The latter gap has a paired 95% article-bootstrap
interval of [8.12, 10.69] points, conditional on seed 11.

| Hamiltonian validation | Normalized Simple English, 1,024 | Raw Simple English, 4,096 | WikiText-2, 4,096 (seed 11) |
| --- | ---: | ---: | ---: |
| Whitespace-only targets | 5.47% | 36.82% | 41.82% |
| Overall top-1 | 30.22% | 44.75% | 49.37% |
| Non-whitespace top-1 | 27.56% | 16.21% | 14.65% |
| Overall bits per byte | 2.154 | 2.017 | 2.109 |
| Non-whitespace bits per byte | 2.161 | 2.301 | 2.543 |

The new model scores better on non-whitespace targets by both reported
measures, while overall bits per byte rise. The tokenizer changes which
text is counted as one target, including by merging leading spaces into
subword pieces. The input bytes, sampled positions and token/auxiliary qubit
allocation also differ across runs. These are descriptive comparisons.

[Validation scores](simple-ascii16-validation.csv) ·
[Paired article intervals](simple-ascii16-paired.csv)
