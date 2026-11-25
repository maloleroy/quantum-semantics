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
