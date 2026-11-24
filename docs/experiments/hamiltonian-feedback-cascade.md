# Repeated measurement and feedback on the 16-qubit Hamiltonian

This screen uses the three locked `adaptive` checkpoints from the
[4,096-token comparison](scale-12-4-replication.md). Each has 12 token qubits,
four auxiliary qubits and two rank-128 Hamiltonian stages. The prediction is the
token-register Born distribution. Checkpoint and dataset SHA-256 hashes must
match the original selection manifests, and the static arm must reproduce the
reported validation metrics for each seed.

## Designs and controls

All fitted controllers have 130 parameters. The first correction adds 128
offsets to the second Hamiltonian's eigenphases. The second adds local RY
rotations on token qubits 0 and 5, before token measurement. Corrections start at
zero. The frozen Hamiltonian parameters and context features are shared across
arms.

| Arm | First correction | Second correction |
|---|---|---|
| Coherent control | Shared offsets | Shared rotations |
| Two-round matched control | Shared offsets after a weak parity measurement | Shared rotations after a parity measurement |
| Early or late feedback | One outcome-conditioned correction and one shared correction | Both measurement points retained |
| Two-round feedback | The weak parity outcome sets the offset signs | The new parity outcome sets the rotation signs |
| Hybrid parity feedback | A parity estimate from fresh preparations scales the offsets | A second estimate, with the first correction applied, scales the rotations |

The quantum cascade repeatedly probes the parity of three existing auxiliary
qubits. The first instrument has strength 0.25, with diagonal Kraus amplitudes
given by the square roots of `(1 ± 0.25 × parity)/2`. The second measurement is
projective. The branch probabilities are summed over both outcomes at each
point. A static baseline and the same measurements with zero corrections provide
additional controls for measurement disturbance.

The hybrid trains with exact expectations and is evaluated both with exact
expectations and with 32 probe preparations at each stage. Four simulation draws
per context estimate the marginal token distribution under probe noise. A
physical token sample uses 64 probe preparations and one prediction
preparation. The resulting map can be nonlinear in the single-preparation
input because it uses independent copies. The all-outcome quantum cascade is a
linear channel on the input density matrix.

The postselection diagnostic uses the fitted two-round controller and accepts
equal parity outcomes. Report the acceptance rate, quality conditional on
acceptance, and quality per attempt with rejection as a failure outcome.

## Fixed evaluation

Fit using 8,192 training positions and select by NLL on 2,048 positions from
disjoint training articles. The samples are identical across seeds and arms.
Run at most 12 Adam epochs at learning rate 0.01, using batches of 128. Keep
the earliest epoch on an NLL tie. The reference validation set has 4,096
positions, including 2,383 non-whitespace targets. Score it after selection and
report NLL, expected sampling success and argmax accuracy separately. Restrict
this screen to report validation. Paired bootstrap intervals resample whole
articles after averaging the per-target differences across the three frozen
seeds.

## DGX run

Slurm array `12121` assigns seeds 11, 22 and 33 to separate A100 10 GB slices in
`prod10`. The script is in the local `output/hamiltonian-cascade/run.py` and in
`output/hamiltonian-cascade-20261124/run.py` in the DGX replication checkout.
Every task checks CUDA gradients, probability normalization, the sparse
training objective against full Born measurement, and the hybrid's projected
parity observable before fitting.

## Results

All three DGX tasks completed successfully in 41–42 seconds. Each task
reproduced its frozen reference metrics within `1e-10`. The local and DGX
scripts have matching SHA-256 digests.

| Arm | Validation NLL | Expected sampling success | Argmax accuracy |
|---|---:|---:|---:|
| Original Hamiltonian | 3.17909 | 37.320% | 49.325% |
| Measurement only | 3.18082 | 37.211% | 49.333% |
| Same measurements, shared corrections | 3.18103 | 37.205% | 49.325% |
| Early outcome only | 3.18079 | 37.213% | 49.333% |
| Both outcomes | 3.18080 | 37.212% | 49.333% |
| Hybrid, exact expectations | 3.17908 | 37.320% | 49.325% |
| Hybrid, 32 shots at each stage | 3.17908 | 37.307% | 49.382% |
| Postselection, conditional per context | 3.18249 | 37.394% | 49.382% |
| Postselection, per attempt | 3.71746 | 22.667% | 35.425% |

The two-round cascade increased NLL by 0.00171 versus the original Hamiltonian
(paired article interval `[0.00125, 0.00224]`). Its difference versus the
matched measured control was −0.00022 (`[−0.00071, 0.00026]`), and its
difference versus early-only feedback was +0.00001 (`[−0.00002, 0.00003]`).
The finite-shot hybrid's NLL difference versus the original was −0.00001
(`[−0.00045, 0.00041]`). Postselection accepted 58.61% of attempts.

The scope is small controllers fitted around frozen weights, with performance
measured on the report's reused validation set.
[Per-seed metrics](hamiltonian-feedback-cascade.csv) and
[paired comparisons](hamiltonian-feedback-contrasts.csv) include the
non-whitespace subset.
