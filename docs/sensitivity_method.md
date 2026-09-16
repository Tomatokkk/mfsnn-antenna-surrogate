# Two-stage antenna parameter sensitivity

The software uses two distinct analyses because the question before surrogate
training is different from the question after training.

## Stage A: pre-model CST screening

Morris elementary effects are evaluated directly from low-fidelity CST curves.
For `k` candidate parameters and `r` trajectories, the design requires
`r(k+1)` simulations. Consecutive points in a trajectory change exactly one
normalized input by `delta`, and the scalar performance change divided by that
signed step is its elementary effect.

- `mu_star`: mean absolute effect; primary global influence ranking.
- `sigma`: dispersion of effects; flags nonlinearity and interactions.
- frequency sensitivity: mean absolute S11 dB elementary effect at every
  exported frequency.

Parameters with either large `mu_star` or large `sigma` remain candidates. The
screening output is separate from formal LF/HF training datasets.

The method follows the elementary-effects design introduced by Morris and the
improved `mu_star` interpretation described by Campolongo et al.:

- Morris, *Factorial Sampling Plans for Preliminary Computational Experiments*,
  Technometrics 33(2), 1991.
- Campolongo, Cariboni and Saltelli, *An effective screening design for
  sensitivity analysis of large models*, Environmental Modelling & Software
  22, 2007, https://doi.org/10.1016/j.envsoft.2006.10.004.

## Stage B: post-model refinement

The trained MFSNN is sampled throughout its training domain. Normalized finite
differences produce derivative-based global importance and a gradient
covariance eigendecomposition (active directions). A second global LHS scan
estimates a candidate region of interest for subsequent local data collection.

The region of interest is not a proof that the global optimum is enclosed.
Retain global exploration points and perform CST HF verification.

## Transparent benchmark suite

`python scripts/validate_morris_benchmarks.py` verifies the implementation on:

1. a half-wave dipole, where total electrical length controls resonance;
2. a quarter-wave monopole, where radiator length dominates and finite ground
   size is secondary;
3. a rectangular microstrip patch using the `TM10` effective-length relation,
   where patch length and dielectric permittivity dominate resonance;
4. a physics-informed wideband CPW reference with radiator, ground and feed
   perturbations.

The rectangular patch reference follows the standard half-wavelength-in-
substrate design relation summarized in the Wiley rectangular microstrip
antenna excerpt. These deterministic equations test the ranking machinery;
they are explicitly not presented as CST validation.

For a new antenna, a real conclusion requires: parameterized geometry, valid
bounds, an approved preview, LF Morris runs, and selected HF repeats to verify
that the LF ranking transfers to the high-fidelity solver.
