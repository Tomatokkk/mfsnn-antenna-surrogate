# Antenna Optimization module

The optimization feature extends the existing application; it does not own CST or neural-network internals.

```text
Tk OptimizationTab
        |
OptimizationController -------- CampaignController -------- CST worker/CST 2025
        |
AntennaOptimizer
   |            |
bounded PSO   S11Objective
        \      /
     SurrogateInterface
             |
   persistent WSL model server
             |
       MFSNNSurrogate
```

## Module boundaries

- `pso.py` implements position, velocity, personal best and global best. It only accepts a vectorized fitness callback.
- `objective.py` converts an S11 response into a scalar fitness. It does not know PSO, GUI, CST, or PyTorch.
- `surrogate.py` defines `SurrogateInterface` and the lightweight Windows/WSL client.
- `mfsnn_surrogate.py` is loaded only inside Linux/WSL and owns PyTorch inference.
- `optimizer.py` maps arbitrary named parameters to PSO vectors and maintains the candidate archive.
- `controller.py` owns run directories, logs, plots and calls the existing CST campaign controller for verification.
- `gui.py` only collects settings and displays controller events.

## Standard PSO

For particle position `x`, velocity `v`, personal best `pbest`, and global best `gbest`:

```text
v(t+1) = w v(t) + c1 r1 (pbest-x) + c2 r2 (gbest-x)
x(t+1) = clip(x(t)+v(t+1), lower, upper)
```

The NumPy random generator is initialized with the recorded `random_seed`. Every candidate is clipped to the configured bounds.

## S11 objectives

The response contract contains frequency, real S11, imaginary S11, linear magnitude and dB magnitude. Magnitude conversion floors zero at `1e-12` and maps invalid values to a deliberately poor finite score.

```text
S11_dB = 20 log10(max(sqrt(Re^2+Im^2), 1e-12))
```

Supported first-stage objectives:

```text
minimize_maximum_s11: max(S11_dB in target band)

target_bandwidth:
max(S11_dB) + alpha * sum(max(S11_dB-target, 0)^2)
```

Both are minimization objectives. Future gain, axial-ratio, phase and multi-objective implementations should add objective classes without changing PSO.

## WSL performance

`serve-model` loads a checkpoint once and exchanges JSON-lines requests with Windows. A full particle population is predicted as one tensor batch. Closing the optimization run shuts down the model server cleanly.

## Adaptive optimization boundary

The run configuration records an `adaptive` section, but automatic HF dataset mutation and retraining are intentionally disabled in phase one. A future adaptive controller should create a new dataset/model version per round rather than overwrite the source experiment.
