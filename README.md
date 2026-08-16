# Minimal MFSNN Antenna Surrogate

A minimal, end-to-end PyTorch implementation inspired by:

> J. Tan, Y. Shao, J. Zhang, and J. Zhang, “Efficient Antenna Modeling and
> Optimization Using Multifidelity Stacked Neural Network,” *IEEE Transactions
> on Antennas and Propagation*, vol. 72, no. 5, pp. 4658–4663, 2024.
> [DOI: 10.1109/TAP.2024.3384758](https://doi.org/10.1109/TAP.2024.3384758)

This version does **not** connect to CST. It uses a deterministic fake
electromagnetic simulator to validate the complete multifidelity workflow.

## Architecture

Each supervised row uses
`X = [Rx, Ry, Gx, Gy, frequency]` and
`Y = [Re(S11), Im(S11)]`.

```text
                         +--> nonlinear HFNN1 --+
X_HF --> frozen LFNN ----|                      +--> Y_HF
   |      (LF response)  +--> linear HFNN2 -----+
   +---------------------^       prediction = HFNN1 + HFNN2
```

The training sequence is:

1. Train LFNN using the abundant low-fidelity dataset.
2. Freeze all LFNN parameters.
3. Concatenate each normalized HF input with the LFNN prediction, then train a
   nonlinear HFNN1 and a strictly linear HFNN2 using HF data.
4. Add the two branch outputs to predict the HF complex response.

Adam, MSE loss, L2 regularization (`weight_decay`) and validation-based early
stopping are used in both stages.

## Project layout

```text
.
├── train.py                    # one-command end-to-end entry point
├── requirements.txt
├── samples/
│   └── design_points.csv       # generated LHS antenna designs
├── data/
│   ├── lf_dataset.csv          # generated LF rows
│   └── hf_dataset.csv          # generated HF rows
├── outputs/
│   ├── metrics.json
│   ├── test_predictions.csv
│   ├── hf_prediction_curves.png
│   ├── training_history.png
│   └── mfsnn_model.pt
└── mfsnn/
    ├── config.py
    ├── sampling.py
    ├── simulators.py
    ├── data.py
    ├── models.py
    ├── training.py
    └── plotting.py
```

The generated directories appear after the first run. CSV data and plots are
kept visible for inspection; the model checkpoint is ignored by Git by default.

## Run on CentOS Stream 8 / WSL2

Python 3.9 or newer is recommended.

```bash
sudo dnf install -y python39 python39-pip  # skip if Python is already installed
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
```

On a distribution where `python3` already points to Python 3.9+, use:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
```

On Windows PowerShell the final command is the same (`python train.py`). The
default experiment uses 120 LF designs, 40 nested HF designs and 81 frequency
points from 2 to 6 GHz. To make a quick smoke test:

```bash
python train.py --n-designs 40 --n-hf-designs 16 --lf-epochs 5 --hf-epochs 5
```

After training, the terminal prints overall and per-component RMSE/MAE. Test
splitting is performed by complete antenna design rather than random frequency
rows, preventing different frequencies of one antenna from leaking between
training and test sets.

Run the lightweight component checks with:

```bash
python -m unittest discover -s tests -v
```

## Sampling ranges

| Variable | Minimum (mm) | Maximum (mm) |
|---|---:|---:|
| Rx | 5.0 | 15.5 |
| Ry | 5.0 | 15.5 |
| Gx | 6.0 | 11.0 |
| Gy | 6.0 | 11.0 |

`mfsnn/sampling.py` implements Latin hypercube sampling directly with NumPy;
there is no hidden SciPy dependency.

## Replacing FakeSimulator with CST 2025

`mfsnn/simulators.py` defines the boundary:

```python
class CSTSimulator:
    def run(self, parameter):
        """Return (ReS11, ImS11)."""
```

Create a concrete adapter that starts CST, writes the four geometry parameters,
runs a solver and returns the frequency sweep. Keep the return schema unchanged;
the sampling, dataset, model and evaluation modules do not need to know how the
response was produced. The current `FakeSimulator.run()` returns HF data, while
`simulate_low_fidelity()` and `simulate_high_fidelity()` expose both fake mesh
levels explicitly.

## Notes on scope

This repository reproduces the requested stacked LF/linear-HF/nonlinear-HF
workflow, not the paper's antenna geometries, CST project files, or optimization
case studies. The synthetic formulas are deliberately nonlinear and passive,
with smooth fidelity-dependent shifts in resonant frequency, Q factor, coupling
and phase.
