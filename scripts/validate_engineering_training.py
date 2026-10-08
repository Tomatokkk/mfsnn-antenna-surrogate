"""Exercise EXISTING MFSNN trainer + PSO on a labelled analytic EM fixture.

Not CST accuracy evidence. Refuses to overwrite an existing test workspace.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.config import DEFAULT_CONFIG, apply_parameter_selection, initialize_workspace, parameter_catalog
from mfsnn.sampling import latin_hypercube_sampling
from linux_mfsnn_trainer.pipeline import train_campaign
from optimization.mfsnn_surrogate import MFSNNSurrogate
from optimization.candidate import build_s11_response
from optimization.optimizer import AntennaOptimizer, OptimizationSettings
from optimization.objective import S11ObjectiveConfig
from optimization.pso import PSOConfig
from sensitivity.engineering_domain import EngineeringDomain
from sensitivity.morris import MorrisSettings, generate_morris_design, analyze_morris_results
from sensitivity.range_search import bound_optimum_ranges


def response(parameters, frequencies, fidelity="hf"):
    z = (float(parameters["Rx"]) - 5.) / 10.5
    f = np.asarray(frequencies)
    db = -20 + 40*(z-.65)**2 + .3*np.sin(f)
    if fidelity == "lf":
        db += .6*np.sin(2*np.pi*z) + .15*np.cos(f)
    phase = .1*f + .3*z
    magnitude = 10**(db/20.)
    return build_s11_response(f, magnitude*np.cos(phase), magnitude*np.sin(phase))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["project"]["workspace"] = str(workspace)
    initial = {"Rx": (5., 8.15)}
    policy = {"engineering_domain": {"schema_version": 1, "hard_bounds": {"Rx": [5., 15.5]},
                                     "bound_reasons": {"Rx": "Analytic fixture: board-width geometry budget, not CST optimum claim"}}}
    engineering = EngineeringDomain.from_config(initial, policy)
    frequency = np.linspace(3.1, 10.6, 31)
    first_settings = MorrisSettings(trajectories=8, levels=6, candidate_trajectories=40)
    first_designs = generate_morris_design(initial, first_settings)
    first_curves = []
    for _, design in first_designs.iterrows():
        r = response(design, frequency, "lf")
        first_curves.append(pd.DataFrame({"design_id": design.design_id, "frequency": frequency,
                                          "ReS11": r["re_s11"], "ImS11": r["im_s11"]}))
    screening = analyze_morris_results(first_designs, pd.concat(first_curves), ["Rx"], first_settings)
    screening.parameter_sensitivity.to_csv(workspace / "analytic_morris_ranking.csv", index=False)
    exploration = latin_hypercube_sampling(24, engineering.hard_bounds, 42)
    exploration["objective"] = [float(response(item, frequency)["s11_db"].max()) for _, item in exploration.iterrows()]
    # d(worst S11)/dz = 80(z-.65), hence valid global K=52 for this
    # explicitly analytic fixture. This is NOT an assumed CST K.
    bounded = bound_optimum_ranges(exploration, engineering.hard_bounds, 52., tolerance=.01, partition_budget=256)
    training_bounds = (float(bounded.ranges.iloc[0].recommended_lower), float(bounded.ranges.iloc[0].recommended_upper))
    bounded.ranges.to_csv(workspace / "analytic_training_ranges.csv", index=False)
    choices = {name: {"selected": name == "Rx", "value": spec["value"],
                      "bounds": list(training_bounds) if name == "Rx" else None} for name, spec in parameter_catalog(config).items()}
    apply_parameter_selection(config, choices)
    config["sampling"].update(lf_designs=64, hf_designs=24, test_designs=24)
    config["frequency"].update(start_ghz=3.1, stop_ghz=10.6, export_points=31, training_points=31)
    config["training"].update(lf_hidden=[32, 32], hf_hidden=[32, 16], lf_epochs=250, hf_epochs=350,
                             batch_size=256, patience=50, min_delta=1e-7)
    layout = initialize_workspace(config)
    for index, (filename, count, fidelity) in enumerate((("lf_dataset.csv", 64, "lf"), ("hf_dataset.csv", 24, "hf"), ("test_dataset.csv", 24, "hf"))):
        designs = latin_hypercube_sampling(count, {"Rx": training_bounds}, 42+index*100)
        frames = []
        for i, design in designs.iterrows():
            r = response(design, frequency, fidelity)
            frames.append(pd.DataFrame({"design_id": f"analytic_{index}_{i}", "Rx": design.Rx,
                                        "frequency": frequency, "ReS11": r["re_s11"], "ImS11": r["im_s11"]}))
        pd.concat(frames, ignore_index=True).to_csv(layout["datasets"] / filename, index=False)
    (workspace / "analytic_fixture_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.set_num_threads(2)
    started = time.perf_counter()
    metrics = train_campaign(config)
    training_seconds = time.perf_counter()-started
    surrogate = MFSNNSurrogate(layout["training"] / "mfsnn_model.pt")
    records = []
    for seed in (3, 11, 29, 47, 71):
        settings = OptimizationSettings(parameter_bounds={"Rx": training_bounds}, baseline_parameters={"Rx": sum(training_bounds)/2},
                                       objective=S11ObjectiveConfig(3.1, 10.6, -10),
                                       pso=PSOConfig(population_size=20, iterations=60, random_seed=seed),
                                       evaluation_points=31, top_n=10)
        result = AntennaOptimizer(surrogate, settings).run()
        parameters = result.best.parameters
        true = response(parameters, frequency)
        truth_worst = float(true["s11_db"].max())
        records.append({"seed": seed, "Rx": parameters["Rx"], "predicted_worst_s11_db": result.best.worst_s11_db,
                        "analytic_hf_worst_s11_db": truth_worst, "passes_minus10": truth_worst <= -10,
                        "absolute_parameter_error_mm": abs(parameters["Rx"] - (5+10.5*.65)),
                        "objective_regret_db": truth_worst - float(response({"Rx": 5+10.5*.65}, frequency)["s11_db"].max())})
    report = {"scope": "Existing trainer + checkpoint load + PSO, analytic EM fixture only; not CST or CPW accuracy",
              "training_seconds": training_seconds, "metrics": metrics, "pso_runs": records,
              "initial_range": initial, "allowed_engineering_range": engineering.hard_bounds,
              "training_range": training_bounds,
              "initial_range_contains_optimum": initial["Rx"][0] <= 11.825 <= initial["Rx"][1],
              "true_optimum_Rx": 11.825, "all_targets_reached": all(item["passes_minus10"] for item in records)}
    (workspace / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_targets_reached"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
