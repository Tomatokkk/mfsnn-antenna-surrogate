"""Finite PSO using an existing MFSNN and its own coupled design domain.

This entry point calls the production OptimizationController. It never starts
CST or trains a model. Unvalidated-model use requires an explicit research flag;
it does not change the independent-accuracy gate of the verified workflow.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import torch

from optimization.candidate import response_frame
from optimization.controller import OptimizationController
from optimization.mfsnn_surrogate import MFSNNSurrogate
from optimization.objective import S11ObjectiveConfig
from optimization.optimizer import OptimizationSettings
from optimization.pso import PSOConfig
from shared.affine_domain import AffineDomain
from shared.config import load_config, variable_bounds
from shared.constraints import design_validator
from scripts.run_verified_cpw_workflow import select_diverse_candidates


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")


def git_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                   text=True).strip()


def run(args):
    if not args.allow_unvalidated_model:
        raise ValueError("Research PSO requires --allow-unvalidated-model; no independent accuracy is certified")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Random seeds must be distinct")
    if args.points < 3 or args.threads < 1:
        raise ValueError("At least three frequency points and one CPU thread are required")
    if args.dense_points < args.points or (args.dense_points - 1) % (args.points - 1):
        raise ValueError("Dense grid must contain the full optimization grid")
    torch.set_num_threads(args.threads)
    source_config = load_config(args.config)
    model_path = args.model.resolve()
    model_sha = sha256(model_path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "model").mkdir()
    frozen_model = output / "model" / model_path.name
    shutil.copy2(model_path, frozen_model)
    assert sha256(frozen_model) == model_sha
    source = output / "source"
    source.mkdir()
    for package in ("mfsnn", "shared", "linux_mfsnn_trainer", "optimization",
                    "windows_cst_runner", "sensitivity", "scripts"):
        shutil.copytree(REPO / package, source / package,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(REPO / "linux_train.py", source / "linux_train.py")
    config = copy.deepcopy(source_config)
    config["project"]["workspace"] = str(output / "experiment")
    write_json(output / "experiment_config.json", config)
    bounds = variable_bounds(config)
    surrogate = MFSNNSurrogate(frozen_model)
    domain = AffineDomain.from_dict(surrogate.metadata["model_domain"])
    validate = design_validator(config)
    baseline = domain.parameter_dict(domain.anchor)
    reference = None
    if args.reference_hf:
        expected = surrogate.checkpoint["dataset_versions"]["hf_dataset.csv"]
        assert sha256(args.reference_hf) == expected, "Reference HF data must match this model"
        reference = pd.read_csv(args.reference_hf)
        scores = []
        for design_id, frame in reference.groupby("design_id", sort=False):
            db = 20 * np.log10(np.maximum(np.hypot(frame.ReS11, frame.ImS11), 1e-12))
            scores.append((float(np.max(db)), str(design_id)))
        reference_worst, reference_id = min(scores)
        reference = reference[reference.design_id == reference_id].sort_values("frequency")
        baseline = {name: float(reference.iloc[0][name]) for name in domain.names}
        write_json(output / "existing_best_hf.json", {
            "design_id": reference_id, "parameters": baseline,
            "observed_worst_s11_db": reference_worst,
            "source": str(args.reference_hf.resolve()), "dataset_sha256": expected,
            "independent_test": False, "candidate_hf_verification": False})
    domain.encode([baseline[name] for name in domain.names])
    assert validate is None or validate(baseline)
    quality = model_path.parent / "training_quality.json"
    if quality.exists():
        shutil.copy2(quality, output / "model_training_quality.json")
    qualification = {
        "user_authorized_unvalidated_surrogate_search": True,
        "independent_test_performed": False, "independent_accuracy_certified": False,
        "surrogate_validation_override_used": True, "new_cst_jobs": 0,
        "real_hf_candidate_verified": False, "global_optimum_proven": False}
    plan = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_commit": git_commit(), "model_source": str(model_path),
        "model_sha256": model_sha, "config_source": str(args.config.resolve()),
        "config_sha256": sha256(args.config), "model_domain_id": domain.to_dict()["domain_id"],
        "training_dataset_versions": surrogate.checkpoint["dataset_versions"],
        "physical_variables": domain.names, "latent_dimensions": domain.dimensions,
        "objective": "minimize maximum S11 dB over the complete configured band",
        "target_s11_db": args.target_db, "search_frequency_points": args.points,
        "dense_frequency_points": args.dense_points, "seeds": args.seeds,
        "population_size": args.population, "iterations": args.iterations,
        "source_sha256": {str(p.relative_to(source)): sha256(p) for p in source.rglob("*.py")},
        "qualification": qualification,
    }
    write_json(output / "plan.json", plan)
    candidates, run_records, histories = [], [], []
    started = time.perf_counter()
    for seed in args.seeds:
        settings = OptimizationSettings(
            parameter_bounds=bounds, baseline_parameters=baseline,
            objective=S11ObjectiveConfig(start_ghz=float(config["frequency"]["start_ghz"]),
                                         stop_ghz=float(config["frequency"]["stop_ghz"]),
                                         target_s11_db=args.target_db),
            pso=PSOConfig(population_size=args.population, iterations=args.iterations,
                          random_seed=seed),
            evaluation_points=args.points, top_n=20, allow_extrapolation=False)
        controller = OptimizationController(config, surrogate, settings)
        write_json(controller.output_dir / "search_qualification.json", qualification)
        result = controller.run()
        record = {"seed": seed, "predicted_worst_s11_db": result.best.worst_s11_db,
                  "parameters": result.best.parameters, "output": str(controller.output_dir),
                  "seconds": result.duration_seconds, "evaluations": result.pso_result.evaluations,
                  "design_curves_predicted": result.design_curves_predicted,
                  "invalid_geometry_candidates": result.invalid_geometry_candidates}
        run_records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        history = pd.read_csv(controller.output_dir / "pso_history.csv")
        history.insert(0, "seed", seed)
        histories.append(history)
        candidates.extend((item.fitness, controller, item.rank, item.parameters)
                          for item in result.top_candidates)
        write_json(output / "run_results.json", run_records)
    pd.concat(histories, ignore_index=True).to_csv(output / "pso_history_all_seeds.csv", index=False)
    selected, diversity = select_diverse_candidates(candidates, bounds, 0.001)
    write_json(output / "candidate_diversity.json", diversity)
    frequency = np.linspace(config["frequency"]["start_ghz"], config["frequency"]["stop_ghz"],
                            args.dense_points)
    dense_candidates = []
    for fitness, controller, rank, parameters in selected:
        domain.encode([parameters[name] for name in domain.names])
        assert validate is None or validate(parameters)
        response = surrogate.predict_s11(parameters, frequency)
        worst_index = int(np.argmax(response["s11_db"]))
        dense_candidates.append({"parameters": parameters, "search_worst_s11_db": fitness,
            "dense_worst_s11_db": float(response["s11_db"][worst_index]),
            "dense_worst_frequency_ghz": float(frequency[worst_index]),
            "source_run": str(controller.output_dir), "source_rank": rank,
            "response": response})
    best = min(dense_candidates, key=lambda item: item["dense_worst_s11_db"])
    response_frame(best["response"]).to_csv(output / "best_prediction_dense.csv", index=False)
    native_frequency = np.linspace(frequency[0], frequency[-1], args.points)
    native = surrogate.predict_s11(best["parameters"], native_frequency)
    response_frame(native).to_csv(output / "best_prediction_native.csv", index=False)
    final = {key: value for key, value in best.items() if key != "response"}
    final.update(complete_parameters={**config["antenna"]["fixed"], **best["parameters"]},
        physical_parameters={**{key: value for key, value in config["antenna"]["fixed"].items()
                                 if key != "port_air_margin_factor"}, **best["parameters"]},
        numerical_settings={"port_air_margin_factor": config["antenna"]["fixed"].get("port_air_margin_factor"),
                            "fidelity": config["fidelity"]},
        qualification=qualification, model_sha256=model_sha, code_commit=plan["code_commit"],
        model_domain_id=plan["model_domain_id"], latent_coordinates=domain.encode(
            [best["parameters"][name] for name in domain.names]).tolist(),
        target_s11_db=args.target_db,
        target_reached_by_surrogate=best["dense_worst_s11_db"] <= args.target_db,
        frequency_band_ghz=[float(frequency[0]), float(frequency[-1])],
        search_frequency_points=args.points, dense_frequency_points=args.dense_points,
        seeds=args.seeds, population_size=args.population, iterations=args.iterations,
        total_position_evaluations=sum(record["evaluations"] for record in run_records),
        total_seconds=time.perf_counter() - started,
        selection="lowest dense-grid predicted worst S11 among distinct retained PSO candidates",
        limitations=["Finite surrogate search; no global-optimality or independent-accuracy proof.",
                     "Dense model inference is not CST or continuous-band validation.",
                     "Existing best HF curve, if shown, belongs to another geometry."])
    write_json(output / "best_parameters.json", final)
    write_json(output / "dense_candidates.json", [
        {key: value for key, value in item.items() if key != "response"}
        for item in dense_candidates])
    from matplotlib.figure import Figure
    figure = Figure(figsize=(9, 5.4), dpi=130)
    axis = figure.subplots()
    axis.plot(frequency, best["response"]["s11_db"], label="PSO candidate: MFSNN prediction")
    if reference is not None:
        db = 20 * np.log10(np.maximum(np.hypot(reference.ReS11, reference.ImS11), 1e-12))
        axis.plot(reference.frequency, db, "k--", label="Existing best HF: different geometry")
    axis.axhline(args.target_db, color="red", ls=":", label=f"Target {args.target_db:g} dB")
    axis.set(xlabel="Frequency (GHz)", ylabel="S11 (dB)", xlim=(frequency[0], frequency[-1]),
             title="Finite surrogate PSO; candidate CST verification pending")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "best_prediction.png", dpi=160)
    figure = Figure(figsize=(8, 4.6), dpi=130)
    axis = figure.subplots()
    for seed, history in pd.concat(histories).groupby("seed"):
        axis.plot(history.iteration, history.best_fitness, label=f"Seed {seed}")
    axis.set(xlabel="Iteration", ylabel="Best predicted worst S11 (dB)", title="Existing PSO, fixed MFSNN")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "convergence_all_seeds.png", dpi=160)
    assert sha256(model_path) == model_sha
    assert sha256(args.config) == plan["config_sha256"]
    surrogate.close()
    print(json.dumps({"status": "completed", "output": str(output), **final}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-hf", type=Path)
    parser.add_argument("--allow-unvalidated-model", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 17, 2026, 7, 103])
    parser.add_argument("--population", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=180)
    parser.add_argument("--points", type=int, default=201)
    parser.add_argument("--dense-points", type=int, default=2001)
    parser.add_argument("--target-db", type=float, default=-10.0)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
