"""Small isolated CST pilot: gap endpoints + nominal, then HF of the LF best.

Not a complete Morris study or a converged global optimization. It never
changes production recipe, approval, datasets, trained models or settings.
Run with CST's bundled python.bat; standard-library postprocessing only.
"""

import argparse
import copy
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config
from shared.constraints import design_validator
from windows_cst_runner.cst_worker import run_job


def metrics(directory, start=3.1, stop=10.6):
    with (directory / "s11.csv").open(encoding="utf-8-sig", newline="") as handle:
        data = list(csv.DictReader(handle))
    band = [row for row in data if start <= float(row["frequency"]) <= stop]
    if not band:
        raise ValueError("No samples in the target band")
    db = [20 * math.log10(max(math.hypot(float(row["ReS11"]), float(row["ImS11"])), 1e-15)) for row in band]
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    log_path = directory / "model/Result/Model.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    return {
        "worst_s11_db": max(db), "min_s11_db": min(db),
        "worst_reflected_power_fraction": 10 ** (max(db) / 10),
        "worst_frequency_ghz": float(band[db.index(max(db))]["frequency"]),
        "mesh_cells": status.get("mesh_cells"), "elapsed_seconds": status.get("elapsed_seconds"),
        "target_pass": max(db) <= -10,
        "missing_qtem_warning": "Some (Q)TEM modes are not defined" in log,
        "native_delta_s": [float(value) for value in re.findall(r"Delta S\s*=\s*([0-9.eE+-]+)", log)],
        "mesh_convergence_certified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume-hf-endpoints", action="store_true", help="Add HF of both other LF designs, preserving the first pilot")
    parser.add_argument("--exterior-hf", action="store_true", help="Finite geometric-envelope challenges outside the original gap range")
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output).resolve()
    if args.resume_hf_endpoints or args.exterior_hf:
        saved = json.loads((output / "pilot_report.json").read_text(encoding="utf-8"))
        if not str(saved.get("scope", "")).startswith("Actual CST pipeline/engineering boundary pilot"):
            raise ValueError("Refusing to append to an unrelated report")
    else:
        output.mkdir(parents=True, exist_ok=False)
    baseline = dict(config["antenna"]["fixed"])
    baseline.update(Rx=15.5, Ry=8.160896389531112, Gx=6., Gy=6., H1=7., w1=3., w0=1.6)
    validator = design_validator(config)
    results = list(saved["cases"]) if args.resume_hf_endpoints or args.exterior_hf else []
    try:
        for index, gap in enumerate(() if args.resume_hf_endpoints or args.exterior_hf else (.15, .30, .55)):
            design = {**baseline, "g": gap}
            if validator and not validator(design):
                raise ValueError("Invalid pilot geometry")
            case = output / f"lf_gap_{index}"
            case.mkdir()
            job = {"task_id": f"engineering_gap_{index}_lf", "design_id": f"gap_{gap}",
                   "design": design, "fidelity": "lf", "antenna": copy.deepcopy(config["antenna"]),
                   "mesh": config["fidelity"]["lf"], "frequency": config["frequency"], "output_dir": str(case)}
            job_path = case / "job.json"
            job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
            print(f"START LF g={gap}", flush=True)
            if run_job(job_path) != 0:
                raise RuntimeError(f"CST LF failed: {case}")
            results.append({"fidelity": "lf", "g": gap, "design": design, **metrics(case)})
            print(json.dumps(results[-1]), flush=True)
        lf_cases = [item for item in results if item["fidelity"] == "lf"]
        candidates = lf_cases if args.resume_hf_endpoints else [min(lf_cases, key=lambda item: item["worst_s11_db"])]
        if args.exterior_hf:
            baseline["g"] = .3
            # Exact envelope for this fixed-other-parameter profile, not a
            # manufacturing recommendation: g <= min(W/2-w0/2-Gx, L-Gy-H1-2Ry).
            cap = min(baseline["board_width"]/2-baseline["w0"]/2-baseline["Gx"],
                      baseline["board_length"]-baseline["Gy"]-baseline["H1"]-2*baseline["Ry"])
            candidates = [{"g": gap, "design": {**baseline, "g": gap}} for gap in (1., 2., 4., cap)]
        for best in candidates:
            if any(item["fidelity"] == "hf" and item["g"] == best["g"] for item in results):
                continue
            if validator and not validator(best["design"]):
                raise ValueError("Invalid exterior geometry")
            case = output / (f"hf_gap_{best['g']}" if args.resume_hf_endpoints or args.exterior_hf else "hf_lf_best")
            case.mkdir()
            job = {"task_id": f"engineering_gap_{best['g']}_hf", "design_id": f"gap_{best['g']}", "design": best["design"],
                   "fidelity": "hf", "antenna": copy.deepcopy(config["antenna"]),
                   "mesh": config["fidelity"]["hf"], "frequency": config["frequency"], "output_dir": str(case)}
            job_path = case / "job.json"
            job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
            print(f"START HF g={best['g']}", flush=True)
            if run_job(job_path) != 0:
                raise RuntimeError("CST HF pilot failed")
            results.append({"fidelity": "hf", "g": best["g"], "design": best["design"], **metrics(case)})
    finally:
        report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cases": results,
                  "band_ghz": [3.1, 10.6], "training_approved": False,
                  "scope": "Actual CST pipeline/engineering boundary pilot only; not complete sensitivity or global optimization",
                  "physics_revision": config["antenna"].get("physics_revision"),
                  "hf_error_bound_known": False}
        (output / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
