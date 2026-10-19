"""Finite, isolated HF controls for one actual CPW winner; never collect training data."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from shared.campaign import completed_job_status
from shared.config import load_config, variable_bounds, workspace_path
from shared.constraints import design_validator
from shared.em_validation import compare_responses, response_metrics
from windows_cst_runner.controller import CampaignController


BAND = [3.1, 10.6]
TARGET_DB = -10.0
PHYSICAL_NAMES = frozenset(("Rx", "Ry", "Gx", "Gy", "epsilon_r", "substrate_thickness",
    "H1", "w1", "w0", "board_width", "board_length", "g", "loss_tangent",
    "metal_thickness", "connection_overlap"))
CASE_NAMES = ("port_h25", "box36p265", "fine")


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def validate_winner(config, winner):
    """Require the complete physical design, rather than silently filling missing dimensions."""
    bounds = variable_bounds(config)
    if set(bounds) != PHYSICAL_NAMES:
        raise ValueError("Final CPW controls require exactly the 15 physical variables")
    parameters = winner.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != set(bounds):
        raise ValueError("Winner parameters must contain all 15 physical variables, with no extras")
    design = {}
    for name, (low, high) in bounds.items():
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Winner {name} must be a finite number")
        if not low <= value <= high:
            raise ValueError(f"Winner {name} is outside the configured bounds")
        design[name] = float(value)
    fixed = config["antenna"]["fixed"]
    if set(fixed) != {"port_air_margin_factor"} or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in fixed.values()):
        raise ValueError("Expected the existing CPW fixed numerical margin and 15 physical variables")
    if "complete_parameters" in winner:
        complete = {**fixed, **design}
        supplied = winner["complete_parameters"]
        if (not isinstance(supplied, dict) or set(supplied) != set(complete)
                or any(isinstance(supplied[name], bool)
                       or not isinstance(supplied[name], (int, float))
                       or not math.isfinite(supplied[name])
                       or not math.isclose(supplied[name], value, rel_tol=1e-12, abs_tol=1e-12)
                       for name, value in complete.items())):
            raise ValueError("Winner complete_parameters disagree with the physical design or fixed settings")
    task_id = winner.get("task_id")
    if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", task_id):
        raise ValueError("Winner task_id must be one safe task directory name")
    validator = design_validator(config)
    if validator is not None and not validator(design):
        raise ValueError("Winner violates the existing physical geometry constraints")
    validation = config["fidelity"]["hf"].get("validation", {})
    if (validation.get("band_ghz") != BAND or not 0 < validation.get("max_delta_s", 1) <= .001
            or validation.get("consecutive", 2) < 2):
        raise ValueError("Reference HF must enforce the native/independent whole-band mesh gate")
    return design, task_id


def _curve(path):
    frame = pd.read_csv(path)
    if not {"frequency", "ReS11", "ImS11"}.issubset(frame.columns):
        raise ValueError("HF curve lacks frequency, ReS11 or ImS11")
    values = frame[["frequency", "ReS11", "ImS11"]].to_numpy(float)
    if len(values) < 3 or not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("HF curve must be finite, increasing and nonduplicated")
    frequency, reflection = values[:, 0], values[:, 1] + 1j * values[:, 2]
    response_metrics(frequency, reflection, TARGET_DB)
    return frequency, reflection


def hf_evidence(config, parameters, task_id):
    """Use the actual matching job and its saved native evidence; do not mutate it."""
    task = {"task_id": task_id, "fidelity": "hf", **parameters}
    status = completed_job_status(config, task)
    if status is None:
        raise ValueError("Reference/case HF lacks matching completed-job and mesh evidence")
    folder = workspace_path(config) / "cst" / "jobs" / task_id
    project = folder / "model.cst"
    if not project.is_file():
        raise ValueError("Completed HF project is missing")
    report_path = Path(status["electromagnetic_validation"]["report_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (folder.resolve() not in report_path.resolve().parents
            or Path(report.get("project", "")).resolve() != project.resolve()):
        raise ValueError("Mesh evidence must belong to this exact saved HF project")
    threshold = float(config["fidelity"]["hf"]["validation"]["max_delta_s"])
    if (not report.get("approved") or not report.get("native_criterion_met")
            or not report.get("independent_criterion_met")
            or report.get("missing_or_undefined_mode_warning")
            or report.get("reference_ohm") != 50
            or report.get("band_ghz") != BAND
            or not 0 < report.get("threshold", 1) <= threshold
            or report.get("consecutive_required", 0) < 2
            or not report.get("mesh_stop_evidence", {}).get("final_broadband_accuracy_reached")
            or report.get("mesh_stop_evidence", {}).get("maximum_passes_reached")):
        raise ValueError("Saved native evidence does not satisfy this case's declared mesh gate")
    curve = _curve(folder / "s11.csv")
    metrics = response_metrics(*curve, TARGET_DB)
    # Inspect the final native mesh curve as well as the exported sampling grid.
    native_runs = [(float(value["parameters"]["Mesh Pass"]), value["csv"])
                   for value in report.get("runs", {}).values()
                   if "Mesh Pass" in value.get("parameters", {})]
    if not native_runs:
        raise ValueError("Native evidence contains no saved mesh-pass curves")
    native_file = (report_path.parent / max(native_runs)[1]).resolve()
    if report_path.parent.resolve() not in native_file.parents:
        raise ValueError("Native curve path must stay inside its saved evidence directory")
    native_metrics = response_metrics(*_curve(native_file), TARGET_DB)
    worst = max(metrics["worst_s11_db"], native_metrics["worst_s11_db"])
    evidence = {"task_id": task_id, "project": str(project), "s11_csv": str(folder / "s11.csv"),
        "native_evidence": str(report_path), "exported_curve_metrics": metrics,
        "final_native_curve_metrics": native_metrics, "worst_s11_db": worst,
        "meets_target_on_evaluated_grids": bool(worst <= TARGET_DB),
        "mesh_cells": status.get("mesh_cells"), "solver_seconds": status.get("solver_seconds"),
        "native_and_independent_mesh_approved": True, "continuous_band_certified": False,
        "source_sha256": {name: _file_hash(path) for name, path in (
            ("job", folder / "job.json"), ("curve", folder / "s11.csv"),
            ("project", project), ("native_evidence", report_path), ("final_native_curve", native_file))}}
    return evidence, curve


def scenario_configs(config, output):
    """Only numerical settings vary; physical geometry, materials and dimensions stay fixed."""
    geometry = config["antenna"]["geometry"]
    ports = geometry.get("ports", [])
    reference_port = {"x": ["-2*(w0+2*g)", "2*(w0+2*g)"], "y": [0, 0],
        "z": ["substrate_thickness-1.5*(w0+2*g)",
              "substrate_thickness+metal_thickness+1.5*(w0+2*g)"]}
    box = {"x": ["-board_width/2-24.177", "board_width/2+24.177"],
        "y": [0, "board_length+24.177"],
        "z": [-24.177, "substrate_thickness+metal_thickness+24.177"]}
    if (len(ports) != 1 or ports[0].get("kind") != "waveguide"
            or ports[0].get("modes") != 1 or ports[0].get("orientation") != "ymin"
            or not ports[0].get("on_boundary")
            or ports[0].get("reference_plane_distance", 0) not in (0, "0")
            or any(ports[0].get(axis) != values for axis, values in reference_port.items())
            or geometry.get("background", {}).get("calculation_box") != box
            or any(geometry.get("boundaries", {}).get(axis + side) != "open"
                   for axis in ("x", "y", "z") for side in ("min", "max"))
            or geometry.get("boundaries", {}).get("x_symmetry") != "magnetic"
            or config["fidelity"]["hf"].get("solver_kind") != "fd-tet"):
        raise ValueError("Controls require the declared width4/air1.5/box24.177 boundary-port FD reference")
    result = {}
    for name in CASE_NAMES:
        case = copy.deepcopy({key: value for key, value in config.items() if not str(key).startswith("_")})
        case["antenna"].pop("recipe", None)
        case["project"].update(name=f"cpw_final_{name}", workspace=str(Path(output) / name))
        case["antenna"]["numerical_protocol"] = f"final_candidate_controls_v1_{name}"
        case["reference_qualification"] = {"scope": "posterior_candidate_control_only",
            "training_data_import_allowed": False, "physical_certification": False}
        if name == "port_h25":
            case["antenna"]["geometry"]["ports"][0]["z"] = [
                "substrate_thickness-2.5*(w0+2*g)",
                "substrate_thickness+metal_thickness+2.5*(w0+2*g)"]
        elif name == "box36p265":
            case["antenna"]["geometry"]["background"]["calculation_box"] = {
                "x": ["-board_width/2-36.265", "board_width/2+36.265"],
                "y": [0, "board_length+36.265"],
                "z": [-36.265, "substrate_thickness+metal_thickness+36.265"]}
        else:
            mesh = case["fidelity"]["hf"]
            mesh["fd_tet_mesh"] = {"steps_per_box_near": 24, "steps_per_box_far": 16}
            mesh["mesh_adaptation"] = True
            mesh["adaptation_settings"] = {"min_passes": 6, "max_passes": 24,
                "max_delta_s": .00025, "band_ghz": BAND.copy()}
            mesh["validation"] = {"max_delta_s": .0005, "band_ghz": BAND.copy(), "consecutive": 2}
        result[name] = case
    return result


def _recover_completed(config, parameters):
    """A restarted checker may read a finished attempt; it never repeats an interrupted HF."""
    jobs = workspace_path(config) / "cst" / "jobs"
    if jobs.is_dir():
        for folder in sorted(jobs.glob("prediction_hf_*")):
            if completed_job_status(config, {"task_id": folder.name, "fidelity": "hf", **parameters}):
                return folder.name
    return None


def run_checks(config, winner, output, winner_sha256=None):
    parameters, task_id = validate_winner(config, winner)
    reference, reference_curve = hf_evidence(config, parameters, task_id)
    model_report = copy.deepcopy(winner.get("surrogate_validation", {}))
    if not isinstance(model_report, dict):
        raise ValueError("Winner surrogate_validation must be an object when provided")
    model_report_passed = model_report.get("passed") is True
    quick_label_scope = (model_report.get("reference_profile") == "single_broadband_sweep_training_labels"
                         or model_report.get("accuracy_against_converged_hf_proven") is False)
    # Legacy strict reports did not need a separate scope field. Explicit fast
    # label accuracy, however, cannot establish accuracy against converged HF.
    converged_hf_accuracy_proven = model_report_passed and not quick_label_scope
    workflow_completed = winner.get("reference_workflow_completed") is True
    workflow_accepted = winner.get("reference_acceptance_passed") is True
    output = Path(output).resolve()
    original = workspace_path(config)
    if output == original or output in original.parents or original in output.parents:
        raise ValueError("Posterior controls must use a separate directory outside the source experiment")
    cases = scenario_configs(config, output)
    identity = {"schema_version": 1, "target_band_ghz": BAND, "target_s11_db": TARGET_DB,
        "reference": reference, "parameters": parameters,
        "complete_parameters": {**config["antenna"]["fixed"], **parameters},
        "winner_sha256": winner_sha256, "source_workspace": str(original),
        "source_surrogate_validation": model_report,
        "source_reference_workflow_completed": workflow_completed,
        "source_reference_acceptance_passed": workflow_accepted,
        "scenario_configs": cases, "scenario_fingerprints": {name: _hash(case) for name, case in cases.items()},
        "script_sha256": _file_hash(__file__),
        "worker_sha256": _file_hash(Path(__file__).resolve().parents[1] / "windows_cst_runner/cst_worker.py"),
        "additional_hf_budget": 3,
        "relative_stability_criteria": {"max_complex_delta": .003, "absolute_worst_s11_delta_db": .1},
        "training_data_import_allowed": False, "continuous_band_certified": False,
        "global_optimality_proven": False, "physical_certification": False,
        "best_observed_in_finite_search": winner.get("best_observed_in_finite_search") is True}
    fingerprint = _hash(identity)
    if output.exists() and not (output / "prospective_plan.json").is_file() and any(output.iterdir()):
        raise ValueError("Existing output has no matching final-control plan; preserve it and choose a new directory")
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "prospective_plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text(encoding="utf-8"))
        if old.get("plan_fingerprint") != fingerprint or _hash(old["identity"]) != fingerprint:
            raise ValueError("Existing final-control plan has a different winner, source evidence or configuration")
    else:
        _write(plan_path, {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "plan_fingerprint": fingerprint, "identity": identity})
    state_path = output / "state.json"
    state = {"status": "running", "plan_fingerprint": fingerprint, "scenarios": {},
        "target_s11_db": TARGET_DB, "target_band_ghz": BAND, "additional_hf_budget": 3,
        "training_data_import_allowed": False, "continuous_band_certified": False,
        "global_optimality_proven": False, "physical_certification": False,
        "surrogate_validation_passed": converged_hf_accuracy_proven, "surrogate_validation": model_report,
        "training_label_accuracy_passed": model_report_passed,
        "quick_label_accuracy_passed": model_report_passed and quick_label_scope,
        "converged_hf_accuracy_proven": converged_hf_accuracy_proven,
        "source_reference_workflow_completed": workflow_completed,
        "source_reference_acceptance_passed": workflow_accepted,
        "best_observed_in_finite_search": winner.get("best_observed_in_finite_search") is True}
    if state_path.exists():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        if old.get("plan_fingerprint") != fingerprint:
            raise ValueError("Existing checker state does not match the immutable plan")
        state["scenarios"] = old.get("scenarios", {})
    state["scenarios"]["reference"] = {"status": "completed", **reference, "reused": True}

    def save(stage):
        state.update(stage=stage, updated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        _write(state_path, state)
        _write(output / "report.json", state)
        with (output / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(state, ensure_ascii=False, allow_nan=False) + "\n")
        print(stage, flush=True)

    save("reference_native_evidence_checked")
    if not reference["meets_target_on_evaluated_grids"]:
        state.update(status="skip_not_target_candidate", additional_hf_attempts=0,
            target_passed_all_four_scenarios=False, target_all_scenarios=False,
            em_scenario_target_passed=False, stability_passed=False, overall_passed=False,
            reason="The actual reference HF winner is above -10 dB; no additional control HF is spent")
        save("skipped_before_additional_hf")
        return state
    for name, case in cases.items():
        prior = state["scenarios"].get(name)
        if prior and prior["status"] == "failed":
            continue
        item = state["scenarios"].setdefault(name, {"status": "running", "hf_attempt_started": False,
            "workspace": str(workspace_path(case)), "config_fingerprint": _hash(case)})
        try:
            if prior and prior.get("hf_attempt_started"):
                resolved_id = prior.get("task_id") or _recover_completed(case, parameters)
                if resolved_id is None:
                    raise RuntimeError("Previous HF attempt was interrupted or failed; automatic repeat is outside this finite plan")
            else:
                workspace_path(case).mkdir(parents=True, exist_ok=True)
                _write(workspace_path(case) / "control_config.json", case)
                controller = CampaignController(case)
                if not controller.approval_status().get("approved"):
                    controller.build_preview()
                    controller.approve_preview()
                item.update(hf_attempt_started=True)
                save(f"running_{name}")
                result = controller.validate_prediction(parameters)
                resolved_id = result["task_id"]
            evidence, curve = hf_evidence(case, parameters, resolved_id)
            comparison = compare_responses(reference_curve, curve)
            stable = (comparison["max_complex_delta"] <= .003
                      and abs(comparison["worst_s11_delta_db"]) <= .1)
            item.update(status="completed", **evidence, relative_to_reference=comparison,
                        relative_stability_passed=bool(stable))
        except Exception as error:
            item.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        save(f"finished_{name}")
    completed = all(state["scenarios"].get(name, {}).get("status") == "completed" for name in CASE_NAMES)
    all_target = completed and all(value["meets_target_on_evaluated_grids"]
                                  for value in state["scenarios"].values())
    all_stable = completed and all(state["scenarios"][name]["relative_stability_passed"] for name in CASE_NAMES)
    port = state["scenarios"].get("port_h25", {})
    reference_cells = reference.get("mesh_cells")
    fine_cells = state["scenarios"].get("fine", {}).get("mesh_cells")
    refinement_demonstrated = (isinstance(reference_cells, (int, float)) and not isinstance(reference_cells, bool)
        and isinstance(fine_cells, (int, float)) and not isinstance(fine_cells, bool)
        and math.isfinite(reference_cells) and math.isfinite(fine_cells)
        and reference_cells > 0 and fine_cells > reference_cells)
    overall = (all_target and all_stable and refinement_demonstrated
               and converged_hf_accuracy_proven and workflow_completed and workflow_accepted)
    state.update(status="completed" if overall else "needs_attention", overall_passed=bool(overall),
        additional_hf_attempts=sum(bool(state["scenarios"].get(name, {}).get("hf_attempt_started")) for name in CASE_NAMES),
        target_passed_all_four_scenarios=bool(all_target), all_three_controls_completed=completed,
        target_all_scenarios=bool(all_target), stability_passed=bool(all_stable),
        em_scenario_target_passed=bool(all_target),
        fine_mesh_cells_increased=bool(refinement_demonstrated),
        fine_mesh_cell_count=fine_cells, reference_mesh_cell_count=reference_cells,
        all_relative_stability_criteria_passed=bool(all_stable),
        strict_port_gate_passed=port.get("status") == "completed" and port["relative_stability_passed"],
        reason="Finite posterior checks complete; target and numerical sensitivity are reported separately. "
               + ("Independent surrogate accuracy against converged HF remains unproven; training-label accuracy is separate. "
                  if not converged_hf_accuracy_proven else "")
               + "No absolute physical or continuous-band certificate is claimed.")
    save("finished_finite_posterior_controls")
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--winner", required=True)
    parser.add_argument("--output", help="Separate controls directory; existing matching plans resume without repeated HF attempts")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    winner_path = Path(args.winner)
    winner = json.loads(winner_path.read_text(encoding="utf-8"))
    _, task_id = validate_winner(config, winner)
    original = workspace_path(config)
    output = Path(args.output) if args.output else original.parent / (original.name + "_final_checks") / task_id
    state = run_checks(config, winner, output, _file_hash(winner_path))
    print(json.dumps({"status": state["status"], "report": str(output.resolve() / "report.json")}, ensure_ascii=False))
    return 0 if state["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
