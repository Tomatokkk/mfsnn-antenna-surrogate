"""Isolated final-control guards; analytic fixtures only, never CST evidence."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from shared.config import DEFAULT_CONFIG
from scripts.verify_cpw_final_candidate import (
    CASE_NAMES, hf_evidence, run_checks, scenario_configs, validate_winner,
)


def fixture_config(root):
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["project"]["workspace"] = str(root / "source")
    parameters = {"Rx": 8., "Ry": 8., "Gx": 8., "Gy": 7.}
    for name, value in list(config["antenna"]["fixed"].items()):
        if name != "port_air_margin_factor":
            parameters[name] = value
            config["antenna"]["variables"][name] = {"bounds": [.8 * value, 1.2 * value]}
            del config["antenna"]["fixed"][name]
    geometry = config["antenna"]["geometry"]
    geometry["ports"] = [{"kind": "waveguide", "number": 1, "modes": 1,
        "orientation": "ymin", "on_boundary": True,
        "x": ["-2*(w0+2*g)", "2*(w0+2*g)"], "y": [0, 0],
        "z": ["substrate_thickness-1.5*(w0+2*g)",
              "substrate_thickness+metal_thickness+1.5*(w0+2*g)"]}]
    geometry["boundaries"] = {axis + side: "open"
                              for axis in ("x", "y", "z") for side in ("min", "max")}
    geometry["boundaries"]["x_symmetry"] = "magnetic"
    geometry["background"] = {"calculation_box": {
        "x": ["-board_width/2-24.177", "board_width/2+24.177"],
        "y": [0, "board_length+24.177"],
        "z": [-24.177, "substrate_thickness+metal_thickness+24.177"]}}
    config["fidelity"]["hf"].update(solver_kind="fd-tet", mesh_adaptation=True,
        validation={"max_delta_s": .001, "band_ghz": [3.1, 10.6], "consecutive": 2})
    return config, {"parameters": parameters, "task_id": "fixture_hf"}


class FinalCandidateGuards(unittest.TestCase):
    def test_requires_complete_finite_physical_design_and_safe_task(self):
        config, winner = fixture_config(Path("fixture"))
        self.assertEqual(len(validate_winner(config, winner)[0]), 15)
        cases = []
        missing = copy.deepcopy(winner); del missing["parameters"]["g"]; cases.append(missing)
        extra = copy.deepcopy(winner); extra["parameters"]["port_air_margin_factor"] = 4.; cases.append(extra)
        for value in (float("nan"), True, 100.):
            invalid = copy.deepcopy(winner); invalid["parameters"]["g"] = value; cases.append(invalid)
        unsafe = copy.deepcopy(winner); unsafe["task_id"] = "../source"; cases.append(unsafe)
        incomplete = copy.deepcopy(winner); incomplete["complete_parameters"] = winner["parameters"]; cases.append(incomplete)
        for invalid in cases:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_winner(config, invalid)

    def test_controls_preserve_physics_and_use_real_tet_refinement(self):
        config, _ = fixture_config(Path("fixture"))
        old = copy.deepcopy(config)
        cases = scenario_configs(config, Path("controls"))
        self.assertEqual(config, old)
        self.assertEqual(tuple(cases), CASE_NAMES)
        for case in cases.values():
            for key in ("physics_revision", "variables", "fixed"):
                self.assertEqual(case["antenna"][key], config["antenna"][key])
            self.assertEqual(case["antenna"]["geometry"]["operations"], config["antenna"]["geometry"]["operations"])
            self.assertEqual(case["antenna"]["geometry"]["materials"], config["antenna"]["geometry"]["materials"])
            self.assertFalse(case["reference_qualification"]["training_data_import_allowed"])
        self.assertIn("2.5", cases["port_h25"]["antenna"]["geometry"]["ports"][0]["z"][0])
        self.assertEqual(cases["port_h25"]["antenna"]["geometry"]["background"], config["antenna"]["geometry"]["background"])
        self.assertEqual(cases["box36p265"]["antenna"]["geometry"]["ports"], config["antenna"]["geometry"]["ports"])
        fine = cases["fine"]["fidelity"]["hf"]
        self.assertEqual(fine["fd_tet_mesh"], {"steps_per_box_near": 24, "steps_per_box_far": 16})
        self.assertEqual(fine["adaptation_settings"]["max_delta_s"], .00025)
        self.assertEqual(fine["validation"]["max_delta_s"], .0005)

    def test_controls_reject_a_different_reference_port_instead_of_silently_replacing_it(self):
        config, _ = fixture_config(Path("fixture"))
        config["antenna"]["geometry"]["ports"][0]["x"] = [-100, 100]
        with self.assertRaisesRegex(ValueError, "reference"):
            scenario_configs(config, Path("controls"))

    def test_unapproved_reference_never_spends_new_hf(self):
        config, winner = fixture_config(Path("fixture"))
        with patch("scripts.verify_cpw_final_candidate.completed_job_status", return_value=None):
            with self.assertRaisesRegex(ValueError, "matching completed"):
                hf_evidence(config, winner["parameters"], winner["task_id"])

    def test_native_worst_point_is_checked_in_addition_to_exported_curve(self):
        with tempfile.TemporaryDirectory() as directory:
            config, winner = fixture_config(Path(directory))
            folder = Path(config["project"]["workspace"]) / "cst/jobs/fixture_hf"
            native = folder / "native_mesh_history"
            native.mkdir(parents=True)
            for name in ("model.cst", "job.json"):
                (folder / name).write_text("ANALYTIC TEST FIXTURE", encoding="utf-8")
            pd.DataFrame({"frequency": [3.1, 7., 10.6], "ReS11": [.2, .2, .2], "ImS11": [0., 0., 0.]}).to_csv(folder / "s11.csv", index=False)
            pd.DataFrame({"frequency": [3.1, 6., 7., 10.6], "ReS11": [.2, .4, .2, .2], "ImS11": [0., 0., 0., 0.]}).to_csv(native / "run_4_50ohm.csv", index=False)
            report = {"project": str(folder / "model.cst"),
                "approved": True, "native_criterion_met": True, "independent_criterion_met": True,
                "reference_ohm": 50, "band_ghz": [3.1, 10.6], "threshold": .001, "consecutive_required": 2,
                "mesh_stop_evidence": {"final_broadband_accuracy_reached": True, "maximum_passes_reached": False},
                "runs": {"4": {"parameters": {"Mesh Pass": 4}, "csv": "run_4_50ohm.csv"}}}
            report_path = native / "history.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            status = {"status": "completed", "mesh_cells": 100,
                "electromagnetic_validation": {"approved": True, "report_path": str(report_path)}}
            with patch("scripts.verify_cpw_final_candidate.completed_job_status", return_value=status):
                evidence, _ = hf_evidence(config, winner["parameters"], winner["task_id"])
            self.assertTrue(evidence["exported_curve_metrics"]["meets_target_on_evaluated_grid"])
            self.assertFalse(evidence["meets_target_on_evaluated_grids"])

    def test_target_skip_writes_plan_without_constructing_cst_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, winner = fixture_config(root)
            evidence = {"task_id": "fixture_hf", "worst_s11_db": -9.,
                "meets_target_on_evaluated_grids": False, "mesh_cells": 100}
            with patch("scripts.verify_cpw_final_candidate.hf_evidence", return_value=(evidence, (np.array([3.1, 7., 10.6]), np.full(3, .4)))), \
                    patch("scripts.verify_cpw_final_candidate.CampaignController") as controller:
                state = run_checks(config, winner, root / "controls")
            controller.assert_not_called()
            self.assertEqual(state["status"], "skip_not_target_candidate")
            self.assertEqual(state["additional_hf_attempts"], 0)
            self.assertTrue((root / "controls/prospective_plan.json").is_file())

    def test_failure_is_retained_and_other_controls_run_once_then_resume_without_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, winner = fixture_config(root)
            curve = (np.array([3.1, 7., 10.6]), np.full(3, .2 + 0j))

            def evidence(case, parameters, task_id):
                cells = 200 if case["project"]["name"] == "cpw_final_fine" else 100
                return {"task_id": task_id, "worst_s11_db": -13., "meets_target_on_evaluated_grids": True,
                        "mesh_cells": cells}, curve

            class Controller:
                constructed = []
                approved_previews_rebuilt = 0

                def __init__(self, case):
                    self.name = case["project"]["name"]
                    self.constructed.append(self.name)

                def approval_status(self):
                    return {"approved": True}

                def build_preview(self):
                    raise AssertionError("Already approved previews must be reused")

                def approve_preview(self):
                    raise AssertionError("Already approved previews must be reused")

                def validate_prediction(self, parameters):
                    if self.name.endswith("port_h25"):
                        raise RuntimeError("Analytic fixture: mode validation failed")
                    return {"task_id": "fixture_case"}

            with patch("scripts.verify_cpw_final_candidate.hf_evidence", side_effect=evidence), \
                    patch("scripts.verify_cpw_final_candidate.CampaignController", Controller):
                first = run_checks(config, winner, root / "controls")
                second = run_checks(config, winner, root / "controls")
            self.assertEqual(len(Controller.constructed), 3)
            self.assertEqual(first["scenarios"]["port_h25"]["status"], "failed")
            self.assertEqual(first["scenarios"]["fine"]["status"], "completed")
            self.assertEqual(second["additional_hf_attempts"], 3)
            self.assertEqual(second["status"], "needs_attention")
            self.assertFalse(second["target_all_scenarios"])
            self.assertTrue(second["fine_mesh_cells_increased"])

    def test_target_success_does_not_hide_failed_stability_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, winner = fixture_config(root)

            def evidence(case, parameters, task_id):
                name = case["project"]["name"]
                amplitude = .21 if name == "cpw_final_port_h25" else .2
                return {"task_id": task_id, "worst_s11_db": float(20 * np.log10(amplitude)),
                    "meets_target_on_evaluated_grids": True,
                    "mesh_cells": 200 if name == "cpw_final_fine" else 100}, (
                        np.array([3.1, 7., 10.6]), np.full(3, amplitude + 0j))

            class Controller:
                def __init__(self, case):
                    pass

                def approval_status(self):
                    return {"approved": True}

                def validate_prediction(self, parameters):
                    return {"task_id": "fixture_case"}

            with patch("scripts.verify_cpw_final_candidate.hf_evidence", side_effect=evidence), \
                    patch("scripts.verify_cpw_final_candidate.CampaignController", Controller):
                state = run_checks(config, winner, root / "controls")
            self.assertTrue(state["target_all_scenarios"])
            self.assertFalse(state["stability_passed"])
            self.assertEqual(state["status"], "needs_attention")
            self.assertFalse(state["physical_certification"])
            self.assertFalse(state["continuous_band_certified"])

    def test_surrogate_accuracy_remains_separate_from_passing_em_controls(self):
        for model_passed in (False, True):
            with self.subTest(model_passed=model_passed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config, winner = fixture_config(root)
                winner.update(surrogate_validation={"passed": model_passed},
                    reference_workflow_completed=True, reference_acceptance_passed=True,
                    best_observed_in_finite_search=True)

                def evidence(case, parameters, task_id):
                    cells = 200 if case["project"]["name"] == "cpw_final_fine" else 100
                    return {"task_id": task_id, "worst_s11_db": -13.,
                        "meets_target_on_evaluated_grids": True, "mesh_cells": cells}, (
                            np.array([3.1, 7., 10.6]), np.full(3, .2 + 0j))

                class Controller:
                    def __init__(self, case):
                        pass

                    def approval_status(self):
                        return {"approved": True}

                    def validate_prediction(self, parameters):
                        return {"task_id": "fixture_case"}

                with patch("scripts.verify_cpw_final_candidate.hf_evidence", side_effect=evidence), \
                        patch("scripts.verify_cpw_final_candidate.CampaignController", Controller):
                    state = run_checks(config, winner, root / "controls")
                self.assertTrue(state["em_scenario_target_passed"])
                self.assertTrue(state["stability_passed"])
                self.assertEqual(state["surrogate_validation_passed"], model_passed)
                self.assertEqual(state["overall_passed"], model_passed)
                self.assertEqual(state["status"], "completed" if model_passed else "needs_attention")

    def test_fast_label_accuracy_cannot_promote_passing_em_checks_to_strict_workflow_reliability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, winner = fixture_config(root)
            winner.update(surrogate_validation={"passed": True,
                "reference_profile": "single_broadband_sweep_training_labels",
                "accuracy_against_converged_hf_proven": False},
                reference_workflow_completed=True, reference_acceptance_passed=True)

            def evidence(case, parameters, task_id):
                cells = 200 if case["project"]["name"] == "cpw_final_fine" else 100
                return {"task_id": task_id, "worst_s11_db": -13.,
                    "meets_target_on_evaluated_grids": True, "mesh_cells": cells}, (
                        np.array([3.1, 7., 10.6]), np.full(3, .2 + 0j))

            class Controller:
                def __init__(self, case):
                    pass

                def approval_status(self):
                    return {"approved": True}

                def validate_prediction(self, parameters):
                    return {"task_id": "fixture_case"}

            with patch("scripts.verify_cpw_final_candidate.hf_evidence", side_effect=evidence), \
                    patch("scripts.verify_cpw_final_candidate.CampaignController", Controller):
                state = run_checks(config, winner, root / "controls")
            self.assertTrue(state["em_scenario_target_passed"])
            self.assertTrue(state["stability_passed"])
            self.assertTrue(state["quick_label_accuracy_passed"])
            self.assertTrue(state["training_label_accuracy_passed"])
            self.assertFalse(state["converged_hf_accuracy_proven"])
            self.assertFalse(state["surrogate_validation_passed"])
            self.assertFalse(state["overall_passed"])
            self.assertEqual(state["status"], "needs_attention")


if __name__ == "__main__":
    unittest.main()
