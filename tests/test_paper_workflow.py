"""Production paper controller/UI and coupled sampling, using labelled mocks."""

import copy
import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from shared.config import DEFAULT_CONFIG, parameter_catalog, apply_parameter_selection
from shared.campaign import build_campaign
from shared.affine_domain import AffineDomain
from sensitivity.paper_controller import PaperDomainController, PaperDomainSettings
from sensitivity.fgsa import analyze_fgsa
from sensitivity.performance_domain import confine_domain
from optimization.surrogate import SurrogateInterface
from optimization.candidate import build_s11_response
from optimization.optimizer import AntennaOptimizer, OptimizationSettings
from optimization.objective import S11ObjectiveConfig
from optimization.pso import PSOConfig
from optimization.controller import OptimizationController
from windows_cst_runner.wsl_predictor import validate_model_parameters
from windows_cst_runner.gui import CSTCampaignApp


ROOT = Path(__file__).resolve().parents[1]


def fake_curves(parameters, frequency):
    a, b = (parameters["Rx"]-5)/10.5, (parameters["Ry"]-5)/7
    db = -20+15*(a+b-1)**2+.1*np.sin(frequency)
    return build_s11_response(frequency, 10**(db/20), np.zeros_like(frequency))


class TestPaperController(unittest.TestCase):
    def config(self, directory):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["project"]["workspace"] = directory
        baseline = {name: float(spec["value"]) for name, spec in parameter_catalog(config).items()}
        return config, baseline

    def test_complete_external_anchors_enter_new_physics_sampling_without_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            config, baseline = self.config(directory)
            bounds = {'Rx': (5., 15.5), 'Ry': (5., 12.)}
            settings = PaperDomainSettings(fgsa_samples=12, prescreen_samples=12, target_s11_db=-30.)
            anchors = [{'Rx': 7., 'Ry': 8.}, {'Rx': 10., 'Ry': 9.}]
            ordinary = PaperDomainController(config, bounds, baseline, settings)
            protected = PaperDomainController(config, bounds, baseline, settings, protected_designs=anchors)
            self.assertNotEqual(ordinary.fgsa_data_id, protected.fgsa_data_id)
            manifest = protected.prepare_fgsa()
            self.assertEqual(len(manifest), 12)
            np.testing.assert_array_equal(manifest[list(bounds)].iloc[:2].to_numpy(), [[7., 8.], [10., 9.]])
            with self.assertRaisesRegex(ValueError, '全部实体'):
                PaperDomainController(config, bounds, baseline, settings, protected_designs=[{'Rx': 7.}])

    def test_two_stages_cache_and_formal_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            config, baseline = self.config(directory)
            bounds = {"Rx": (5., 15.5), "Ry": (5., 12.)}
            settings = PaperDomainSettings(fgsa_samples=30, prescreen_samples=30, target_s11_db=-15, response_points=21)
            executed = []
            def worker(campaign, manifest, path, **kwargs):
                updated = manifest.copy()
                for index, task in manifest.iterrows():
                    job = Path(directory)/"cst/jobs"/str(task.task_id)
                    if not (job/"s11.csv").exists():
                        executed.append(str(task.task_id))
                        job.mkdir(parents=True)
                        f = np.linspace(3.1, 10.6, 51)
                        r = fake_curves(task, f)
                        pd.DataFrame({"frequency": f, "ReS11": r["re_s11"], "ImS11": r["im_s11"]}).to_csv(job/"s11.csv", index=False)
                        (job/"job.json").write_text(json.dumps(campaign._job(task)), encoding="utf-8")
                        (job/"status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
                    updated.loc[index, "status"] = "completed"
                updated.to_csv(path, index=False)
                return updated
            with patch("windows_cst_runner.controller.CampaignController.run_task_manifest", autospec=True, side_effect=worker):
                controller = PaperDomainController(config, bounds, baseline, settings)
                first = controller.run_fgsa()
                self.assertTrue(first.informative)
                self.assertLessEqual(first.retained, 2)
                result = controller.run_prescreen()
                self.assertTrue(result.report["confinement_applied"])
                self.assertTrue(result.space.contains(result.samples[bounds.keys()].to_numpy()).all() if not result.report["confinement_applied"] else result.space.contains(result.samples.loc[result.samples.selected, list(bounds)].to_numpy()).all())
                before = len(executed)
                controller.run_fgsa()
                controller.run_prescreen()
                self.assertEqual(len(executed), before)
                # Changing quality selection reuses the original FGSA CST data.
                changed = PaperDomainController(config, bounds, baseline,
                    PaperDomainSettings(fgsa_samples=30, prescreen_samples=30, target_s11_db=-16, response_points=21))
                changed.analyze_fgsa()
                self.assertEqual(changed.fgsa_data_id, controller.fgsa_data_id)
                self.assertNotEqual(changed.identity, controller.identity)
            self.assertFalse((Path(directory)/"data/datasets/lf_dataset.csv").exists())
            choices = {name: {"selected": name in bounds, "value": baseline[name], "bounds": bounds.get(name)}
                       for name in parameter_catalog(config)}
            apply_parameter_selection(config, choices)
            config["model_domain"] = result.space.to_dict()
            config["schema_version"] = 3
            config["sampling"].update(lf_designs=15, hf_designs=5, test_designs=5)
            manifest = build_campaign(config)
            self.assertTrue(result.space.contains(manifest[list(bounds)].to_numpy()).all())
            self.assertEqual(len(manifest), 25)
            self.assertEqual(json.loads((Path(directory)/"data/campaign/campaign.json").read_text())["sampling_method"], "affine_hit_and_run")

    def test_no_approval_means_no_cst_solver_start(self):
        with tempfile.TemporaryDirectory() as directory:
            config, baseline = self.config(directory)
            controller = PaperDomainController(config, {"Rx": (5., 15.5)}, baseline, PaperDomainSettings(fgsa_samples=6))
            with patch.object(controller.campaign, "doctor", return_value={}), patch.object(controller.campaign, "_run_one") as run:
                with self.assertRaisesRegex(RuntimeError, "人工确认"):
                    controller.run_fgsa()
            run.assert_not_called()

    def test_incomplete_data_cannot_produce_pca_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            config, baseline = self.config(directory)
            controller = PaperDomainController(config, {"Rx": (5., 15.5)}, baseline, PaperDomainSettings(fgsa_samples=6))
            controller.prepare_fgsa()
            with self.assertRaises(FileNotFoundError):
                controller.prepare_prescreen()
            self.assertFalse((controller.output_dir/"model_domain.json").exists())

    def test_quality_screening_keeps_native_peak_between_fgsa_feature_points(self):
        with tempfile.TemporaryDirectory() as directory:
            config, baseline = self.config(directory)
            controller = PaperDomainController(config, {"Rx": (5., 15.5)}, baseline,
                PaperDomainSettings(fgsa_samples=6, response_points=3))
            manifest = controller.prepare_fgsa()
            for task in manifest.to_dict("records"):
                job = Path(directory)/"cst/jobs"/task["task_id"]
                job.mkdir(parents=True)
                pd.DataFrame({"frequency": [3.1, 4.999, 5., 5.001, 6.85, 10.6],
                              "ReS11": [.1, .1, .8, .1, .1, .1],
                              "ImS11": [0.]*6}).to_csv(job/"s11.csv", index=False)
                (job/"job.json").write_text(json.dumps(controller.campaign._job(task)), encoding="utf-8")
                (job/"status.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            _, features, scores = controller._load("fgsa", 6)
            np.testing.assert_allclose(features, -20.)
            np.testing.assert_allclose(scores, 20*np.log10(.8))


class CoupledSurrogate(SurrogateInterface):
    def __init__(self, domain):
        self.domain = domain
        self.seen = []
        self._metadata = {"design_columns": domain.names,
                          "bounds": dict(zip(domain.names, domain.physical_bounds.tolist())),
                          "frequency": {"start_ghz": 3.1, "stop_ghz": 10.6}, "model_domain": domain.to_dict()}
    @property
    def metadata(self):
        return self._metadata
    def predict_s11(self, parameters, frequencies):
        self.domain.encode([parameters[name] for name in self.domain.names])
        self.seen.append(parameters)
        return fake_curves(parameters, frequencies)
    def predict_batch(self, parameters, frequencies):
        return [self.predict_s11(p, frequencies) for p in parameters]


class TestCoupledModelCompatibility(unittest.TestCase):
    def domain(self):
        rng = np.random.default_rng(6)
        x = np.column_stack((5+10.5*rng.random(80), 5+7*rng.random(80)))
        y = (x[:, 0]-5)/10.5+(x[:, 1]-5)/7
        first = analyze_fgsa(x, y, {"Rx": (5., 15.5), "Ry": (5., 12.)})
        return first.space(dimensions=1)

    def test_pso_searches_latent_and_never_predicts_off_plane(self):
        domain = self.domain()
        surrogate = CoupledSurrogate(domain)
        settings = OptimizationSettings(parameter_bounds=dict(zip(domain.names, domain.physical_bounds.tolist())),
            baseline_parameters=domain.parameter_dict(domain.anchor), objective=S11ObjectiveConfig(3.1, 10.6),
            pso=PSOConfig(population_size=12, iterations=20, random_seed=42))
        result = AntennaOptimizer(surrogate, settings).run()
        self.assertEqual(result.pso_result.best_position.shape, (1,))
        self.assertTrue(domain.contains([result.best.parameters[name] for name in domain.names]))
        self.assertLess(result.best.worst_s11_db, -19.)
        self.assertTrue(domain.contains([[p[name] for name in domain.names] for p in surrogate.seen]).all())

    def test_saved_pso_history_decodes_latent_coordinates_to_real_dimensions(self):
        domain = self.domain()
        surrogate = CoupledSurrogate(domain)
        settings = OptimizationSettings(parameter_bounds=dict(zip(domain.names, domain.physical_bounds.tolist())),
            baseline_parameters=domain.parameter_dict(domain.anchor),
            pso=PSOConfig(population_size=6, iterations=4))
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config["project"]["workspace"] = directory
            config["antenna"]["variables"] = dict(zip(domain.names, domain.physical_bounds.tolist()))
            config["antenna"]["name"] = "analytic_history_fixture"
            config["antenna"]["screening"] = {"constraints": []}
            controller = OptimizationController(config, surrogate, settings)
            controller.run()
            history = pd.read_csv(controller.output_dir/"pso_history.csv")
            actual = history[domain.names].to_numpy(float)
            self.assertTrue(domain.contains(actual).all())
            latent = history[[f"latent_z{i+1}" for i in range(domain.dimensions)]].to_numpy(float)
            np.testing.assert_allclose(domain.decode(latent), actual)

    def test_independently_legal_parameters_are_rejected_off_plane(self):
        domain = self.domain()
        metadata = CoupledSurrogate(domain).metadata
        validate_model_parameters(metadata, domain.parameter_dict(domain.anchor))
        with self.assertRaisesRegex(ValueError, "耦合"):
            validate_model_parameters(metadata, {"Rx": 5.1, "Ry": 11.9})

    def test_actual_trainer_checkpoint_and_prediction_guards(self):
        import torch
        from linux_mfsnn_trainer.pipeline import train_campaign, inspect_model_checkpoint, predict_curve
        from optimization.mfsnn_surrogate import MFSNNSurrogate
        from shared.config import initialize_workspace
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as directory:
                domain = self.domain()
                config = copy.deepcopy(DEFAULT_CONFIG)
                config["project"]["workspace"] = directory
                baseline = domain.parameter_dict(domain.anchor)
                choices = {name: {"selected": name in domain.names,
                                  "value": baseline.get(name, spec["value"]),
                                  "bounds": domain.physical_bounds[domain.names.index(name)].tolist() if name in domain.names else None}
                           for name, spec in parameter_catalog(config).items()}
                apply_parameter_selection(config, choices)
                config["schema_version"], config["model_domain"] = 3, domain.to_dict()
                config["frequency"].update(start_ghz=3.1, stop_ghz=10.6, export_points=21, training_points=21)
                config["sampling"].update(lf_designs=18, hf_designs=8, test_designs=6)
                config["training"].update(lf_hidden=[16, 16], hf_hidden=[16], lf_epochs=12, hf_epochs=15, batch_size=128)
                layout = initialize_workspace(config)
                for index, (filename, count) in enumerate((("lf_dataset.csv", 18), ("hf_dataset.csv", 8), ("test_dataset.csv", 6))):
                    points, _ = domain.sample(count, 40+index)
                    frames = []
                    f = np.linspace(3.1, 10.6, 21)
                    for i, p in enumerate(points):
                        r = fake_curves(dict(zip(domain.names, p)), f)
                        frames.append(pd.DataFrame({"design_id": f"analytic_{index}_{i}", "Rx": p[0], "Ry": p[1],
                                                    "frequency": f, "ReS11": r["re_s11"], "ImS11": r["im_s11"]}))
                    pd.concat(frames).to_csv(layout["datasets"]/filename, index=False)
                train_campaign(config)
                path = layout["training"]/"mfsnn_model.pt"
                metadata = inspect_model_checkpoint(path)
                self.assertEqual(metadata["model_domain"]["domain_id"], domain.to_dict()["domain_id"])
                self.assertEqual(metadata["fidelity"], config["fidelity"])
                self.assertTrue(all(len(value) == 64 for value in metadata["dataset_versions"].values()))
                model = MFSNNSurrogate(path)
                self.assertEqual(len(model.predict_s11(baseline, f)["s11_db"]), 21)
                with self.assertRaisesRegex(ValueError, "耦合"):
                    model.predict_s11({"Rx": 5.1, "Ry": 11.9}, f)
                with self.assertRaisesRegex(ValueError, "耦合"):
                    predict_curve(path, {"Rx": 5.1, "Ry": 11.9}, Path(directory)/"invalid.csv")
        finally:
            torch.set_num_threads(old_threads)


class PaperApp(CSTCampaignApp):
    def _read_settings(self):
        return {}
    def _write_settings(self, *args):
        pass


class TestProductionPaperGUI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        try:
            self.app = PaperApp(ROOT/"configs/antenna1_smoke.json")
        except tk.TclError as error:
            self.temp.cleanup()
            self.skipTest(str(error))
        self.app.withdraw()
        self.app.variables["workspace"].set(self.temp.name)
        self.app.update_idletasks()
        self.tab = self.app.morris_screening_tab
    def tearDown(self):
        if hasattr(self, "app"):
            for callback in self.app.tk.call("after", "info"):
                self.app.after_cancel(callback)
            self.app.destroy()
        self.temp.cleanup()

    def test_two_paper_pages_no_market_and_default_hf(self):
        self.assertEqual([self.tab.steps.tab(tab, "text") for tab in self.tab.steps.tabs()],
                         ["① FGSA联合方向降维", "② 性能筛选与PCA约束"])
        self.assertEqual(self.tab.variables["fidelity"].get(), "hf")
        self.assertEqual(self.tab.variables["fgsa_samples"].get(), "50")
        self.assertEqual(len(self.app.workflow.notebook.tabs()), 3)
        self.assertFalse(self.tab.advanced_section.expanded)

    def test_guard_stale_and_incomplete_results(self):
        with patch("sensitivity.paper_gui.messagebox.showinfo"):
            self.tab.enter_range_search()
            self.tab.apply_recommendation()
        self.assertEqual(self.tab.steps.select(), str(self.tab.screening_page))
        bounds, _, _ = self.tab._arguments()
        x = np.asarray([bounds[name] for name in bounds]).mean(axis=1)+np.random.default_rng(4).uniform(-.001, .001, (50, len(bounds)))
        first = analyze_fgsa(x, x[:, 0], bounds)
        self.tab.fgsa_result, self.tab.fgsa_signature = first, self.tab._signatures()[0]
        self.tab._changed()
        self.assertEqual(str(self.tab.next_button.cget("state")), "normal")
        self.tab.variables["threshold"].set("0.95")
        self.assertEqual(str(self.tab.next_button.cget("state")), "disabled")

    def test_handoff_preserves_all_dimensions_and_complete_mapping(self):
        bounds, _, _ = self.tab._arguments()
        names = list(bounds)
        limits = np.asarray(list(bounds.values()))
        x = limits[:, 0]+np.random.default_rng(12).random((60, len(bounds)))*(limits[:, 1]-limits[:, 0])
        first = analyze_fgsa(x, x[:, 0], bounds)
        reduced = first.space(dimensions=3)
        physical, _ = reduced.sample(40, 5)
        result = confine_domain(reduced, physical, np.full(40, -15.))
        self.tab.domain_result, self.tab.domain_signature = result, self.tab._signatures()[1]
        with patch("sensitivity.paper_gui.messagebox.askyesno", return_value=True), patch("sensitivity.paper_gui.messagebox.showinfo"):
            self.tab.apply_recommendation()
        self.assertEqual([name for name, row in self.app.parameter_rows.items() if row["selected"].get()], names)
        self.assertEqual(self.app.config_data["model_domain"]["domain_id"], result.space.to_dict()["domain_id"])
        self.assertTrue(result.space.contains([float(self.app.parameter_rows[name]["value"].get()) for name in names]))
        with patch("windows_cst_runner.gui.messagebox.showerror") as errors:
            self.assertTrue(self.app._save_form())
            errors.assert_not_called()
        saved = json.loads(Path(self.app.config_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["schema_version"], 3)
        self.assertEqual(saved["model_domain"]["domain_id"], result.space.to_dict()["domain_id"])

    def test_minimum_window_can_scroll_advanced_settings(self):
        self.tab.steps.select(self.tab.range_page)
        self.tab.advanced_section.toggle()
        self.app.geometry("1000x700")
        self.app.deiconify()
        self.app.update()
        self.tab.second_canvas.yview_moveto(1.)
        self.app.update_idletasks()
        self.assertAlmostEqual(self.tab.second_canvas.yview()[1], 1., places=2)


if __name__ == "__main__":
    unittest.main()
