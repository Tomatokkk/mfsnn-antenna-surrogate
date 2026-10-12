"""Real Tk smoke tests with isolated settings; never start CST or WSL."""

import tempfile
import copy
import subprocess
import sys
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from shared.config import load_config
from windows_cst_runner.gui import CSTCampaignApp
from windows_cst_runner.workflow import APP_VERSION


ROOT = Path(__file__).resolve().parents[1]


class IsolatedApp(CSTCampaignApp):
    def _read_settings(self):
        return {}

    def _write_settings(self, config_path, workspace):
        self.saved_settings = (str(config_path), str(workspace))

    def _make_screening_tab(self, parent):
        # Retain explicit regression coverage for the old front end. New
        # production paper pages are tested independently, not renamed Morris.
        from sensitivity.morris_gui import MorrisScreeningTab
        return MorrisScreeningTab(parent, self)


class TestWorkflowGUI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        try:
            self.app = IsolatedApp(ROOT / "configs/antenna1_smoke.json")
        except tk.TclError as error:
            self.temporary.cleanup()
            self.skipTest(f"Tk unavailable: {error}")
        self.app.withdraw()
        self.app.variables["workspace"].set(self.temporary.name)
        self.app.update_idletasks()

    def tearDown(self):
        if hasattr(self, "app"):
            # Isolated Tk roots must not leave queued callbacks in Tcl's
            # shared event loop for the next GUI smoke test.
            for callback in self.app.tk.call("after", "info"):
                self.app.after_cancel(callback)
            self.app.destroy()
        self.temporary.cleanup()

    def test_only_three_primary_stages_and_tools_hidden(self):
        tabs = self.app.workflow.notebook.tabs()
        self.assertEqual(len(tabs), 3)
        self.assertEqual(self.app.workflow.notebook.tab(tabs[0], "text"), "1. 敏感参数与范围")
        screening_steps = self.app.morris_screening_tab.steps
        self.assertEqual([screening_steps.tab(tab, "text") for tab in screening_steps.tabs()],
                         ["① 找敏感参数", "② 搜索并验证范围"])
        self.assertEqual(self.app.tools_window.state(), "withdrawn")
        self.assertIn(APP_VERSION, self.app.title())
        self.assertFalse(self.app.morris_screening_tab.advanced_section.expanded)
        self.assertFalse(self.app.optimization_tab.advanced_section.expanded)

    def test_navigation_to_training_and_model_pages(self):
        for name in ("sensitive_parameters", "range_search", "parameters", "simulation", "training_run", "model", "pso"):
            self.app.show_workflow_page(name)
            stage, frame = self.app.workflow.pages[name]
            self.assertEqual(self.app.workflow.notebook.select(), str(self.app.workflow.stages[stage]))
            self.assertEqual(self.app.workflow.groups[stage].select(), str(frame))
        self.app._open_model_page()
        self.assertEqual(self.app.workflow.groups["optimization"].select(), str(self.app.workflow.pages["model"][1]))

    def _install_domain(self, assessment, ranges, ready=True):
        screening = self.app.morris_screening_tab
        screening.domain_result = SimpleNamespace(
            parameter_assessment=pd.DataFrame(assessment), recommended_ranges=pd.DataFrame(ranges),
            certificate={"training_ready": ready, "range_status": "HF 支持的经验范围"},
        )
        screening.domain_signature = screening._range_signature()
        screening.training_choices = {row["parameter"]: tk.BooleanVar(value=row.get("selected", True)) for row in assessment}

    def test_screening_only_moves_to_range_search_not_training(self):
        screening = self.app.morris_screening_tab
        screening.result = SimpleNamespace(completed_trajectories=8, settings=SimpleNamespace(trajectories=8), parameter_sensitivity=pd.DataFrame([
            {"parameter": "Rx", "recommendation": "高/保留"},
            {"parameter": "g", "recommendation": "低/可固定"},
        ]))
        screening.screening_signature = screening._input_signature()
        before = {name: row["selected"].get() for name, row in self.app.parameter_rows.items()}
        with patch("sensitivity.morris_gui.messagebox.showinfo"):
            screening.apply_recommendation()
            screening.enter_range_search()
        self.assertEqual(before, {name: row["selected"].get() for name, row in self.app.parameter_rows.items()})
        self.assertEqual(screening.steps.select(), str(screening.range_page))
        screening.parameter_rows["Rx"]["lower"].set("6")
        screening.steps.select(screening.screening_page)
        with patch("sensitivity.morris_gui.messagebox.showinfo") as notice:
            screening.enter_range_search()
        notice.assert_called_once()
        self.assertEqual(screening.steps.select(), str(screening.screening_page))

    def test_partial_morris_cannot_enter_range_search(self):
        screening = self.app.morris_screening_tab
        screening.result = SimpleNamespace(completed_trajectories=3, settings=SimpleNamespace(trajectories=8))
        screening.screening_signature = screening._input_signature()
        screening._inputs_changed()
        self.assertEqual(str(screening.next_button.cget("state")), "disabled")
        with patch("sensitivity.morris_gui.messagebox.showinfo") as notice:
            screening.enter_range_search()
        notice.assert_called_once()
        self.assertEqual(screening.steps.select(), str(screening.screening_page))

    def test_range_carries_parameters_fixed_values_and_band_with_confirmation(self):
        screening = self.app.morris_screening_tab
        screening.parameter_rows["Rx"]["lower"].set("6")
        screening.parameter_rows["Rx"]["upper"].set("14")
        screening.parameter_rows["g"]["baseline"].set("0.25")
        screening.variables["start_ghz"].set("3.1")
        screening.variables["stop_ghz"].set("10.6")
        self._install_domain([
            {"parameter": "Rx", "selected": True, "best_observed_value": 10.0},
            {"parameter": "g", "selected": False, "best_observed_value": 0.25},
        ], [
            {"parameter": "Rx", "recommended_lower": 6.0, "recommended_upper": 14.0},
            {"parameter": "g", "recommended_lower": 0.15, "recommended_upper": 0.55},
        ])
        with patch("sensitivity.morris_gui.messagebox.showinfo"), patch("sensitivity.morris_gui.messagebox.askyesno", return_value=True) as confirm:
            screening.apply_recommendation()
        confirm.assert_called_once()
        self.assertEqual([name for name, row in self.app.parameter_rows.items() if row["selected"].get()], ["Rx"])
        self.assertEqual(self.app.parameter_rows["Rx"]["lower"].get(), "6")
        self.assertEqual(self.app.parameter_rows["g"]["value"].get(), "0.25")
        self.assertEqual(self.app.variables["stop_ghz"].get(), "10.6")
        self.assertEqual(self.app.optimization_tab.variables["start_ghz"].get(), "3.1")
        with patch("windows_cst_runner.gui.messagebox.showerror") as errors:
            self.assertTrue(self.app._save_form())
            errors.assert_not_called()
        saved = load_config(self.app.config_path)
        self.assertEqual(saved["antenna"]["variables"]["Rx"]["bounds"], [6.0, 14.0])
        self.assertEqual(saved["antenna"]["fixed"]["g"], 0.25)
        self.assertEqual(saved["frequency"]["stop_ghz"], 10.6)

    def test_missing_screening_result_does_not_mutate_parameters(self):
        before = {name: row["selected"].get() for name, row in self.app.parameter_rows.items()}
        with patch("sensitivity.morris_gui.messagebox.showinfo"):
            self.app.morris_screening_tab.apply_recommendation()
        self.assertEqual(before, {name: row["selected"].get() for name, row in self.app.parameter_rows.items()})

    def test_model_gate_and_worker_switch_guard(self):
        self.assertEqual(str(self.app.optimization_tab.start_button.cget("state")), "disabled")
        self.app.worker_thread = SimpleNamespace(is_alive=lambda: True)
        with patch("windows_cst_runner.gui.messagebox.showinfo"), \
                patch("windows_cst_runner.gui.filedialog.askopenfilename") as config_dialog, \
                patch("windows_cst_runner.gui.filedialog.askdirectory") as workspace_dialog:
            self.app._choose_config()
            self.app._choose_workspace()
        config_dialog.assert_not_called()
        workspace_dialog.assert_not_called()

    def test_advanced_settings_toggle_without_losing_values(self):
        section = self.app.optimization_tab.advanced_section
        section.toggle()
        self.assertTrue(section.expanded)
        self.app.optimization_tab.variables["random_seed"].set("123")
        section.toggle()
        self.assertFalse(section.expanded)
        self.assertEqual(self.app.optimization_tab.variables["random_seed"].get(), "123")

    def test_range_advanced_controls_remain_scrollable_at_minimum_size(self):
        screening = self.app.morris_screening_tab
        screening.steps.select(screening.range_page)
        screening.advanced_section.toggle()
        self.app.geometry("1000x700")
        self.app.deiconify()
        self.app.update()
        self.assertTrue(screening.advanced_section.expanded)
        region = [float(value) for value in screening.range_canvas.cget("scrollregion").split()]
        self.assertGreater(region[3], screening.range_canvas.winfo_height())
        screening.range_canvas.yview_moveto(1.)
        self.app.update_idletasks()
        self.assertAlmostEqual(screening.range_canvas.yview()[1], 1., places=2)

    def test_domain_logs_and_progress_are_coalesced(self):
        self.app._window_interaction_active = False
        screening = self.app.morris_screening_tab
        screening.active_operation = "domain_run"
        for i in range(20):
            self.app.events.put(("morris", "domain_log", f"message {i}"))
            self.app.events.put(("morris", "domain_progress", {"current": i, "total": 20, "message": "test"}))
        with patch.object(screening, "append_log_batch") as logs, patch.object(screening, "handle_event") as events:
            self.app._poll_events()
        logs.assert_called_once()
        self.assertEqual(len(logs.call_args.args[0]), 20)
        events.assert_called_once_with("domain_progress", {"current": 19, "total": 20, "message": "test"})

    def test_invalid_form_does_not_partially_mutate_active_config(self):
        original = copy.deepcopy(self.app.config_data)
        self.app.variables["lf_designs"].set("100")
        self.app.variables["stop_ghz"].set("not-a-number")
        with patch("windows_cst_runner.gui.messagebox.showerror"):
            self.assertFalse(self.app._save_form())
        self.assertEqual(self.app.config_data, original)

    def test_domain_result_uses_verified_fixed_values(self):
        screening = self.app.morris_screening_tab
        self._install_domain([
                {"parameter": "Rx", "selected": True, "best_observed_value": 11.2},
                {"parameter": "g", "selected": False, "best_observed_value": 0.22},
            ], [
                {"parameter": "Rx", "recommended_lower": 10.0, "recommended_upper": 12.0},
                {"parameter": "g", "recommended_lower": 0.15, "recommended_upper": 0.55},
            ])
        with patch("sensitivity.morris_gui.messagebox.showinfo"), patch("sensitivity.morris_gui.messagebox.askyesno", return_value=True):
            screening.apply_recommendation()
        self.assertEqual(self.app.parameter_rows["Rx"]["lower"].get(), "10")
        self.assertEqual(self.app.parameter_rows["g"]["value"].get(), "0.22")

    def test_incomplete_or_stale_range_cannot_be_applied(self):
        screening = self.app.morris_screening_tab
        self._install_domain([{"parameter": "Rx", "selected": True, "best_observed_value": 11.2}],
                             [{"parameter": "Rx", "recommended_lower": 10.0, "recommended_upper": 12.0}], ready=False)
        before = self.app.parameter_rows["Rx"]["lower"].get()
        with patch("sensitivity.morris_gui.messagebox.showinfo") as notice:
            screening.apply_recommendation()
        notice.assert_called_once()
        self.assertEqual(before, self.app.parameter_rows["Rx"]["lower"].get())
        screening.domain_result.certificate["training_ready"] = True
        screening.variables["domain_rounds"].set("3")
        with patch("sensitivity.morris_gui.messagebox.showinfo"):
            screening.apply_recommendation()
        self.assertEqual(before, self.app.parameter_rows["Rx"]["lower"].get())

    def test_declining_to_fix_low_sensitivity_variable_does_not_mutate_training(self):
        screening = self.app.morris_screening_tab
        self._install_domain([
            {"parameter": "Rx", "selected": True, "best_observed_value": 11.2},
            {"parameter": "g", "selected": False, "best_observed_value": 0.22},
        ], [{"parameter": "Rx", "recommended_lower": 10.0, "recommended_upper": 12.0},
            {"parameter": "g", "recommended_lower": 0.15, "recommended_upper": 0.55}])
        before = {name: row["selected"].get() for name, row in self.app.parameter_rows.items()}
        with patch("sensitivity.morris_gui.messagebox.askyesno", return_value=False):
            screening.apply_recommendation()
        self.assertEqual(before, {name: row["selected"].get() for name, row in self.app.parameter_rows.items()})

    def test_model_load_enables_optimization_and_dynamic_parameters(self):
        metadata = {
            "design_columns": ["Rx", "Ry"],
            "bounds": {"Rx": [5.0, 15.5], "Ry": [5.0, 15.5]},
            "frequency": {"start_ghz": 3.1, "stop_ghz": 10.6, "export_points": 41},
        }
        self.app.optimization_tab.model_loaded(metadata)
        self.assertEqual(str(self.app.optimization_tab.start_button.cget("state")), "normal")
        self.assertEqual(set(self.app.optimization_tab.parameter_rows), {"Rx", "Ry"})

    def test_config_reopen_rebuilds_navigation_and_clears_old_prediction(self):
        self.app.prediction_parameters = {"Rx": 9}
        self.app.prediction_output_path = Path("old.csv")
        with patch("windows_cst_runner.gui.filedialog.askopenfilename", return_value=str(ROOT / "configs/antenna1_smoke.json")):
            self.app._choose_config()
        self.app.update_idletasks()
        self.assertEqual(len(self.app.workflow.notebook.tabs()), 3)
        self.assertIsNone(self.app.prediction_parameters)
        self.assertIsNone(self.app.prediction_output_path)
        self.assertEqual(self.app.tools_window.state(), "withdrawn")


class TestWindowsDependencyIsolation(unittest.TestCase):
    def test_windows_gui_import_does_not_load_pytorch(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import windows_cst_runner.gui; assert 'torch' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lazy_network_public_api_remains_compatible(self):
        from mfsnn import MFSNN
        from mfsnn.models import MFSNN as NetworkClass
        self.assertIs(MFSNN, NetworkClass)


if __name__ == "__main__":
    unittest.main()
