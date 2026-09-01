import unittest
from types import SimpleNamespace

from windows_cst_runner.tk_performance import debounce_matplotlib_resize
from windows_cst_runner.gui import _overlay_settings


class _FakeWidget:
    def __init__(self):
        self.binding = None
        self.jobs = {}
        self.cancelled = []
        self.next_job = 0

    def bind(self, event, callback):
        self.binding = (event, callback)

    def after(self, _delay, callback):
        self.next_job += 1
        self.jobs[self.next_job] = callback
        return self.next_job

    def after_cancel(self, job):
        self.cancelled.append(job)
        self.jobs.pop(job, None)

    def winfo_exists(self):
        return True


class _FakeCanvas:
    def __init__(self):
        self.widget = _FakeWidget()
        self.sizes = []

    def get_tk_widget(self):
        return self.widget

    def resize(self, event):
        self.sizes.append((event.width, event.height))


class TestTkPlotPerformance(unittest.TestCase):
    def test_legacy_settings_overlay_keeps_new_defaults(self):
        base = {
            "sampling": {"lf_designs": 2, "hf_designs": 1},
            "calibration": {"reference_design": {"Rx": 7.31}, "min_correlation": 0.8},
        }
        legacy = {
            "sampling": {"lf_designs": 40},
            "calibration": {"min_correlation": 0.9},
        }
        merged = _overlay_settings(base, legacy)
        self.assertEqual(merged["sampling"], {"lf_designs": 40, "hf_designs": 1})
        self.assertEqual(merged["calibration"]["reference_design"], {"Rx": 7.31})
        self.assertEqual(merged["calibration"]["min_correlation"], 0.9)

    def test_matplotlib_resize_keeps_only_the_latest_window_size(self):
        canvas = _FakeCanvas()
        debounce_matplotlib_resize(canvas, delay_ms=180)
        event_name, handler = canvas.widget.binding
        self.assertEqual(event_name, "<Configure>")

        handler(SimpleNamespace(width=800, height=500))
        handler(SimpleNamespace(width=920, height=610))

        self.assertEqual(canvas.widget.cancelled, [1])
        self.assertEqual(len(canvas.widget.jobs), 1)
        next(iter(canvas.widget.jobs.values()))()
        self.assertEqual(canvas.sizes, [(920, 610)])


if __name__ == "__main__":
    unittest.main()
