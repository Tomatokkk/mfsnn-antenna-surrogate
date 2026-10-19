import tempfile
import unittest
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
from shared.em_validation import read_network, response_metrics, assess_mesh, target_with_error_bound, renormalize_oneport, mesh_stop_evidence
from shared.cst_evidence import maximum_complex_delta, validate_saved_cst_mesh


class EMEvidenceTests(unittest.TestCase):
    def test_standard_library_curve_check_uses_native_peaks_and_band_endpoints(self):
        first = ([2., 3.1, 5., 10.6, 12.], [.1j]*5)
        second = ([2., 4.999, 5., 5.001, 12.], [.1j, .1j, .3j, .1j, .1j])
        self.assertAlmostEqual(maximum_complex_delta(first, second, [3.1, 10.6]), .2)
        with self.assertRaises(ValueError):
            maximum_complex_delta(first, ([4., 6., 8.], [.1j]*3), [3.1, 10.6])

    def test_explicit_hf_gate_requires_independent_curves_and_native_accuracy_stop(self):
        # Labelled CST API fixture; actual hardware checks are stored separately.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.cst'
            logs = Path(directory)/'model/Result'
            logs.mkdir(parents=True)
            (logs/'Model.log').write_text('QTEM mode')
            success = 'Desired accuracy limit reached, mesh adaptation stopped.'
            (logs/'output.txt').write_text(success)
            native = SimpleNamespace(get_tree_items=lambda: [
                r'1D Results\S-Parameters\S1,1', r'1D Results\Adaptive Meshing\Delta S'],
                get_all_run_ids=lambda **kwargs: [0, 1, 2, 3])
            offsets = {1: 0., 2: .0001, 3: .0002, 0: .0002}
            def item(key, run_id=0):
                if 'Delta S' in key:
                    return SimpleNamespace(get_xdata=lambda: [2., 3.], get_ydata=lambda: [.0002, .0003])
                return SimpleNamespace(get_xdata=lambda: [2., 7., 12.],
                    get_ydata=lambda: [complex(.1+offsets[run_id])]*3,
                    get_ref_imp_data=lambda: [50+0j]*3,
                    get_parameter_combination=lambda: {'Mesh Pass': float(run_id)} if run_id else {})
            native.get_result_item = item
            fake_cst, fake_results = ModuleType('cst'), ModuleType('cst.results')
            fake_results.ProjectFile = lambda *args, **kwargs: SimpleNamespace(get_3d=lambda: native)
            fake_cst.results = fake_results
            settings = {'band_ghz': [3.1, 10.6], 'max_delta_s': .001}
            with patch.dict(sys.modules, {'cst': fake_cst, 'cst.results': fake_results}):
                self.assertTrue(validate_saved_cst_mesh(path, settings)['approved'])
                offsets[3] = .01
                self.assertFalse(validate_saved_cst_mesh(path, settings)['approved'])
                offsets[3] = .0002
                (logs/'output.txt').write_text('Maximum number of passes reached, mesh adaptation stopped.')
                self.assertFalse(validate_saved_cst_mesh(path, settings)['approved'])
                (logs/'output.txt').write_text(success+'\nSome (Q)TEM modes are not defined')
                self.assertFalse(validate_saved_cst_mesh(path, settings)['approved'])

    def test_initial_fd_pass_limit_does_not_override_later_broadband_success(self):
        model = 'Mesh adaptation terminated because the maximum number of passes is reached.'
        output = 'Desired accuracy limit reached, mesh adaptation stopped.'
        status = mesh_stop_evidence(model, output)
        self.assertTrue(status['any_initial_or_final_pass_limit'])
        self.assertTrue(status['final_broadband_accuracy_reached'])
        self.assertFalse(status['maximum_passes_reached'])
        status = mesh_stop_evidence(model, 'Maximum number of passes reached, mesh adaptation stopped.')
        self.assertTrue(status['maximum_passes_reached'])
        self.assertFalse(status['final_broadband_accuracy_reached'])

    def test_two_modes_retains_first_reflection_and_checks_reference(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"network.s2p"
            data = "# GHZ S RI R 50\n3.1 .1 0 .002 0 .003 0 .8 0\n7 .2 0 .002 0 .003 0 .8 0\n10.6 .1 0 .002 0 .003 0 .8 0\n"
            path.write_text(data)
            f, s = read_network(path)
            self.assertEqual(s.shape, (3, 4))
            self.assertAlmostEqual(response_metrics(f, s[:, 0])["worst_s11_db"], 20*np.log10(.2))
            path.write_text(data.replace("R 50", "R 75"))
            with self.assertRaises(ValueError):
                read_network(path)

    def test_deep_dip_does_not_pass_broadband(self):
        report = response_metrics([2, 3.1, 7, 10.6, 12], [.5+0j, .2+0j, .001+0j, .2+0j, .5+0j])
        self.assertLess(report["minimum_s11_db"], -30)
        self.assertFalse(report["meets_target_on_evaluated_grid"])

    def test_requires_two_consecutive_passes_and_no_pass_limit(self):
        self.assertFalse(assess_mesh([.01, .0005])["convergence_demonstrated"])
        self.assertTrue(assess_mesh([.01, .0005, .0004], independent_delta_s=[.0008, .0007])["convergence_demonstrated"])
        self.assertFalse(assess_mesh([.0005, .0004], maximum_passes_reached=True)["convergence_demonstrated"])
        self.assertFalse(assess_mesh([.0005, .0004], independent_delta_s=[.004, .009])["convergence_demonstrated"])
        self.assertFalse(assess_mesh([.0005, .0004])["convergence_demonstrated"])

    def test_minus30_requires_numerical_margin(self):
        self.assertFalse(target_with_error_bound(.031, .001))
        self.assertTrue(target_with_error_bound(.030, .001))

    def test_real_reference_renormalization_preserves_load_impedance(self):
        load = np.array([50., 75., 100.])
        old = (load-55)/(load+55)
        np.testing.assert_allclose(renormalize_oneport(old, 55), (load-50)/(load+50), atol=1e-15)
        with self.assertRaises(ValueError):
            renormalize_oneport(old, 55+1j)


if __name__ == "__main__":
    unittest.main()
