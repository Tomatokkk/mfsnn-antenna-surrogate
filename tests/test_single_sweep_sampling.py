"""One-sweep training checks use labelled API fixtures, never real CST evidence."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from shared.config import DEFAULT_CONFIG, initialize_workspace
from shared.campaign import completed_job_status
from shared.cst_evidence import validate_single_sweep_saved_cst, validate_single_sweep_settings
from windows_cst_runner.cst_worker import _adaptation_history, run_job


SETTINGS = {'mode': 'single_broadband_sweep', 'band_ghz': [3.1, 10.6], 'max_abs_s11': 1.02}
ADAPTATION = {'min_passes': 4, 'max_passes': 16, 'max_delta_s': .0005,
              'band_ghz': [3.1, 10.6], 'broadband_check': False}
FINISHED = 'Finished the general purpose interpolative broadband frequency sweep:'
SUCCESS = 'All broadband sweep convergence criteria have been satisfied after calculating 17 frequency samples.'


class SingleSweepSamplingTests(unittest.TestCase):
    def test_disable_only_outer_broadband_check_and_preserve_discrete_adaptation(self):
        frequency = {'start_ghz': 2., 'stop_ghz': 12.}
        history = _adaptation_history(ADAPTATION, 'fd-tet', frequency)
        self.assertIn('.MinPasses 4', history)
        self.assertIn('.MaxPasses 16', history)
        self.assertIn('.MaxDeltaS 0.0005', history)
        self.assertIn('.NumberOfDeltaSChecks 2', history)
        self.assertIn('.EnableInnerSParameterAdaptation True', history)
        self.assertIn('.AddSParameterStopCriterion False, 3.1, 10.6, 0.0005, 2, False', history)
        legacy = {key: value for key, value in ADAPTATION.items() if key != 'broadband_check'}
        default = _adaptation_history(legacy, 'fd-tet', frequency)
        self.assertEqual(default, _adaptation_history({**legacy, 'broadband_check': True}, 'fd-tet', frequency))
        self.assertIn('.AddSParameterStopCriterion False, 3.1, 10.6, 0.0005, 2, True', default)
        with self.assertRaises(ValueError):
            _adaptation_history(ADAPTATION, 'td', frequency)
        for bad in (0, 1, None, 'False'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _adaptation_history({**ADAPTATION, 'broadband_check': bad}, 'fd-tet', frequency)

    def test_sampling_settings_reject_invalid_mode_band_and_threshold(self):
        self.assertEqual(validate_single_sweep_settings(SETTINGS), SETTINGS)
        for invalid in ({}, {**SETTINGS, 'mode': 'strict'}, {**SETTINGS, 'extra': 1},
                {**SETTINGS, 'band_ghz': [10.6, 3.1]}, {**SETTINGS, 'band_ghz': [True, 10.6]},
                {**SETTINGS, 'max_abs_s11': float('nan')}, {**SETTINGS, 'max_abs_s11': True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_single_sweep_settings(invalid)

    def _evidence(self, directory, sweeps=1, warning='', value=.2, impedance=50., frequency=None):
        path = Path(directory)/'model.cst'
        logs = Path(directory)/'model/Result'
        logs.mkdir(parents=True, exist_ok=True)
        (logs/'Model.log').write_text(('Number of mesh cells : 120000\n'+FINISHED+'\n')*sweeps+warning)
        (logs/'output.txt').write_text('Adaptive mesh refinement pass 15\nAll S-Parameters = 0.0004\n'
            'Adaptive mesh refinement pass 16\nAll S-Parameters = 0.0003\n'
            'Mesh adaptation terminated because the maximum number of passes is reached.\n'+(SUCCESS+'\n')*sweeps+warning)
        native_item = SimpleNamespace(get_xdata=lambda: frequency or [2., 7., 12.],
            get_ydata=lambda: [complex(value)]*3, get_ref_imp_data=lambda: [complex(impedance)]*3)
        native = SimpleNamespace(get_tree_items=lambda: [r'1D Results\S-Parameters\S1,1'],
            get_result_item=lambda key: native_item)
        fake_cst, fake_results = ModuleType('cst'), ModuleType('cst.results')
        fake_results.ProjectFile = lambda *args, **kwargs: SimpleNamespace(get_3d=lambda: native)
        fake_cst.results = fake_results
        with patch.dict(sys.modules, {'cst': fake_cst, 'cst.results': fake_results}):
            return validate_single_sweep_saved_cst(path, SETTINGS, ADAPTATION)

    def test_sampling_accepts_one_sweep_but_records_initial_cap_without_claiming_mesh_convergence(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = self._evidence(directory)
            self.assertTrue(evidence['approved'])
            self.assertEqual(evidence['broadband_sweep_count'], 1)
            self.assertEqual(evidence['mesh_cells'], 120000)
            self.assertEqual(evidence['initial_adaptation']['pass_count'], 16)
            self.assertTrue(evidence['initial_adaptation']['maximum_passes_reached'])
            self.assertFalse(evidence['initial_adaptation']['inner_delta_criterion_met'])
            self.assertFalse(evidence['mesh_convergence_proven'])
            self.assertFalse(evidence['final_hf_target_certified'])
            self.assertTrue(Path(evidence['report_path']).is_file())

    def test_sampling_rejects_extra_sweeps_modes_nonpassivity_bad_reference_and_missing_band(self):
        invalid = [dict(sweeps=2), dict(warning='Some (Q)TEM modes are not defined'),
            dict(warning='At least one propagating mode is not considered'), dict(value=1.04),
            dict(value=float('nan')), dict(impedance=75.), dict(frequency=[4., 7., 12.])]
        for options in invalid:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as directory:
                evidence = self._evidence(directory, **options)
                self.assertFalse(evidence['approved'])
                self.assertFalse(evidence['mesh_convergence_proven'])

    def test_completed_cache_requires_sampling_evidence_and_does_not_bypass_strict_hf_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config['project']['workspace'] = directory
            config['fidelity']['hf']['sampling_validation'] = copy.deepcopy(SETTINGS)
            layout = initialize_workspace(config)
            folder = layout['cst_jobs']/'fixture'
            folder.mkdir()
            design = {'Rx': 8., 'Ry': 8., 'Gx': 8., 'Gy': 7.}
            job = {'fidelity': 'hf', 'antenna': config['antenna'], 'frequency': config['frequency'],
                   'mesh': config['fidelity']['hf'], 'design': design}
            task = {'task_id': 'fixture', 'fidelity': 'hf', **design}
            (folder/'job.json').write_text(json.dumps(job))
            (folder/'s11.csv').write_text('fixture')
            status = {'status': 'completed'}
            (folder/'status.json').write_text(json.dumps(status))
            self.assertIsNone(completed_job_status(config, task))
            report = folder/'sampling.json'; report.write_text('{}')
            status['sampling_validation'] = {'approved': True, 'report_path': str(report), 'mesh_convergence_proven': False}
            (folder/'status.json').write_text(json.dumps(status))
            self.assertIsNotNone(completed_job_status(config, task))
            config['fidelity']['hf']['validation'] = {'max_delta_s': .001, 'band_ghz': [3.1, 10.6]}
            job['mesh'] = config['fidelity']['hf']
            (folder/'job.json').write_text(json.dumps(job))
            self.assertIsNone(completed_job_status(config, task))
            status['electromagnetic_validation'] = {'approved': True, 'report_path': str(report)}
            (folder/'status.json').write_text(json.dumps(status))
            self.assertIsNotNone(completed_job_status(config, task))

    def test_worker_stores_sampling_report_without_strict_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = {'task_id': 'fixture', 'design_id': 'fixture', 'fidelity': 'hf',
                'output_dir': str(root), 'design': {'Rx': 8., 'Ry': 8., 'Gx': 8., 'Gy': 7.},
                'antenna': copy.deepcopy(DEFAULT_CONFIG['antenna']),
                'frequency': {'start_ghz': 2., 'stop_ghz': 12., 'export_points': 3},
                'mesh': {'solver_kind': 'fd-tet', 'sampling_validation': SETTINGS, 'adaptation_settings': ADAPTATION}}
            job_path = root/'job.json'; job_path.write_text(json.dumps(job))
            report_path = root/'fixture_sampling_report.json'; report_path.write_text('{}')
            modules = {name: ModuleType(name) for name in ('cst', 'cst.interface', 'cst.post_processing', 'cst.post_processing.s_parameters')}
            project = SimpleNamespace(save=lambda *args, **kwargs: None, close=lambda: None,
                model3d=SimpleNamespace(run_solver=lambda: True))
            modules['cst.interface'].DesignEnvironment = SimpleNamespace(new=lambda: SimpleNamespace(new_mws=lambda: project, close=lambda: None))
            modules['cst'].interface = modules['cst.interface']

            def export(project, name, **kwargs):
                Path(name+'.s1p').write_text('# GHZ S RI R 50\n2 .2 0\n7 .2 0\n12 .2 0\n')

            modules['cst.post_processing.s_parameters'].export_touchstone = export
            with patch.dict(sys.modules, modules), patch('windows_cst_runner.cst_worker._build_project'), \
                    patch('windows_cst_runner.cst_worker._solver_statistics', return_value={'mesh_cells': 120000}), \
                    patch('shared.cst_evidence.validate_single_sweep_saved_cst', return_value={
                        'approved': True, 'report_path': str(report_path), 'mesh_convergence_proven': False}):
                self.assertEqual(run_job(job_path), 0)
            status = json.loads((root/'status.json').read_text())
            self.assertTrue(status['sampling_validation']['approved'])
            self.assertNotIn('electromagnetic_validation', status)
            self.assertEqual(status['status'], 'completed')


if __name__ == '__main__':
    unittest.main()
