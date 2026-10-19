import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import pandas as pd
import torch

from linux_mfsnn_trainer.pipeline import INPUT_COLUMNS, inspect_model_checkpoint
from mfsnn.models import MFSNN
from shared.campaign import build_campaign, completed_job_status, combine_results
from shared.config import (
    DEFAULT_CONFIG,
    apply_parameter_selection,
    load_config,
    parameter_catalog,
    save_workspace_bundle,
    variable_names,
    workspace_layout,
)
from windows_cst_runner.controller import CampaignController, evaluate_fidelity_pair
from windows_cst_runner.cst_worker import (
    _evaluate,
    _geometry_history,
    _mesh_history,
    _parse_touchstone,
    _port_history,
    _frequency_solver_history,
    _fd_tet_mesh_history,
    _adaptation_history,
    _background_history,
    _fd_port_settings_history,
)
from windows_cst_runner.wsl_predictor import (
    WSLModelPredictor,
    compare_prediction_to_cst,
    unc_model_path_to_linux,
    validate_model_parameters,
)


class TestCampaign(unittest.TestCase):
    def test_explicit_tetrahedral_mesh_sizing_is_opt_in_and_solver_specific(self):
        self.assertEqual(_fd_tet_mesh_history({'solver_kind': 'fd-tet'}), '')
        self.assertEqual(_fd_tet_mesh_history({}), '')
        settings = {'steps_per_box_near': 24, 'steps_per_box_far': 16}
        mesh = {'solver_kind': 'fd-tet', 'fd_tet_mesh': settings}
        history = _fd_tet_mesh_history(mesh)
        self.assertEqual(history, '\n'.join([
            'With Mesh', ' .MeshType "Tetrahedral"',
            'End With', 'With MeshSettings', ' .SetMeshType "Tet"', ' .Set "Version", 1%',
            ' .Set "StepsPerBoxNear", "24"', ' .Set "StepsPerBoxFar", "16"',
            ' .Set "ModelBoxDescrNear", "maxedge"', ' .Set "ModelBoxDescrFar", "maxedge"',
            ' .Set "UseMaxStepAbsolute", "0"', ' .Set "MaxStepNear", "0"',
            ' .Set "MaxStepFar", "0"', ' .Set "UseSameNearToAndFarFrom", "0"', 'End With']))
        self.assertNotIn('CellsPerWavelengthPolicy', history)
        self.assertNotIn('StepsPerWavelengthTet', history)
        with self.assertRaisesRegex(ValueError, 'solver_kind fd-tet'):
            _fd_tet_mesh_history({'fd_tet_mesh': settings})
        for bad in ({}, [], {**settings, 'unknown': 1}, {'steps_per_box_near': 24},
                    {'steps_per_wavelength': 8, 'minimum_steps': 12}):
            with self.subTest(settings=bad), self.assertRaises(ValueError):
                _fd_tet_mesh_history({'solver_kind': 'fd-tet', 'fd_tet_mesh': bad})
        for name in settings:
            for value in (True, False, 0, -1, float('nan'), float('inf'), '8', None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    _fd_tet_mesh_history({'solver_kind': 'fd-tet',
                                          'fd_tet_mesh': {**settings, name: value}})

    def test_fixed_box_compensates_cst_structure_box_including_port_extents(self):
        history = _background_history({'calculation_box': {
            'x': [-40.,40.], 'y': [0,80.], 'z': [-25.,27.]}}, {})
        self.assertIn('Boundary.GetStructureBox', history)
        self.assertIn('bgzmin = cbzmin-(-25)', history)
        self.assertIn('bgzmax = (27)-cbzmax', history)
        self.assertIn('.ZmaxSpace bgzmax', history)
        self.assertIn('Port/model exceeds fixed box', history)
        with self.assertRaises(ValueError):
            _background_history({'calculation_box': {'x':[0,0], 'y':[0,2], 'z':[-2,2]}}, {})

    def test_retry_archives_complete_prior_project_and_refuses_foreign_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config('configs/antenna1_smoke.json')
            config['project']['workspace'] = directory
            controller = CampaignController(config, log_callback=lambda _: None)
            folder = controller.layout['cst_jobs']/'preserved_attempt'
            result = folder/'model/Result'
            result.mkdir(parents=True)
            (folder/'model.cst').write_bytes(b'prior-project')
            (result/'output.txt').write_text('prior-native-log')
            (folder/'s11.csv').write_text('prior-curve')
            archived = controller._archive_previous_attempt(folder)
            self.assertFalse(folder.exists())
            self.assertEqual((archived/'model.cst').read_bytes(), b'prior-project')
            self.assertEqual((archived/'model/Result/output.txt').read_text(), 'prior-native-log')
            self.assertEqual((archived/'s11.csv').read_text(), 'prior-curve')
            with self.assertRaises(ValueError):
                controller._archive_previous_attempt(Path(directory)/'unrelated')

    def test_candidate_and_calibration_caches_reject_changed_job_despite_completed_status(self):
        # Explicit local CST fixture, no solver is launched by this test.
        with tempfile.TemporaryDirectory() as directory:
            config = load_config('configs/antenna1_smoke.json')
            config['project']['workspace'] = directory
            controller = CampaignController(config, log_callback=lambda _: None)
            executed = []
            def fake_worker(task):
                executed.append(task['task_id'])
                folder = controller.layout['cst_jobs']/task['task_id']
                folder.mkdir(exist_ok=True)
                (folder/'job.json').write_text(json.dumps(controller._job(task)))
                pd.DataFrame({'frequency': [3.1, 7., 10.6], 'ReS11': [.3, .1, -.2],
                              'ImS11': [.1, -.1, .2]}).to_csv(folder/'s11.csv', index=False)
                status = {'status': 'completed', 'mesh_cells': 6000 if task['fidelity']=='hf' else 1000,
                          'solver_seconds': 6. if task['fidelity']=='hf' else 1.}
                (folder/'status.json').write_text(json.dumps(status))
                return status
            with patch.object(controller, 'doctor'), patch.object(controller, 'require_model_approval'), \
                    patch.object(controller, '_run_one', side_effect=fake_worker):
                parameters = {name: spec['value'] for name,spec in parameter_catalog(config).items()
                              if spec['selected']}
                first = controller.validate_prediction(parameters)
                controller.validate_prediction(parameters)
                self.assertEqual(len(executed), 1)
                job_path = controller.layout['cst_jobs']/first['task_id']/'job.json'
                job = json.loads(job_path.read_text())
                job['mesh']['ratio_limit'] += 1
                job_path.write_text(json.dumps(job))
                controller.validate_prediction(parameters)
                self.assertEqual(len(executed), 2)
                controller.calibrate_fidelity()
                controller.calibrate_fidelity()
                self.assertEqual(len(executed), 4)
                job_path = controller.layout['cst_jobs']/controller._calibration_tasks()[1]['task_id']/'job.json'
                job = json.loads(job_path.read_text())
                job['design']['Rx'] += .001
                job_path.write_text(json.dumps(job))
                controller.calibrate_fidelity()
                self.assertEqual(len(executed), 5)

    def test_leftover_csv_or_changed_mesh_is_not_a_completed_reusable_job(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config("configs/antenna1_smoke.json")
            config['project']['workspace'] = directory
            controller = CampaignController(config)
            task = build_campaign(config).iloc[0].to_dict()
            folder = controller.layout['cst_jobs']/str(task['task_id'])
            folder.mkdir()
            (folder/'s11.csv').write_text('frequency,ReS11,ImS11\n3.1,0.1,0\n', encoding='utf-8')
            (folder/'job.json').write_text(json.dumps(controller._job(task)), encoding='utf-8')
            self.assertIsNone(completed_job_status(config, task))
            for state in ('running', 'failed', 'completed'):
                (folder/'status.json').write_text(json.dumps({'status': state}), encoding='utf-8')
                self.assertEqual(completed_job_status(config, task) is not None, state == 'completed')
            job = json.loads((folder/'job.json').read_text())
            job['mesh']['lines_per_wavelength'] += 1
            (folder/'job.json').write_text(json.dumps(job), encoding='utf-8')
            self.assertIsNone(completed_job_status(config, task))
            with self.assertRaisesRegex(ValueError, '拒绝合并'):
                combine_results(config, [task])

    def test_lf_refinement_reuses_exact_hf_identity_and_preserves_failed_pair(self):
        # CST is replaced by a fixture; this tests cache identities, not EM accuracy.
        with tempfile.TemporaryDirectory() as directory:
            config = load_config('configs/antenna1_smoke.json')
            config['project']['workspace'] = directory
            controller = CampaignController(config, log_callback=lambda _: None)
            original_lf_lines = config['fidelity']['lf']['lines_per_wavelength']
            executed = []

            def fake_worker(task):
                executed.append(task['task_id'])
                folder = controller.layout['cst_jobs'] / task['task_id']
                folder.mkdir(exist_ok=True)
                (folder / 'job.json').write_text(json.dumps(controller._job(task)))
                coarse = (task['fidelity'] == 'lf' and
                          config['fidelity']['lf']['lines_per_wavelength'] == original_lf_lines)
                pd.DataFrame({'frequency': [3.1, 7., 10.6],
                              'ReS11': [.3, -.2, .1] if coarse else [.3, .1, -.2],
                              'ImS11': [.1, .2, -.1] if coarse else [.1, -.1, .2]}
                             ).to_csv(folder / 's11.csv', index=False)
                status = {'status': 'completed',
                          'mesh_cells': 6000 if task['fidelity'] == 'hf' else 1000,
                          'solver_seconds': 6. if task['fidelity'] == 'hf' else 1.}
                (folder / 'status.json').write_text(json.dumps(status))
                return status

            with patch.object(controller, 'doctor'), patch.object(controller, 'require_model_approval'), \
                    patch.object(controller, '_run_one', side_effect=fake_worker):
                original = controller.calibrate_fidelity()
                self.assertFalse(original['passed'])
                original_report_bytes = controller.calibration_path.read_bytes()
                original_pair_bytes = (controller.layout['calibration'] / 'paired_s11.csv').read_bytes()
                original_hf_job = (controller.layout['cst_jobs'] / original['hf_task_id'] / 'job.json')
                original_hf_bytes = original_hf_job.read_bytes()

                config['fidelity']['lf']['lines_per_wavelength'] += 4
                refined = controller.calibrate_fidelity()
                self.assertTrue(refined['passed'])
                self.assertEqual(len(executed), 3)  # Only the new LF was calculated.
                self.assertEqual(refined['hf_task_id'], original['hf_task_id'])
                self.assertNotEqual(refined['lf_task_id'], original['lf_task_id'])
                self.assertEqual(original_hf_job.read_bytes(), original_hf_bytes)
                self.assertEqual(refined['calibration_fingerprint'], controller.calibration_fingerprint())
                self.assertTrue(refined['task_sources']['hf']['reused'])
                archive = Path(refined['previous_report_archive'])
                self.assertEqual((archive / 'fidelity_calibration.json').read_bytes(), original_report_bytes)
                self.assertEqual((archive / 'paired_s11.csv').read_bytes(), original_pair_bytes)
                self.assertEqual(Path(refined['task_sources']['hf']['source_report_path']),
                                 archive / 'fidelity_calibration.json')

                # Reverting the LF profile can find its original task in history.
                config['fidelity']['lf']['lines_per_wavelength'] = original_lf_lines
                reverted = controller.calibrate_fidelity()
                self.assertEqual(len(executed), 3)
                self.assertEqual(reverted['lf_task_id'], original['lf_task_id'])
                self.assertFalse(reverted['passed'])

                # A forced pair is recalculated with the requested current IDs.
                forced = controller.calibrate_fidelity(force=True)
                self.assertEqual(len(executed), 5)
                self.assertFalse(forced['task_sources']['lf']['reused'])
                self.assertFalse(forced['task_sources']['hf']['reused'])

                # A changed HF numerical recipe cannot be accepted from history.
                config['fidelity']['hf']['ratio_limit'] += 1
                changed_hf = controller.calibrate_fidelity()
                self.assertEqual(len(executed), 6)
                self.assertNotEqual(changed_hf['hf_task_id'], original['hf_task_id'])
                self.assertFalse(changed_hf['task_sources']['hf']['reused'])

    def test_new_hf_protocol_cannot_reuse_completed_without_em_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config('configs/antenna1_smoke.json')
            config['project']['workspace'] = directory
            config['fidelity']['hf']['validation'] = {'max_delta_s': .001, 'band_ghz': [3.1, 10.6]}
            controller = CampaignController(config)
            task = build_campaign(config).query("fidelity == 'hf'").iloc[0].to_dict()
            folder = controller.layout['cst_jobs']/task['task_id']
            folder.mkdir()
            (folder/'job.json').write_text(json.dumps(controller._job(task)))
            (folder/'s11.csv').write_text('frequency,ReS11,ImS11\n3.1,.1,0\n')
            (folder/'status.json').write_text(json.dumps({'status': 'completed'}))
            self.assertIsNone(completed_job_status(config, task))
            report_path = folder/'evidence.json'
            report_path.write_text('{}')
            status = {'status': 'completed', 'electromagnetic_validation': {
                'approved': True, 'report_path': str(report_path)}}
            (folder/'status.json').write_text(json.dumps(status))
            self.assertIsNotNone(completed_job_status(config, task))

    def test_manifest_contains_separate_fidelity_and_test_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            config = {
                "project": {"workspace": "runs/test", "seed": 9},
                "sampling": {"lf_designs": 3, "hf_designs": 2, "test_designs": 1},
            }
            path = config_dir / "test.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            loaded = load_config(path)
            manifest = build_campaign(loaded)
            self.assertEqual(len(manifest), 6)
            self.assertEqual((manifest.fidelity == "lf").sum(), 3)
            self.assertEqual((manifest.split == "test").sum(), 1)
            self.assertTrue(manifest.task_id.is_unique)
            self.assertTrue(manifest.Rx.between(5.0, 15.5).all())
            self.assertTrue(manifest.Ry.between(5.0, 15.5).all())
            self.assertTrue(manifest.Gx.between(6.0, 11.0).all())
            self.assertTrue(manifest.Gy.between(6.0, 11.0).all())

    def test_changed_ranges_require_manifest_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            path = config_dir / "test.json"
            path.write_text(
                json.dumps({"project": {"workspace": "runs/test"}}), encoding="utf-8"
            )
            config = load_config(path)
            build_campaign(config)
            config["antenna"]["variables"]["Rx"]["bounds"][0] = 6.0
            with self.assertRaises(ValueError):
                build_campaign(config, overwrite=False)

    def test_changed_fidelity_requires_new_task_ids_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            path = config_dir / "test.json"
            path.write_text(
                json.dumps({"project": {"workspace": "runs/fidelity_change"}}),
                encoding="utf-8",
            )
            config = load_config(path)
            original = build_campaign(config)
            config["fidelity"]["lf"]["lines_per_wavelength"] += 1
            with self.assertRaisesRegex(ValueError, "保真度"):
                build_campaign(config, overwrite=False)
            regenerated = build_campaign(config, overwrite=True)
            self.assertNotEqual(original.task_id.iloc[0], regenerated.task_id.iloc[0])


class TestTouchstoneContract(unittest.TestCase):
    def test_malformed_or_nonfinite_touchstone_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "s11.s1p"
            job = {"design_id": "test", "fidelity": "hf", "design": {}}
            for data in ("2 nan 0\n", "2 0.1 0\n1 0.2 0\n", "2 0.1 0 99\n"):
                source.write_text("# GHz S RI R 50\n" + data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    _parse_touchstone(source, root / "s11.csv", job)

    def test_ri_touchstone_is_converted_to_training_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "s11.s1p"
            target = root / "s11.csv"
            source.write_text("! generated\n# GHz S RI R 50\n2.0 -0.8 0.2\n2.7 0.1 0.7\n", encoding="utf-8")
            job = {
                "design_id": "train_lf_00000",
                "fidelity": "lf",
                "design": {"W": 7.5, "L": 39.0},
            }
            self.assertEqual(_parse_touchstone(source, target, job), 2)
            frame = pd.read_csv(target)
            self.assertEqual(list(frame.columns), ["design_id", "fidelity", "W", "L", "frequency", "ReS11", "ImS11"])
            self.assertAlmostEqual(frame.ReS11.iloc[0], -0.8)

    def test_touchstone_columns_follow_arbitrary_design_variables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "s11.s1p"
            target = root / "s11.csv"
            source.write_text("# GHz S RI R 50\n1.0 -0.4 0.3\n", encoding="utf-8")
            job = {
                "design_id": "custom",
                "fidelity": "hf",
                "design": {"radius": 12.0, "gap": 0.8, "stub": 5.5},
            }
            _parse_touchstone(source, target, job)
            frame = pd.read_csv(target)
            self.assertEqual(
                list(frame.columns),
                [
                    "design_id",
                    "fidelity",
                    "radius",
                    "gap",
                    "stub",
                    "frequency",
                    "ReS11",
                    "ImS11",
                ],
            )


class TestDeclarativeAntennaRecipe(unittest.TestCase):
    def test_paper_recipe_is_loaded_and_expressions_are_evaluated(self):
        config = load_config("configs/antenna1_paper.json")
        self.assertEqual(variable_names(config), ["Rx", "Ry", "Gx", "Gy"])
        self.assertEqual(config["antenna"]["source"]["figure"], "Fig. 2")
        parameters = {
            **config["antenna"]["fixed"],
            "Rx": 10.25,
            "Ry": 10.25,
            "Gx": 8.5,
            "Gy": 8.5,
        }
        history = _geometry_history(config["antenna"]["geometry"], parameters)
        self.assertIn('.Name "left_ground"', history)
        self.assertIn('.Name "radiator"', history)
        self.assertIn('Solid.Add "antenna:feed_strip", "antenna:radiator"', history)
        self.assertAlmostEqual(_evaluate("Gy+H1+g+Ry", parameters), 26.05)
        self.assertAlmostEqual(_evaluate("2*Rx", parameters), 20.5)
        self.assertNotIn("port_ground_margin", config["antenna"]["fixed"])
        port = _port_history(config["antenna"]["geometry"]["ports"][0], parameters)
        self.assertIn(' .Xrange "-15.5", "15.5"', port)
        self.assertIn(' .Zrange "-6.4", "8.035"', port)

    def test_expression_language_rejects_code_execution(self):
        with self.assertRaises(ValueError):
            _evaluate("__import__('os').system('whoami')", {})

    def test_explicit_port_boundary_and_shield_preserve_legacy_defaults(self):
        port = {"x": [-1, 1], "y": [0, 0], "z": [-1, 1]}
        self.assertIn('.PortOnBound False', _port_history(port, {}))
        self.assertNotIn('.Shield', _port_history(port, {}))
        port.update(on_boundary=True, shield="PMC")
        history = _port_history(port, {})
        self.assertIn('.PortOnBound True', history)
        self.assertIn('.Shield "PMC"', history)
        port['shield'] = 'invalid'
        with self.assertRaises(ValueError):
            _port_history(port, {})

    def test_port_reference_plane_defaults_to_zero_and_supports_finite_expressions(self):
        port = {'x': [-1, 1], 'y': [-20, -20], 'z': [-1, 1]}
        self.assertIn('.ReferencePlaneDistance "0"', _port_history(port, {}))
        port['reference_plane_distance'] = '-feed_extension_mm'
        self.assertIn('.ReferencePlaneDistance "-20"', _port_history(port, {'feed_extension_mm': 20}))
        for value in (True, float('nan'), float('inf'), 'missing_parameter', '__import__("os")'):
            port['reference_plane_distance'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                _port_history(port, {})

    @staticmethod
    def _feed_extension_source_job():
        antenna = copy.deepcopy(load_config('configs/antenna1_smoke.json')['antenna'])
        geometry = antenna['geometry']
        for axis in ('x', 'y', 'z'):
            for side in ('min', 'max'):
                geometry['boundaries'][axis+side] = 'open'
        geometry['ports'][0]['on_boundary'] = True
        geometry['background'] = {'calculation_box': {
            'x': [-40, 40], 'y': [0, 80], 'z': [-25, 27]}}
        return {'antenna': antenna, 'design': {'Rx': 10.25, 'Ry': 10.25, 'Gx': 8.5, 'Gy': 8.5},
                'mesh': {'solver_kind': 'fd-tet'}}

    def test_feed_fixture_extends_only_known_lower_edges_and_retains_core_parameters(self):
        from scripts.diagnose_cpw_port import _extend_cpw_feed
        job = self._feed_extension_source_job()
        original = copy.deepcopy(job)
        fixture = _extend_cpw_feed(job, 20)
        self.assertEqual(fixture['complete_original_core_parameters'], {
            **original['antenna']['fixed'], **original['design']})
        self.assertEqual(len(fixture['complete_original_core_parameters']), 16)
        self.assertAlmostEqual(fixture['actual_total_board_length_mm'], 64.3)
        self.assertEqual(job['antenna']['geometry']['materials'], original['antenna']['geometry']['materials'])
        self.assertEqual(job['design'], original['design'])
        parameters = {**job['antenna']['fixed'], **job['design']}
        operations = copy.deepcopy(job['antenna']['geometry']['operations'])
        for op in operations:
            if op.get('name') in ('substrate', 'feed_strip'):
                self.assertEqual(_evaluate(op['y'][0], parameters), -20)
                op['y'][0] = 0
            elif op.get('name') in ('left_ground', 'right_ground'):
                for point in op['points'][:2]:
                    self.assertEqual(_evaluate(point[1], parameters), -20)
                    point[1] = 0
        self.assertEqual(operations, original['antenna']['geometry']['operations'])
        port = job['antenna']['geometry']['ports'][0]
        self.assertEqual([_evaluate(v, parameters) for v in port['y']], [-20, -20])
        self.assertEqual(_evaluate(port['reference_plane_distance'], parameters), -20)
        self.assertEqual(_evaluate(job['antenna']['geometry']['background']['calculation_box']['y'][0], parameters), -20)
        self.assertIn('.ReferencePlaneDistance "-20"', _port_history(port, parameters))
        self.assertNotEqual(job['antenna']['physics_revision'], original['antenna']['physics_revision'])
        self.assertTrue(fixture['physical_geometry_differs_from_unextended_antenna'])
        self.assertTrue(fixture['may_not_reuse_unextended_training_labels'])
        self.assertIn('not asserted', fixture['deembedding_scope'])

    def test_feed_fixture_rejects_bad_length_or_layout_without_mutation(self):
        from scripts.diagnose_cpw_port import _extend_cpw_feed
        for length in (float('nan'), float('inf'), True, 0, -1, 50.001):
            job = self._feed_extension_source_job()
            before = copy.deepcopy(job)
            with self.subTest(length=length), self.assertRaises(ValueError):
                _extend_cpw_feed(job, length)
            self.assertEqual(job, before)
        for change in ('name', 'upper_point', 'port_y', 'solver', 'background'):
            job = self._feed_extension_source_job()
            if change == 'name':
                job['antenna']['geometry']['operations'][0]['name'] = 'unknown_substrate'
            elif change == 'upper_point':
                job['antenna']['geometry']['operations'][1]['points'][2][1] = 'Gy+H1+1'
            elif change == 'port_y':
                job['antenna']['geometry']['ports'][0]['y'] = [1, 1]
            elif change == 'solver':
                job['mesh']['solver_kind'] = 'td'
            else:
                del job['antenna']['geometry']['background']
            before = copy.deepcopy(job)
            with self.subTest(change=change), self.assertRaises(ValueError):
                _extend_cpw_feed(job, 20)
            self.assertEqual(job, before)

    def test_feed_fixture_cli_rejects_invalid_dependencies_before_source_read(self):
        from scripts.diagnose_cpw_port import main
        from io import StringIO
        for options in (['--feed-extension-mm', '20'],
                        ['--feed-extension-mm', '20', '--solver-kind', 'fd-tet', '--feed-boundary'],
                        ['--feed-extension-mm', 'nan', '--solver-kind', 'fd-tet', '--feed-boundary', '--air-clearance-mm', '24.177'],
                        ['--build-only', '--full']):
            with self.subTest(options=options), patch('sys.argv', [
                    'diagnose_cpw_port.py', '--job', 'missing-source-job.json',
                    '--output', 'must-not-create-output', *options]), patch('sys.stderr', StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    main()
                self.assertEqual(stopped.exception.code, 2)

    def test_frequency_solver_configuration_and_adaptation_band_are_explicit(self):
        frequency = {'start_ghz': 2., 'stop_ghz': 12., 'export_points': 1001}
        history = _frequency_solver_history({'mesh_adaptation': True}, frequency)
        self.assertIn('.NormingImpedance 50', history)
        self.assertIn('.AutoNormImpedance True', history)
        self.assertIn('.SetNumberOfResultDataSamples 1001', history)
        settings = {'max_passes': 10, 'max_delta_s': .0003, 'band_ghz': [3.1, 10.6]}
        self.assertIn('HighFrequencyTet', _adaptation_history(settings, 'fd-tet', frequency))
        settings['band_ghz'] = [1., 12.]
        with self.assertRaisesRegex(ValueError, 'frequency range'):
            _adaptation_history(settings, 'fd-tet', frequency)

    def test_fd_port_discretization_is_optional_and_uses_correct_vba_objects(self):
        self.assertEqual(_fd_port_settings_history({}), '')
        history = _fd_port_settings_history({'solver_kind': 'fd-tet', 'fd_port_settings': {
            'propagation_constant_accuracy': .0001, 'propagation_constant_checks': 2,
            'match_3d_mesh': True}})
        self.assertIn('With FDSolver\n .SetPortMeshMatches3DMeshTet True\nEnd With', history)
        self.assertIn('With MeshAdaption3D\n .SetType "HighFrequencyTet"', history)
        self.assertIn('.EnablePortPropagationConstantAdaptation True', history)
        self.assertIn('.PropagationConstantAccuracy 0.0001', history)
        self.assertIn('.NumberOfPropConstChecks 2', history)
        self.assertNotIn('Solver.AccuracyAdaptivePortMeshing', history)
        for settings in ({}, {'unknown': 1}, {'propagation_constant_accuracy': float('nan')},
                         {'propagation_constant_accuracy': float('inf')},
                         {'propagation_constant_accuracy': True}, {'propagation_constant_accuracy': 0},
                         {'propagation_constant_accuracy': 1}, {'match_3d_mesh': 'True'},
                         {'propagation_constant_checks': 2},
                         {'propagation_constant_accuracy': .0001, 'propagation_constant_checks': 2.5}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                _fd_port_settings_history({'solver_kind': 'fd-tet', 'fd_port_settings': settings})
        with self.assertRaisesRegex(ValueError, 'fd-tet'):
            _fd_port_settings_history({'fd_port_settings': {'match_3d_mesh': True}})

    def test_fd_port_cli_rejects_invalid_options_before_source_read(self):
        from scripts.diagnose_cpw_port import main
        from io import StringIO
        for options in (['--fd-port-accuracy', 'nan', '--solver-kind', 'fd-tet'],
                        ['--fd-port-accuracy', '.0001'], ['--match-port-3d']):
            with self.subTest(options=options), patch('sys.argv', [
                    'diagnose_cpw_port.py', '--job', 'missing-source-job.json',
                    '--output', 'must-not-create-output', *options]), patch('sys.stderr', StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    main()
                self.assertEqual(stopped.exception.code, 2)

    def test_recipe_cannot_be_opened_as_an_experiment(self):
        with self.assertRaisesRegex(ValueError, "天线配方"):
            load_config("configs/antennas/paper_2024_antenna1_wideband_monopole.json")

    def test_workspace_bundle_keeps_config_recipe_and_outputs_together(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "external_workspace"
            config = load_config("configs/antenna1_smoke.json")
            target = save_workspace_bundle(config, destination)
            self.assertEqual(target, destination / "configs" / "active_experiment.json")
            loaded = load_config(target)
            self.assertEqual(variable_names(loaded), ["Rx", "Ry", "Gx", "Gy"])
            layout = workspace_layout(loaded)
            for name in ("configs", "recipes", "campaign", "cst_jobs", "datasets", "calibration", "predictions", "validation", "optimization", "packages", "training", "logs"):
                self.assertTrue(layout[name].is_dir(), name)
            experiment = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(
                experiment["antenna"]["recipe"],
                "antennas/paper_2024_antenna1_wideband_monopole.json",
            )
            recipe = json.loads(
                (destination / "configs" / "antennas" / "paper_2024_antenna1_wideband_monopole.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("project", recipe)
            self.assertEqual(recipe["source"]["figure"], "Fig. 2")

    def test_legacy_paper_recipe_is_rejected_before_cst_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "legacy_workspace"
            config = load_config("configs/antenna1_smoke.json")
            target = save_workspace_bundle(config, destination)
            recipe_path = (
                destination
                / "configs"
                / "antennas"
                / "paper_2024_antenna1_wideband_monopole.json"
            )
            recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
            recipe.pop("physics_revision")
            recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "旧物理配方"):
                load_config(target)

    def test_campaign_columns_follow_custom_variable_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            path = config_dir / "custom.json"
            path.write_text(
                json.dumps(
                    {
                        "project": {"workspace": "runs/custom"},
                        "antenna": {
                            "variables": {
                                "radius": {"bounds": [8, 15], "unit": "mm"},
                                "gap": {"bounds": [0.2, 1.2], "unit": "mm"},
                                "stub": {"bounds": [2, 8], "unit": "mm"},
                            },
                            "geometry": {
                                "operations": [
                                    {
                                        "op": "brick",
                                        "name": "body",
                                        "x": ["-radius", "radius"],
                                        "y": ["-radius", "radius"],
                                        "z": [0, 1],
                                    }
                                ]
                            },
                        },
                        "sampling": {"lf_designs": 2, "hf_designs": 1, "test_designs": 1},
                    }
                ),
                encoding="utf-8",
            )
            config = load_config(path)
            manifest = build_campaign(config)
            for name in ("radius", "gap", "stub"):
                self.assertIn(name, manifest.columns)

    def test_parameter_selection_changes_model_inputs(self):
        config = load_config("configs/antenna1_paper.json")
        catalog = parameter_catalog(config)
        selections = {
            name: {
                "selected": name in {"Rx", "Ry", "g"},
                "value": spec["value"],
                "bounds": (
                    spec.get("bounds")
                    if name != "g"
                    else [0.2, 0.5]
                ),
            }
            for name, spec in catalog.items()
        }
        apply_parameter_selection(config, selections)
        self.assertEqual(variable_names(config), ["Rx", "Ry", "g"])
        self.assertNotIn("g", config["antenna"]["fixed"])

    def test_port_air_margin_is_a_fixed_numerical_setting(self):
        config = load_config('configs/antenna1_paper.json')
        self.assertEqual(parameter_catalog(config)['port_air_margin_factor']['role'], 'numerical')
        with self.assertRaisesRegex(ValueError, '数值设置'):
            apply_parameter_selection(config, {'port_air_margin_factor': {'selected': True, 'value': 4., 'bounds': [3., 5.]}})


class TestModelApprovalGate(unittest.TestCase):
    def test_approval_is_required_and_invalidated_by_antenna_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            path = config_dir / "test.json"
            path.write_text(
                json.dumps({"project": {"workspace": "runs/gate"}}), encoding="utf-8"
            )
            config = load_config(path)
            controller = CampaignController(config)
            with self.assertRaises(RuntimeError):
                controller.require_model_approval()
            task = controller._preview_task()
            preview = controller.layout["cst_jobs"] / task["task_id"]
            preview.mkdir(parents=True)
            (preview / "model.cst").write_bytes(b"test")
            (preview / "status.json").write_text(
                json.dumps({"status": "built"}), encoding="utf-8"
            )
            controller.approve_preview()
            controller.require_model_approval()
            config["antenna"]["fixed"]["g"] = 0.35
            self.assertFalse(controller.approval_status()["approved"])


class TestFidelityCalibration(unittest.TestCase):
    def test_paper_calibration_uses_known_reference_design(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config("configs/antenna1_smoke.json")
            config["project"]["workspace"] = directory
            controller = CampaignController(config)
            tasks = controller._calibration_tasks()
            expected = {"Rx": 7.31, "Ry": 9.90, "Gx": 10.56, "Gy": 6.39}
            for task in tasks:
                self.assertEqual({name: task[name] for name in expected}, expected)

    def test_paired_curves_report_mesh_time_correlation_and_passivity(self):
        frequencies = [2.0, 3.0, 4.0, 5.0]
        lf = pd.DataFrame(
            {
                "frequency": frequencies,
                "ReS11": [-0.8, -0.3, 0.2, 0.6],
                "ImS11": [0.1, 0.4, 0.2, -0.2],
            }
        )
        hf = pd.DataFrame(
            {
                "frequency": frequencies,
                "ReS11": [-0.78, -0.28, 0.21, 0.58],
                "ImS11": [0.11, 0.38, 0.19, -0.18],
            }
        )
        report, paired = evaluate_fidelity_pair(
            lf,
            hf,
            {"mesh_cells": 50000, "solver_seconds": 10},
            {"mesh_cells": 150000, "solver_seconds": 18},
            DEFAULT_CONFIG["calibration"],
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(paired), 4)
        self.assertAlmostEqual(report["metrics"]["mesh_ratio_hf_over_lf"], 3.0)
        self.assertAlmostEqual(report["metrics"]["time_ratio_hf_over_lf"], 1.8)
        self.assertLessEqual(report["metrics"]["min_s11_db_hf"], -10.0)

    def test_flat_passive_curve_fails_resonance_gate(self):
        frequencies = [2.0, 3.0, 4.0, 5.0]
        lf = pd.DataFrame({"frequency": frequencies, "ReS11": [0.92, 0.90, 0.88, 0.86], "ImS11": [0.03, 0.02, 0.01, 0.0]})
        hf = pd.DataFrame({"frequency": frequencies, "ReS11": [0.90, 0.88, 0.86, 0.84], "ImS11": [0.03, 0.02, 0.01, 0.0]})
        report, _ = evaluate_fidelity_pair(
            lf,
            hf,
            {"mesh_cells": 50000, "solver_seconds": 10},
            {"mesh_cells": 150000, "solver_seconds": 18},
            DEFAULT_CONFIG["calibration"],
        )
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["hf_resonance"])

    def test_explicit_cst_mesh_settings_separate_lf_and_hf(self):
        lf = _mesh_history(DEFAULT_CONFIG["fidelity"]["lf"])
        hf = _mesh_history(DEFAULT_CONFIG["fidelity"]["hf"])
        self.assertIn('With MeshSettings', lf)
        self.assertIn('.Set "StepsPerWaveNear", "14"', lf)
        self.assertIn('.Set "StepsPerBoxNear", "12"', lf)
        self.assertIn('.Set "StepsPerWaveNear", "25"', hf)
        self.assertIn('.Set "StepsPerBoxNear", "20"', hf)

    def test_large_campaign_requires_current_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            path = config_dir / "test.json"
            path.write_text(
                json.dumps(
                    {
                        "project": {"workspace": "runs/calibration_gate"},
                        "sampling": {"lf_designs": 4, "hf_designs": 2, "test_designs": 1},
                    }
                ),
                encoding="utf-8",
            )
            controller = CampaignController(load_config(path))
            with self.assertRaisesRegex(RuntimeError, "保真度校准"):
                controller.require_fidelity_calibration()


class TestPaperInputShape(unittest.TestCase):
    def test_model_accepts_four_geometry_variables_and_frequency(self):
        model = MFSNN(input_dim=len(INPUT_COLUMNS))
        self.assertEqual(tuple(model(torch.zeros(5, 5)).shape), (5, 2))


class TestWSLModelPrediction(unittest.TestCase):
    def test_model_metadata_and_parameter_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model = MFSNN(input_dim=5)
            antenna = DEFAULT_CONFIG["antenna"]
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "input_scaler": {"mean": [0] * 5, "scale": [1] * 5},
                "hf_target_scaler": {"mean": [0, 0], "scale": [1, 1]},
                "input_columns": ["Rx", "Ry", "Gx", "Gy", "frequency"],
                "target_columns": ["ReS11", "ImS11"],
                "lf_hidden": [64, 64, 32],
                "hf_hidden": [64, 32],
                "frequency": DEFAULT_CONFIG["frequency"],
                "antenna": antenna,
            }
            torch.save(checkpoint, path)
            metadata = inspect_model_checkpoint(path)
            self.assertEqual(metadata["design_columns"], ["Rx", "Ry", "Gx", "Gy"])
            values = validate_model_parameters(
                metadata, {"Rx": 10, "Ry": 10, "Gx": 8, "Gy": 8}
            )
            self.assertEqual(values["Rx"], 10.0)
            with self.assertRaisesRegex(ValueError, "禁止外推"):
                validate_model_parameters(
                    metadata, {"Rx": 16, "Ry": 10, "Gx": 8, "Gy": 8}
                )

    def test_prediction_and_cst_curves_are_aligned_and_scored(self):
        prediction = pd.DataFrame(
            {
                "frequency": [2.0, 3.0, 4.0],
                "PredReS11": [-0.5, -0.3, -0.1],
                "PredImS11": [0.2, 0.1, 0.0],
            }
        )
        cst = pd.DataFrame(
            {
                "frequency": [2.0, 2.5, 3.0, 3.5, 4.0],
                "ReS11": [-0.5, -0.4, -0.3, -0.2, -0.1],
                "ImS11": [0.2, 0.15, 0.1, 0.05, 0.0],
            }
        )
        combined, metrics = compare_prediction_to_cst(prediction, cst)
        self.assertEqual(len(combined), 3)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["mae"], 0.0)

    def test_wsl_unc_model_path_is_converted(self):
        value = unc_model_path_to_linux(
            r"\\wsl.localhost\CentOS8\home\pota\model.pt", "CentOS8"
        )
        self.assertEqual(value, "/home/pota/model.pt")

    def test_wsl_python_path_can_be_configured_independently(self):
        predictor = WSLModelPredictor(
            "CentOS8",
            "/home/pota/project",
            "/home/pota/model.pt",
            "/opt/venv/bin/python",
        )
        self.assertEqual(predictor.python_path, "/opt/venv/bin/python")
        self.assertEqual(predictor.launcher_path, "/home/pota/project/linux_train.py")


if __name__ == "__main__":
    unittest.main()
