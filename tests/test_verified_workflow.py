"""Guards for the finite controller entry point, without starting CST."""
import copy
import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from shared.config import DEFAULT_CONFIG
from scripts.run_verified_cpw_workflow import (main, protocol_fingerprint, target_settings,
                                             frontend_mode, verification_profile)
from sensitivity.cst_screening import build_screening_config


class VerifiedWorkflowGuards(unittest.TestCase):
    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_finite_driver_routes_labelled_fixture_through_real_training_and_saves_all_outputs(self):
        # This intentionally undertrained fixture exercises the explicit
        # research route; production defaults must stop before PSO.
        self._run_labelled_fixture(allow_unvalidated_surrogate=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_failed_candidate_preserves_best_and_counts_against_attempt_budget(self):
        self._run_labelled_fixture(failed_candidates={1}, accurate_test_fixture=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_all_failed_candidates_keep_valid_observations_and_finish_needs_attention(self):
        self._run_labelled_fixture(failed_candidates={1, 2}, accurate_test_fixture=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_completed_candidate_with_unapproved_mesh_cannot_enter_real_hf_ranking(self):
        self._run_labelled_fixture(unapproved_candidates={1}, accurate_test_fixture=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_same_whole_band_curve_passes_minus10_requirement_but_fails_minus15(self):
        # The fixture's complete band is near -12 dB. Its acceptance must change
        # with the configured requirement; PSO still uses the same minimax mode.
        for target_db, expected_met in ((-10., True), (-15., False)):
            with self.subTest(target_db=target_db):
                self._run_labelled_fixture(accurate_test_fixture=True, amplitude_floor=.25,
                    target_db=target_db, expected_target_met=expected_met,
                    expected_completed=expected_met)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_legacy_minus15_reference_does_not_become_a_hard_requirement(self):
        self._run_labelled_fixture(accurate_test_fixture=True, amplitude_floor=.25,
            target_db=-15., target_is_reference=True, expected_target_met=False,
            expected_completed=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_full_bounds_baseline_uses_fifteen_physical_variables_without_fgsa_and_keeps_pending_certification(self):
        self._run_labelled_fixture(accurate_test_fixture=True, amplitude_floor=.25,
            target_db=-10., expected_target_met=True, frontend='full_bounds_baseline',
            exploratory=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows CST orchestration entry point')
    def test_quick_sampling_labels_cannot_displace_converged_winner_in_separate_workspace(self):
        self._run_labelled_fixture(accurate_test_fixture=True, amplitude_floor=.25,
            target_db=-10., expected_target_met=True, frontend='full_bounds_baseline',
            exploratory=True, separate_verification=True)

    def _run_labelled_fixture(self, failed_candidates=None, unapproved_candidates=None, accurate_test_fixture=False,
                             target_db=-15., target_is_reference=False, amplitude_floor=.15,
                             expected_target_met=None, expected_completed=False, frontend=None, exploratory=False,
                             separate_verification=False, allow_unvalidated_surrogate=False):
        # This is an orchestration fixture, never real CST/antenna evidence.
        import torch
        from shared.config import load_config
        from linux_mfsnn_trainer.pipeline import train_campaign
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        print('ANALYTIC ORCHESTRATION FIXTURE ONLY: NO REAL CST OR ANTENNA RESULT')
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = copy.deepcopy(DEFAULT_CONFIG)
                config['project']['workspace'] = str(root/'experiment')
                config['frequency'].update(start_ghz=3.1, stop_ghz=10.6, export_points=21, training_points=21)
                config['sampling'].update(lf_designs=12, hf_designs=8, test_designs=5)
                config['fidelity']['hf']['validation'] = {'max_delta_s': .001, 'band_ghz': [3.1, 10.6]}
                config['training'].update(lf_epochs=3, hf_epochs=3, lf_hidden=[8], hf_hidden=[8])
                config['experiment_readiness'] = {'approved_for_formal_sampling': True}
                config['paper_domain_required'] = True
                config['paper_domain'] = {'fgsa_samples': 8, 'prescreen_samples': 8, 'response_points': 21}
                config['protected_designs'] = [dict(Rx=7., Ry=7., Gx=8., Gy=6.), dict(Rx=8., Ry=8., Gx=9., Gy=7.)]
                if frontend:
                    config['execution_plan'] = {'frontend_mode': frontend}
                if frontend == 'full_bounds_baseline':
                    config['paper_domain_required'] = False
                    # Exercise the actual 15-variable shape: the old numerical
                    # port factor stays fixed, and the other fixed physical
                    # settings become bounded dimensions for feasible LHS.
                    for name, value in list(config['antenna']['fixed'].items()):
                        if name != 'port_air_margin_factor':
                            config['antenna']['variables'][name] = {'bounds': [.8*value, 1.2*value]}
                            del config['antenna']['fixed'][name]
                            for anchor in config['protected_designs']:
                                anchor[name] = value
                    self.assertEqual(len(config['antenna']['variables']), 15)
                    config['calibration']['reference_design'] = copy.deepcopy(config['protected_designs'][1])
                config['optimization_plan'] = {'random_seeds': [42, 17], 'population_size': 4, 'iterations': 2,
                    'evaluation_points': 21, 'start_ghz': 3.1, 'stop_ghz': 10.6, 'target_s11_db': target_db,
                    'target_is_reference': target_is_reference,
                    'mode': 'minimize_maximum_s11', 'candidate_hf_budget': 2}
                strict_config = None
                if separate_verification:
                    strict_config = copy.deepcopy(config)
                    strict_config['project']['workspace'] = str(root/'verification')
                    strict_config['fidelity']['hf']['mesh_adaptation'] = True
                    strict_path = root/'strict_config.json'
                    config['execution_plan']['verification_config_path'] = str(strict_path)
                    config['fidelity']['hf'].pop('validation')
                    config['fidelity']['hf']['adaptation_settings'] = {'broadband_check': False}
                    config['fidelity']['hf']['sampling_validation'] = {'mode': 'single_broadband_sweep'}
                config_file = root/'config.json'
                config_file.write_text(json.dumps(config))
                evidence = root/'evidence.json'
                approval = {'approved': True, 'protocol_fingerprint': protocol_fingerprint(config)}
                if exploratory:
                    approval.update(scope='fixed_reference_exploratory', strict_port_gate_passed=False,
                        strict_port_gate={'passed': False, 'fixture_only': True})
                evidence.write_text(json.dumps(approval))
                failed_candidates = failed_candidates or set()
                unapproved_candidates = unapproved_candidates or set()
                invalid_candidates = failed_candidates | unapproved_candidates
                candidate_calls = []
                anchor_calls = []
                first_best = None
                def fake_cst(controller, task, build_only=False):
                    nonlocal first_best
                    folder = controller.layout['cst_jobs']/task['task_id']
                    folder.mkdir(exist_ok=True)
                    (folder/'model.cst').write_text('LABELLED FIXTURE, NOT A REAL CST PROJECT')
                    (folder/'job.json').write_text(json.dumps(controller._job(task)))
                    (folder/'evidence.json').write_text('LABELLED FIXTURE, NOT EM EVIDENCE')
                    f = np.linspace(3.1, 10.6, 21)
                    amplitude = amplitude_floor+.05*((task['Rx']-8.)/10.)**2
                    if separate_verification and task['task_id'] == 'previous_strict_fixture':
                        amplitude = amplitude_floor-.05
                    if separate_verification and not controller.config['fidelity']['hf'].get('validation'):
                        # Deliberately overoptimistic quick labels: these may
                        # select a PSO baseline but must never become the winner.
                        amplitude = .03+.005*((task['Rx']-8.)/10.)**2
                    pd.DataFrame({'design_id': task['design_id'], 'fidelity': task['fidelity'],
                                  **{name: task[name] for name in controller.config['antenna']['variables']},
                                  'frequency': f, 'ReS11': amplitude*np.cos(f),
                                  'ImS11': amplitude*np.sin(f)}).to_csv(folder/'s11.csv', index=False)
                    status = {'status': 'built' if build_only else 'completed',
                        'mesh_cells': 6000 if task['fidelity']=='hf' else 1000,
                        'solver_seconds': 6. if task['fidelity']=='hf' else 1.,
                        'project_path': str(folder/'model.cst'),
                        'electromagnetic_validation': {'approved': True, 'report_path': str(folder/'evidence.json')}}
                    if controller.config['fidelity'][task['fidelity']].get('sampling_validation'):
                        status['sampling_validation'] = {'approved': True,
                            'report_path': str(folder/'evidence.json')}
                    progress = root/'experiment/current_best_real_hf.json'
                    if task['split'] == 'prediction_validation' and not progress.is_file():
                        self.assertEqual(frontend, 'full_bounds_baseline')
                        anchor_calls.append(dict(task))
                    elif task['split'] == 'prediction_validation':
                        candidate_calls.append(dict(task))
                        # The actual-observation baseline must be reviewable
                        # before any candidate solver can fail.
                        self.assertTrue(progress.is_file())
                        current = json.loads(progress.read_text())
                        self.assertIn('complete_parameters', current)
                        self.assertFalse(current['global_optimality_proven'])
                        if first_best is None:
                            first_best = current
                        if len(candidate_calls) in invalid_candidates:
                            status.update(status='failed' if len(candidate_calls) in failed_candidates else 'completed',
                                error='LABELLED FIXTURE: native HF did not converge',
                                electromagnetic_validation={'approved': False, 'report_path': str(folder/'evidence.json')})
                            (folder/'solver_failure.log').write_text('LABELLED FIXTURE FAILURE; preserve this evidence')
                            # Deliberately attractive residual CSV must not enter
                            # the valid-HF ranking after a failed calculation.
                            frame = pd.read_csv(folder/'s11.csv')
                            frame['ReS11'], frame['ImS11'] = .00001, 0.
                            frame.to_csv(folder/'s11.csv', index=False)
                    (folder/'status.json').write_text(json.dumps(status))
                    return status
                if separate_verification:
                    from windows_cst_runner.controller import CampaignController
                    strict_controller = CampaignController(strict_config, log_callback=lambda _: None)
                    fake_cst(strict_controller, strict_controller._preview_task(), build_only=True)
                    strict_controller.approve_preview()
                    strict_sources = []
                    for index, parameters in enumerate(config['protected_designs']):
                        task = {'task_id': f'protected_strict_fixture_{index}',
                            'design_id': f'anchor_fixture_{index}', 'fidelity': 'hf',
                            'split': 'protected_source_fixture', **parameters}
                        fake_cst(strict_controller, task)
                        strict_sources.append({'task_id': task['task_id'], 'parameters': parameters})
                    strict_config['protected_hf_sources'] = strict_sources
                    previous_parameters = {**config['protected_designs'][0], 'Rx': 8.5}
                    previous_task = {'task_id': 'previous_strict_fixture',
                        'design_id': 'previous_strict_fixture', 'fidelity': 'hf',
                        'split': 'previous_strict_sampling_fixture', **previous_parameters}
                    fake_cst(strict_controller, previous_task)
                    strict_config['completed_hf_observations'] = [{'task_id': previous_task['task_id'],
                        'parameters': previous_parameters, 'source_split': 'previous_strict_sampling'}]
                    strict_path.write_text(json.dumps(strict_config))
                def local_training(command, **kwargs):
                    training = load_config(root/'experiment/configs/active_experiment.json')
                    train_campaign(training)
                    if accurate_test_fixture:
                        # Isolate failure handling from the deliberately short
                        # fixture training's independent accuracy result.
                        path = root/'experiment/training/outputs/test_predictions.csv'
                        predictions = pd.read_csv(path)
                        predictions['PredReS11'] = predictions['ReS11']
                        predictions['PredImS11'] = predictions['ImS11']
                        predictions.to_csv(path, index=False)
                    return SimpleNamespace(returncode=0)
                from scripts.run_verified_cpw_workflow import PaperDomainController
                arguments = ['workflow', '--config', str(config_file), '--protocol-evidence', str(evidence)]
                if allow_unvalidated_surrogate:
                    arguments.append('--allow-unvalidated-surrogate')
                with patch('sys.argv', arguments), \
                        patch('windows_cst_runner.controller.CampaignController.doctor'), \
                        patch('windows_cst_runner.controller.CampaignController._run_one', autospec=True, side_effect=fake_cst), \
                        patch('scripts.run_verified_cpw_workflow.PaperDomainController', wraps=PaperDomainController) as paper_frontend, \
                        patch('scripts.run_verified_cpw_workflow.subprocess.run', side_effect=local_training):
                    return_code = main()
                if frontend == 'full_bounds_baseline':
                    paper_frontend.assert_not_called()
                    self.assertEqual(len(anchor_calls), 0 if separate_verification else 1)
                    for actual, expected in zip(anchor_calls, config['protected_designs'][:1]):
                        self.assertEqual({name: actual[name] for name in expected}, expected)
                    anchors = pd.read_csv(root/'experiment/data/campaign/protected_anchors_manifest.csv')
                    calibration = json.loads((root/'experiment/data/calibration/fidelity_calibration.json').read_text())
                    if separate_verification:
                        self.assertEqual(anchors.task_id.tolist(), [item['task_id'] for item in strict_sources])
                        self.assertTrue(anchors.reused_from_protected_hf_sources.all())
                    else:
                        self.assertEqual(anchors.iloc[1]['task_id'], calibration['hf_task_id'])
                        self.assertTrue(anchors.iloc[1]['reused_from_calibration'])
                    campaign_metadata = json.loads((root/'experiment/data/campaign/campaign.json').read_text())
                    self.assertEqual(campaign_metadata['sampling_method'], 'feasible_lhs')
                    self.assertIsNone(campaign_metadata['model_domain'])
                state = json.loads((root/'experiment/workflow_state.json').read_text())
                self.assertEqual(state['stage'], 'finished_finite_workflow')
                self.assertEqual(state['status'], 'completed' if expected_completed else 'needs_attention')
                self.assertEqual(return_code, 0 if expected_completed else 2)
                self.assertEqual(state['target_s11_db'], target_db)
                self.assertEqual(state['target_is_reference'], target_is_reference)
                self.assertEqual(state['target_band_ghz'], [3.1, 10.6])
                self.assertNotIn('met_minus15_reference', state)
                if expected_target_met is not None:
                    self.assertEqual(state['meets_target_on_evaluated_grid'], expected_target_met)
                if not expected_completed and accurate_test_fixture and not invalid_candidates and not exploratory:
                    self.assertIn('does not meet', state['reason'])
                self.assertEqual(state['reliable_surrogate_approved'], accurate_test_fixture)
                self.assertEqual(state['surrogate_validation_override_used'],
                                 allow_unvalidated_surrogate and not accurate_test_fixture)
                self.assertFalse(state['global_optimality_proven'])
                deliver = Path(state['deliverables'])
                self.assertTrue((deliver/'best_complete_parameters.json').is_file())
                self.assertTrue((deliver/'best_prediction_and_hf.csv').is_file())
                self.assertTrue((deliver/'mfsnn_model.pt').is_file())
                attempts = json.loads((deliver/'candidate_hf_attempts.json').read_text())
                self.assertEqual(len(attempts), 2)
                self.assertEqual(len(candidate_calls), 2)
                self.assertEqual(state['candidate_hf_attempts'], 2)
                self.assertEqual(state['candidate_hf_failures'], len(invalid_candidates))
                self.assertEqual(len(json.loads((deliver/'candidate_verifications.json').read_text())),
                                 2-len(invalid_candidates))
                observations = json.loads((deliver/'all_real_hf_observations.json').read_text())
                if not separate_verification:
                    self.assertTrue(any(row['source_split'] == 'calibration' for row in observations))
                if frontend == 'full_bounds_baseline':
                    self.assertEqual(sum(row['source_split'] == 'protected_anchor' for row in observations), 2)
                    self.assertEqual(sum(row['source_split'] == 'test' for row in observations),
                                     0 if separate_verification else 5)
                    self.assertEqual(sum(row['source_split'] == 'train' for row in observations),
                                     0 if separate_verification else 8)
                    test_ids = {row['design_id'] for row in pd.read_csv(root/'experiment/data/datasets/test_dataset.csv').to_dict('records')}
                    hf_ids = {row['design_id'] for row in pd.read_csv(root/'experiment/data/datasets/hf_dataset.csv').to_dict('records')}
                    self.assertFalse(test_ids.intersection(hf_ids))
                if exploratory:
                    self.assertTrue(state['reference_workflow_completed'])
                    self.assertTrue(state['reference_acceptance_passed'])
                    self.assertFalse(state['physical_certification'])
                    self.assertFalse(state['strict_port_gate_passed'])
                    self.assertTrue(state['multiscenario_validation_pending'])
                    self.assertIn('multi-scenario', state['reason'])
                    qualification = json.loads((deliver/'protocol_qualification.json').read_text())
                    self.assertEqual(qualification['protocol_evidence'], approval)
                observed_ids = {row['task_id'] for row in observations}
                for attempt_number in invalid_candidates:
                    task = candidate_calls[attempt_number-1]
                    self.assertNotIn(task['task_id'], observed_ids)
                    folder = root/'experiment/cst/jobs'/task['task_id']
                    self.assertEqual(json.loads((folder/'status.json').read_text())['status'],
                                     'failed' if attempt_number in failed_candidates else 'completed')
                    self.assertTrue((folder/'solver_failure.log').is_file())
                    attempt = attempts[attempt_number-1]
                    self.assertEqual(attempt['status'], 'failed')
                    self.assertIn('did not converge' if attempt_number in failed_candidates else 'mesh evidence',
                                  attempt['traceback'])
                    self.assertTrue((Path(attempt['archive'])/'attempt.json').is_file())
                latest = json.loads((root/'experiment/current_best_real_hf.json').read_text())
                self.assertEqual(latest, json.loads((deliver/'best_complete_parameters.json').read_text()))
                self.assertEqual(latest['target_db'], target_db)
                self.assertEqual(latest['target_s11_db'], target_db)
                self.assertEqual(latest['target_is_reference'], target_is_reference)
                self.assertEqual(latest['target_band_ghz'], [3.1, 10.6])
                self.assertEqual(latest['meets_target_on_evaluated_grid'], state['meets_target_on_evaluated_grid'])
                self.assertTrue(all(row['target_db'] == target_db for row in observations))
                self.assertEqual(latest['worst_s11_db'], min(row['worst_s11_db'] for row in observations))
                if separate_verification:
                    self.assertFalse(state['sampling_labels_converged'])
                    self.assertTrue(all(Path(row['project']).is_relative_to(root/'verification')
                                        for row in observations))
                    self.assertEqual(latest['numerical_settings']['hf'], strict_config['fidelity']['hf'])
                    self.assertTrue(Path(latest['project']).is_relative_to(root/'verification'))
                    sampling = json.loads((deliver/'sampling_hf_observations_unconverged.json').read_text())
                    self.assertFalse(sampling['converged_hf'])
                    self.assertTrue(sampling['used_for_pso_baseline_only'])
                    self.assertLess(min(row['worst_s11_db'] for row in sampling['observations']),
                                    latest['worst_s11_db']-10.)
                    strict_ids = {row['task_id'] for row in observations}
                    self.assertFalse(strict_ids.intersection(row['task_id'] for row in sampling['observations']))
                    for attempt in attempts:
                        self.assertEqual(Path(attempt['cst_jobs_root']), root/'verification/cst/jobs')
                    self.assertFalse(latest['surrogate_validation']['accuracy_against_converged_hf_proven'])
                    self.assertEqual(latest['task_id'], 'previous_strict_fixture')
                    self.assertEqual(latest['source_split'], 'previous_strict_sampling')
                if len(invalid_candidates) == 2:
                    self.assertEqual(latest['task_id'], first_best['task_id'])
                self.assertEqual(len(list((root/'experiment/results/optimization').glob('*/pso_history.csv'))), 2)
                from linux_mfsnn_trainer.pipeline import inspect_model_checkpoint
                from windows_cst_runner.wsl_predictor import validate_model_config
                metadata = inspect_model_checkpoint(deliver/'mfsnn_model.pt')
                restored = load_config(root/'experiment/configs/active_experiment.json')
                restored['antenna']['recipe'] = 'relocated_recipe.json'
                validate_model_config(metadata, restored)
                if separate_verification:
                    with self.assertRaises(ValueError):
                        validate_model_config(metadata, strict_config)
                if frontend == 'full_bounds_baseline':
                    restored['antenna']['variables']['epsilon_r']['bounds'][1] += .1
                else:
                    restored['antenna']['fixed']['epsilon_r'] += .1
                with self.assertRaises(ValueError):
                    validate_model_config(metadata, restored)
        finally:
            torch.set_num_threads(old_threads)

    def test_target_setting_requires_finite_numeric_threshold_and_boolean_reference(self):
        self.assertEqual(target_settings({'target_s11_db': -10}), (-10., False))
        self.assertEqual(target_settings({'target_s11_db': -15., 'target_is_reference': True}), (-15., True))
        for value in (True, '-10', float('nan'), float('inf')):
            with self.subTest(target=value), self.assertRaisesRegex(ValueError, 'finite number'):
                target_settings({'target_s11_db': value})
        with self.assertRaisesRegex(ValueError, 'boolean'):
            target_settings({'target_s11_db': -10., 'target_is_reference': 'false'})

    def test_separate_verification_profile_rejects_physical_mixing_or_missing_sweep_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fast = copy.deepcopy(DEFAULT_CONFIG)
            fast['project']['workspace'] = str(root/'sampling')
            fast['execution_plan'] = {'verification_config_path': str(root/'strict.json')}
            fast['fidelity']['hf'].pop('validation', None)
            fast['fidelity']['hf']['sampling_validation'] = {'mode': 'single_broadband_sweep'}
            fast['fidelity']['hf']['adaptation_settings'] = {'broadband_check': False}
            strict = copy.deepcopy(DEFAULT_CONFIG)
            strict['project']['workspace'] = str(root/'verification')
            strict['fidelity']['hf'].update(mesh_adaptation=True, validation={'max_delta_s': .001})
            def save(value):
                (root/'strict.json').write_text(json.dumps(value))
            save(strict)
            restored, separated = verification_profile(fast)
            self.assertTrue(separated)
            self.assertEqual(restored['fidelity']['hf']['validation'], strict['fidelity']['hf']['validation'])
            mutations = (
                lambda c: c['antenna']['fixed'].__setitem__('epsilon_r', 9.),
                lambda c: c['frequency'].__setitem__('export_points', 333),
                lambda c: c['antenna']['variables']['Rx']['bounds'].__setitem__(1, 16.),
                lambda c: c['project'].__setitem__('workspace', fast['project']['workspace']),
                lambda c: c['fidelity']['hf'].pop('validation'),
                lambda c: c['fidelity']['hf'].__setitem__('mesh_adaptation', False),
                lambda c: c['fidelity']['hf'].__setitem__('adaptation_settings', {'broadband_check': False}),
            )
            for mutate in mutations:
                changed = copy.deepcopy(strict)
                mutate(changed)
                save(changed)
                with self.subTest(mutation=mutate), self.assertRaises((ValueError, RuntimeError)):
                    verification_profile(fast)
            save(strict)
            for changes in ({'sampling_validation': {}}, {'adaptation_settings': {'broadband_check': True}},
                            {'validation': {'max_delta_s': .001}}):
                changed = copy.deepcopy(fast)
                changed['fidelity']['hf'].update(changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    verification_profile(changed)

    def test_frontend_mode_defaults_to_fgsa_and_rejects_unknown_or_implicit_baseline(self):
        self.assertEqual(frontend_mode({}), 'fgsa_pca')
        for value in (None, '', 'lhs', 'full_bounds'):
            with self.subTest(mode=value), self.assertRaisesRegex(ValueError, 'frontend_mode'):
                frontend_mode({'execution_plan': {'frontend_mode': value}})
        for value in (None, True, 0):
            config = {'execution_plan': {'frontend_mode': 'full_bounds_baseline'}}
            if value is not None:
                config['paper_domain_required'] = value
            with self.subTest(paper_domain_required=value), self.assertRaisesRegex(ValueError, 'explicitly false'):
                frontend_mode(config)
        with self.assertRaisesRegex(ValueError, 'affine model_domain'):
            frontend_mode({'execution_plan': {'frontend_mode': 'full_bounds_baseline'},
                'paper_domain_required': False, 'model_domain': {'old': 'domain'}})

    def test_protocol_identity_tracks_physics_and_numerics_not_catalog_labels(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        changed = copy.deepcopy(config)
        changed['antenna']['variables']['Rx']['description'] = 'display label'
        self.assertEqual(protocol_fingerprint(config), protocol_fingerprint(changed))
        changed['fidelity']['hf']['minimum_step_number'] += 1
        self.assertNotEqual(protocol_fingerprint(config), protocol_fingerprint(changed))
        changed = copy.deepcopy(config)
        changed['antenna']['geometry']['ports'][0]['on_boundary'] = True
        self.assertNotEqual(protocol_fingerprint(config), protocol_fingerprint(changed))
        bounds = {n: v['bounds'] for n,v in config['antenna']['variables'].items()}
        baseline = {n: sum(v)/2 for n,v in bounds.items()}
        canonical = build_screening_config(config, bounds, baseline)
        self.assertEqual(protocol_fingerprint(config), protocol_fingerprint(canonical))

    def test_unapproved_protocol_cannot_even_initialize_a_campaign(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/'config.json'
            config.write_text(json.dumps({'project': {'workspace': directory},
                'experiment_readiness': {'approved_for_formal_sampling': False}}))
            evidence = Path(directory)/'evidence.json'
            evidence.write_text(json.dumps({'approved': False}))
            with patch('sys.argv', ['workflow', '--config', str(config), '--protocol-evidence', str(evidence)]), \
                    patch('scripts.run_verified_cpw_workflow.initialize_workspace') as initialize, \
                    patch('scripts.run_verified_cpw_workflow.PaperDomainController') as controller:
                with self.assertRaisesRegex(RuntimeError, 'not approved'):
                    main()
                initialize.assert_not_called()
                controller.assert_not_called()

    def test_more_than_six_hf_attempts_is_rejected_before_work_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = copy.deepcopy(DEFAULT_CONFIG)
            config['experiment_readiness'] = {'approved_for_formal_sampling': True}
            config['fidelity']['hf']['validation'] = {'max_delta_s': .001}
            config['optimization_plan'] = {'candidate_hf_budget': 7}
            config_path = Path(directory)/'config.json'
            config_path.write_text(json.dumps(config))
            evidence = Path(directory)/'evidence.json'
            evidence.write_text(json.dumps({'approved': True, 'protocol_fingerprint': protocol_fingerprint(config)}))
            with patch('sys.argv', ['workflow', '--config', str(config_path), '--protocol-evidence', str(evidence)]), \
                    patch('scripts.run_verified_cpw_workflow.initialize_workspace') as initialize:
                with self.assertRaisesRegex(ValueError, '1 to 6 HF attempts'):
                    main()
                initialize.assert_not_called()


if __name__ == '__main__':
    unittest.main()
