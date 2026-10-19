"""Real main-flow accuracy gate, using labelled files and mocked solvers only."""
import copy
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from shared.config import DEFAULT_CONFIG, initialize_workspace, load_config
from scripts.run_verified_cpw_workflow import main, protocol_fingerprint


class SurrogateAccuracyGateGuards(unittest.TestCase):
    def run_fixture(self, accuracy_passed, allow_override=False):
        """Exercise orchestration; none of these files represent EM evidence."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        config = copy.deepcopy(DEFAULT_CONFIG)
        config['project']['workspace'] = str(root / 'experiment')
        config['execution_plan'] = {'frontend_mode': 'full_bounds_baseline'}
        config['paper_domain_required'] = False
        config['experiment_readiness'] = {'approved_for_formal_sampling': True}
        config['fidelity']['hf']['validation'] = {'max_delta_s': .001, 'consecutive': 2}
        first = dict(Rx=7., Ry=7., Gx=8., Gy=6.)
        second = dict(Rx=8., Ry=8., Gx=9., Gy=7.)
        for name, value in list(config['antenna']['fixed'].items()):
            if name != 'port_air_margin_factor':
                config['antenna']['variables'][name] = {'bounds': [.8 * value, 1.2 * value]}
                del config['antenna']['fixed'][name]
                first[name] = second[name] = value
        config['protected_designs'] = [first, second]
        config['optimization_plan'] = {
            'candidate_hf_budget': 1, 'random_seeds': [42],
            'population_size': 4, 'iterations': 2, 'evaluation_points': 11,
            'start_ghz': 3.1, 'stop_ghz': 10.6, 'target_s11_db': -10.,
            'target_is_reference': False, 'mode': 'minimize_maximum_s11',
        }
        config_path = root / 'config.json'
        config_path.write_text(json.dumps(config), encoding='utf-8')
        config = load_config(config_path)
        evidence = root / 'protocol.json'
        evidence.write_text(json.dumps({'approved': True,
            'protocol_fingerprint': protocol_fingerprint(config)}), encoding='utf-8')
        layout = initialize_workspace(config)
        accuracy = {'passed': accuracy_passed, 'fixture_only': True,
            'max_absolute_worst_db_error': .1 if accuracy_passed else 5.,
            'max_complex_rmse': .01 if accuracy_passed else .2,
            'acceptance': {'max_absolute_worst_db_error': 1., 'max_complex_rmse': .05}}
        (layout['training'] / 'independent_design_accuracy.json').write_text(
            json.dumps(accuracy), encoding='utf-8')
        (layout['training'] / 'mfsnn_model.pt').write_bytes(b'fixture only; no model trained')
        (layout['training'] / 'test_predictions.csv').write_text('fixture only', encoding='utf-8')
        anchors = [dict(task_id=f'fixture_anchor_{index}', design_id=f'anchor_{index}',
                        fidelity='hf', split='protected_anchor', **parameters)
                   for index, parameters in enumerate((first, second))]
        formal = dict(task_id='fixture_formal', design_id='formal', fidelity='hf',
                      split='train', status='completed', **{**first, 'Rx': 9.})
        candidate_parameters = {**first, 'Rx': 7.5}
        candidate = dict(task_id='fixture_candidate', design_id='candidate',
                         fidelity='hf', split='pso_candidate', **candidate_parameters)
        frequency = np.linspace(3.1, 10.6, 11)
        for task, amplitude in ((anchors[0], .25), (anchors[1], .3),
                                (formal, .4), (candidate, .2)):
            folder = layout['cst_jobs'] / task['task_id']
            folder.mkdir()
            (folder / 'model.cst').write_text('LABELLED FIXTURE; NOT A CST PROJECT', encoding='utf-8')
            pd.DataFrame({'frequency': frequency, 'ReS11': amplitude,
                          'ImS11': np.zeros_like(frequency)}).to_csv(folder / 's11.csv', index=False)
        pd.DataFrame([formal]).to_csv(layout['campaign'] / 'manifest.csv', index=False)
        campaign = MagicMock()
        campaign.approval_status.return_value = {'approved': True}
        campaign.calibrate_fidelity.return_value = {'passed': True}
        campaign.run.return_value = pd.DataFrame([formal])
        campaign.validate_prediction.side_effect = AssertionError('No real solver may run in a gate test')

        def reused_anchor(_config, parameters):
            return next(task for task in anchors
                        if all(task[name] == value for name, value in parameters.items()))

        surrogate = MagicMock()
        surrogate.predict_s11.side_effect = lambda _parameters, f: {
            're_s11': np.full(len(f), .2), 'im_s11': np.zeros(len(f)),
            's11_db': np.full(len(f), 20 * np.log10(.2))}
        optimizer = MagicMock()
        optimizer.output_dir = root / 'mock_optimization'
        optimizer.output_dir.mkdir()
        optimizer.run.return_value = SimpleNamespace(top_candidates=[
            SimpleNamespace(fitness=-14., parameters=candidate_parameters)])
        optimizer.verify_best.return_value = {'cst_task_id': candidate['task_id']}
        arguments = ['workflow', '--config', str(config_path), '--protocol-evidence', str(evidence),
                     '--reuse-training-evidence', str(root / 'mocked_reuse_evidence.json')]
        if allow_override:
            arguments.append('--allow-unvalidated-surrogate')
        with ExitStack() as stack:
            stack.enter_context(patch('sys.argv', arguments))
            stack.enter_context(patch('scripts.run_verified_cpw_workflow.CampaignController', return_value=campaign))
            stack.enter_context(patch('scripts.run_verified_cpw_workflow.calibration_observation_tasks',
                                      return_value=[anchors[0]]))
            stack.enter_context(patch('scripts.run_verified_cpw_workflow.protected_hf_source',
                                      side_effect=reused_anchor))
            stack.enter_context(patch('scripts.run_verified_cpw_workflow.completed_job_status',
                                      return_value={'status': 'completed', 'fixture_only': True}))
            reuse = stack.enter_context(patch('scripts.run_verified_cpw_workflow.verify_training_reuse',
                                              return_value={'verified': True, 'fixture_only': True}))
            stack.enter_context(patch('optimization.mfsnn_surrogate.MFSNNSurrogate', return_value=surrogate))
            optimizer_class = stack.enter_context(patch('optimization.controller.OptimizationController',
                                                        return_value=optimizer))
            solver = stack.enter_context(patch('scripts.run_verified_cpw_workflow.subprocess.run',
                                                side_effect=AssertionError('No training or subprocess allowed')))
            stack.enter_context(redirect_stdout(io.StringIO()))
            result = main()
        solver.assert_not_called()
        campaign.validate_prediction.assert_not_called()
        self.assertEqual(reuse.call_count, 2)
        state = json.loads((layout['root'] / 'workflow_state.json').read_text(encoding='utf-8'))
        best = json.loads((layout['root'] / 'current_best_real_hf.json').read_text(encoding='utf-8'))
        deliver = Path(state['deliverables'])
        gate = json.loads((deliver / 'surrogate_validation_gate.json').read_text(encoding='utf-8'))
        saved = json.loads((deliver / 'best_complete_parameters.json').read_text(encoding='utf-8'))
        self.assertEqual(best, saved)
        self.assertEqual(len(best['parameters']), 15)
        self.assertEqual(len(best['complete_parameters']), 16)
        self.assertFalse(best['global_optimality_proven'])
        return SimpleNamespace(code=result, state=state, best=best, gate=gate,
            optimizer=optimizer, optimizer_class=optimizer_class, deliver=deliver)

    def test_failed_accuracy_preserves_best_real_hf_then_blocks_pso_by_default(self):
        result = self.run_fixture(False)
        self.assertEqual(result.code, 2)
        self.assertEqual(result.state['status'], 'needs_attention')
        self.assertEqual(result.state['stage'], 'blocked_before_pso_due_to_surrogate_accuracy')
        self.assertEqual(result.state['candidate_hf_attempts'], 0)
        self.assertEqual(result.state['pso_runs_started'], 0)
        self.assertFalse(result.state['reference_acceptance_passed'])
        self.assertFalse(result.state['reliable_surrogate_approved'])
        self.assertFalse(result.state['surrogate_validation_override_used'])
        result.optimizer_class.assert_not_called()
        result.optimizer.run.assert_not_called()
        result.optimizer.verify_best.assert_not_called()
        self.assertEqual(result.best['task_id'], 'fixture_anchor_0')
        self.assertAlmostEqual(result.best['worst_s11_db'], 20 * np.log10(.25))
        self.assertTrue(result.best['meets_target_on_evaluated_grid'])
        self.assertFalse(result.best['surrogate_validation']['passed'])
        self.assertFalse(result.gate['independent_accuracy_passed'])
        self.assertFalse(result.gate['override_used'])
        self.assertEqual(json.loads((result.deliver / 'candidate_hf_attempts.json').read_text()), [])

    def test_explicit_override_runs_research_but_never_approves_failed_surrogate(self):
        result = self.run_fixture(False, allow_override=True)
        self.assertEqual(result.code, 2)
        self.assertEqual(result.state['stage'], 'finished_finite_workflow')
        self.assertEqual(result.state['status'], 'needs_attention')
        result.optimizer.run.assert_called_once()
        result.optimizer.verify_best.assert_called_once_with(1)
        self.assertEqual(result.state['candidate_hf_attempts'], 1)
        self.assertTrue(result.state['surrogate_validation_override_used'])
        self.assertFalse(result.state['reliable_surrogate_approved'])
        self.assertFalse(result.state['reference_acceptance_passed'])
        self.assertTrue(result.state['meets_target_on_evaluated_grid'])
        self.assertFalse(result.best['reference_acceptance_passed'])
        self.assertTrue(result.best['surrogate_validation_override_used'])
        self.assertFalse(result.best['surrogate_validation']['passed'])
        self.assertTrue(result.gate['research_only'])
        self.assertTrue(result.gate['override_used'])
        self.assertFalse(result.gate['reliable_surrogate_approved'])

    def test_accurate_surrogate_keeps_the_ordinary_success_route(self):
        result = self.run_fixture(True)
        self.assertEqual(result.code, 0)
        self.assertEqual(result.state['stage'], 'finished_finite_workflow')
        self.assertEqual(result.state['status'], 'completed')
        result.optimizer.run.assert_called_once()
        result.optimizer.verify_best.assert_called_once_with(1)
        self.assertTrue(result.state['reference_acceptance_passed'])
        self.assertTrue(result.state['reliable_surrogate_approved'])
        self.assertFalse(result.state['surrogate_validation_override_used'])
        self.assertTrue(result.gate['independent_accuracy_passed'])
        self.assertFalse(result.gate['research_only'])

    def test_unused_override_does_not_downgrade_an_accurate_surrogate(self):
        result = self.run_fixture(True, allow_override=True)
        self.assertEqual(result.code, 0)
        self.assertTrue(result.gate['override_requested'])
        self.assertFalse(result.gate['override_used'])
        self.assertFalse(result.state['surrogate_validation_override_used'])
        self.assertTrue(result.state['reliable_surrogate_approved'])


if __name__ == '__main__':
    unittest.main()
