"""One finite, resumable real campaign using the existing application APIs.

Requires a separately audited EM protocol. No synthetic responses or legacy
datasets are accepted. FGSA/PCA, CST, training and PSO implementations are reused.
"""
import argparse
import copy
import hashlib
import json
import numbers
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from shared.config import (load_config, variable_bounds, initialize_workspace, save_workspace_bundle,
                           antenna_content_fingerprint)
from shared.campaign import completed_job_status
from shared.constraints import design_validator
from shared.em_validation import response_metrics
from sensitivity.paper_controller import PaperDomainController, PaperDomainSettings
from windows_cst_runner.controller import CampaignController


def protocol_fingerprint(config):
    antenna = config['antenna']
    identity = {'antenna': {**{k: antenna[k] for k in ('name', 'physics_revision', 'fixed', 'geometry')},
                            'variables': variable_bounds(config)},
                'frequency': config['frequency'], 'fidelity': config['fidelity']}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def linux_path(path):
    path = Path(path).resolve()
    return '/mnt/'+path.drive[0].lower()+path.as_posix().split(':', 1)[1]


def target_settings(plan):
    target = plan['target_s11_db']
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not np.isfinite(target):
        raise ValueError('target_s11_db must be a finite number')
    reference = plan.get('target_is_reference', False)
    if not isinstance(reference, bool):
        raise ValueError('target_is_reference must be a boolean')
    return float(target), reference


def frontend_mode(config):
    execution = config.get('execution_plan', {})
    if not isinstance(execution, dict):
        raise ValueError('execution_plan must contain a valid frontend_mode')
    mode = execution.get('frontend_mode', 'fgsa_pca')
    if mode not in ('fgsa_pca', 'full_bounds_baseline'):
        raise ValueError('frontend_mode must be fgsa_pca or full_bounds_baseline')
    if mode == 'full_bounds_baseline':
        if config.get('paper_domain_required') is not False:
            raise ValueError('full_bounds_baseline requires paper_domain_required explicitly false')
        if config.get('model_domain'):
            raise ValueError('full_bounds_baseline cannot inherit an affine model_domain')
        bounds = variable_bounds(config)
        validator = design_validator(config)
        anchors = config.get('protected_designs', [])
        if len(anchors) < 2:
            raise ValueError('full_bounds_baseline requires both complete protected designs')
        for anchor in anchors:
            if set(anchor) != set(bounds) or not all(
                    np.isfinite(anchor[name]) and low <= anchor[name] <= high
                    for name, (low, high) in bounds.items()) or (validator and not validator(anchor)):
                raise ValueError('Protected designs must contain all physical variables within feasible bounds')
    return mode


def calibration_observation_tasks(campaign, report):
    """Keep the actual native job IDs when an unchanged fidelity is reused."""
    tasks = []
    for task in campaign._calibration_tasks():
        actual = {**task, 'task_id': report[f"{task['fidelity']}_task_id"]}
        if completed_job_status(campaign.config, actual) is None:
            raise RuntimeError('Calibration report references a missing or mismatched native job')
        tasks.append(actual)
    return tasks


def verification_profile(config):
    """Keep quick training labels separate from converged candidate observations."""
    filename = config.get('execution_plan', {}).get('verification_config_path')
    if not filename:
        if not config['fidelity']['hf'].get('validation'):
            raise RuntimeError('Per-HF validation or a separate strict verification profile is mandatory')
        return config, False
    path = Path(filename)
    if not path.is_absolute():
        base = Path(config['_config_path']).resolve().parent if config.get('_config_path') else Path.cwd()
        path = base / path
    strict = load_config(path)
    if (antenna_content_fingerprint(strict['antenna']) != antenna_content_fingerprint(config['antenna'])
            or strict['frequency'] != config['frequency']
            or variable_bounds(strict) != variable_bounds(config)):
        raise ValueError('Sampling and strict verification profiles must share the same antenna, frequency and physical bounds')
    if Path(strict['project']['workspace']).resolve() == Path(config['project']['workspace']).resolve():
        raise ValueError('Sampling and strict verification profiles require separate workspaces')
    fast = config['fidelity']['hf']
    if (fast.get('validation') or fast.get('sampling_validation', {}).get('mode') != 'single_broadband_sweep'
            or fast.get('adaptation_settings', {}).get('broadband_check') is not False):
        raise ValueError('Quick HF labels require single_broadband_sweep sampling validation and broadband_check false')
    if (not strict['fidelity']['hf'].get('validation')
            or not strict['fidelity']['hf'].get('mesh_adaptation')
            or strict['fidelity']['hf'].get('adaptation_settings', {}).get('broadband_check') is False):
        raise ValueError('Strict verification profile requires converged broadband HF validation')
    return strict, True


def protected_hf_source(config, parameters):
    """Resolve an immutable strict anchor without relabelling its task identity."""
    names = variable_bounds(config)
    for source in config.get('protected_hf_sources', []):
        source_parameters = source.get('parameters', {})
        if set(source_parameters) != set(names) or not all(
                np.isclose(float(source_parameters[name]), float(parameters[name]), rtol=1e-12, atol=1e-12)
                for name in names):
            continue
        task = {'task_id': str(source['task_id']), 'design_id': source.get('design_id', 'protected_anchor'),
                'fidelity': 'hf', 'split': 'protected_anchor', **parameters,
                'reused_from_protected_hf_sources': True}
        if completed_job_status(config, task) is not None:
            return task
    return None


def select_diverse_candidates(candidates, bounds, min_normalized_distance=.001):
    """Keep predicted leaders from distinct regions of the physical parameter box.

    L-infinity distance uses each variable's full allowed range, so millimetres,
    permittivity and loss tangent receive comparable treatment. The default
    0.001 is 0.1% of one coordinate's range; it is a sampling-diversity heuristic,
    not a proven electromagnetic equivalence or fabrication tolerance.
    """
    if (isinstance(min_normalized_distance, bool)
            or not isinstance(min_normalized_distance, numbers.Real)
            or not np.isfinite(min_normalized_distance)
            or not 1e-6 <= min_normalized_distance <= 1):
        raise ValueError('candidate_min_normalized_distance must be finite and between 1e-6 and 1')
    if not bounds:
        raise ValueError('Candidate diversity requires nonempty physical bounds')
    widths = {}
    for name, pair in bounds.items():
        if (len(pair) != 2 or any(isinstance(v, bool) or not isinstance(v, numbers.Real)
                                 or not np.isfinite(v) for v in pair) or pair[1] <= pair[0]):
            raise ValueError('Candidate diversity requires finite, positive-width physical bounds')
        widths[name] = float(pair[1]-pair[0])
    selected, removed, details = [], 0, []
    for candidate in sorted(candidates, key=lambda item: item[0]):
        fitness, controller, rank, parameters = candidate
        if (not np.isfinite(fitness) or set(parameters) != set(bounds)
                or any(isinstance(parameters[name], bool) or not isinstance(parameters[name], numbers.Real)
                       or not np.isfinite(parameters[name])
                       or not low <= parameters[name] <= high for name, (low, high) in bounds.items())):
            raise ValueError('Candidate diversity requires finite fitness and complete in-bounds physical parameters')
        distance = min((max(abs(float(parameters[name])-float(other[3][name]))/widths[name]
                            for name in bounds) for other in selected), default=None)
        keep = distance is None or distance >= min_normalized_distance
        if keep:
            selected.append(candidate)
        else:
            removed += 1
        details.append({'fitness': float(fitness), 'source_rank': int(rank),
            'source_optimization_directory': str(controller.output_dir) if hasattr(controller, 'output_dir') else None,
            'parameters': {name: float(parameters[name]) for name in bounds},
            'minimum_normalized_Linf_to_kept': distance, 'selected': keep})
    return selected, {'minimum_normalized_distance': float(min_normalized_distance),
        'minimum_supported_distance': 1e-6, 'metric': 'Linf_over_full_physical_parameter_ranges',
        'total_candidates': len(candidates), 'selected_candidates': len(selected),
        'near_duplicate_candidates': removed, 'candidate_decisions': details,
        'shortfall_policy': 'Verify fewer distinct candidates; never fill the budget with near duplicates'}


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_training_reuse(config, layout, evidence_path):
    """Reuse only the actual checkpoint and predictions bound to all three datasets."""
    evidence_path = Path(evidence_path).resolve()
    try:
        evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
        if evidence.get('protocol_fingerprint') != protocol_fingerprint(config):
            raise ValueError('Training reuse protocol fingerprint does not match the current experiment')
        expected_files = {'model': 'mfsnn_model.pt', 'test_predictions': 'test_predictions.csv',
                          'independent_accuracy': 'independent_design_accuracy.json'}
        files = evidence['files']
        if set(files) != set(expected_files):
            raise ValueError('Training reuse evidence requires model, test predictions and independent accuracy')
        checked = {}
        for key, filename in expected_files.items():
            supplied = files[key]
            path = Path(supplied['path'])
            expected = (Path(layout['training'])/filename).resolve()
            if not path.is_absolute() or path.resolve() != expected or not expected.is_file():
                raise ValueError(f'Training reuse {key} must reference the current standard training artifact')
            actual = _sha256_file(expected)
            if actual != str(supplied['sha256']).lower():
                raise ValueError(f'Training reuse {key} SHA256 mismatch')
            checked[key] = {'path': str(expected), 'sha256': actual}
        dataset_names = ('lf_dataset.csv', 'hf_dataset.csv', 'test_dataset.csv')
        if set(evidence['datasets']) != set(dataset_names):
            raise ValueError('Training reuse requires all three dataset SHA256 values')
        datasets = {}
        for filename in dataset_names:
            path = Path(layout['datasets'])/filename
            if not path.is_file() or _sha256_file(path) != str(evidence['datasets'][filename]).lower():
                raise ValueError(f'Training reuse dataset SHA256 mismatch: {filename}')
            datasets[filename] = evidence['datasets'][filename]
        return {'verified': True, 'evidence_path': str(evidence_path),
            'evidence_sha256': _sha256_file(evidence_path), 'protocol_fingerprint': protocol_fingerprint(config),
            'files': checked, 'datasets': datasets}
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f'Training reuse evidence is incomplete or unreadable: {error}') from error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--protocol-evidence', required=True)
    parser.add_argument('--reuse-training-evidence', help='Explicit SHA256 evidence for reusing completed real training')
    parser.add_argument('--allow-unvalidated-surrogate', action='store_true',
        help='Explicit research-only override: run finite PSO/HF despite failed independent accuracy; never approve reliability')
    args = parser.parse_args()
    config = load_config(args.config)
    mode = frontend_mode(config)
    approval = json.loads(Path(args.protocol_evidence).read_text(encoding='utf-8'))
    if (not approval.get('approved') or approval.get('protocol_fingerprint') != protocol_fingerprint(config)
            or not config['experiment_readiness']['approved_for_formal_sampling']):
        raise RuntimeError('Reliable EM protocol is not approved for this exact configuration; no sampling started')
    if 'port_air_margin_factor' in variable_bounds(config):
        raise RuntimeError('Physical/numerical parameter separation is mandatory')
    strict_config, fast_sampling = verification_profile(config)
    candidate_budget = config['optimization_plan']['candidate_hf_budget']
    if isinstance(candidate_budget, bool) or not isinstance(candidate_budget, int) or not 1 <= candidate_budget <= 6:
        raise ValueError('candidate_hf_budget must be an integer from 1 to 6 HF attempts')
    target_db, target_is_reference = target_settings(config['optimization_plan'])
    exploratory = approval.get('scope') == 'fixed_reference_exploratory'
    qualification = {'protocol_scope': approval.get('scope', 'verified_em_protocol'),
        'protocol_evidence': copy.deepcopy(approval), 'frontend_mode': mode,
        'reference_workflow_completed': False, 'reference_acceptance_passed': False}
    if exploratory:
        qualification.update(strict_port_gate_passed=False, physical_certification=False,
            multiscenario_validation_pending=True)
    layout = initialize_workspace(config)
    strict_layout = initialize_workspace(strict_config) if fast_sampling else layout
    if args.reuse_training_evidence:
        # Fail before any new solver work if the requested checkpoint/data
        # identity is already wrong. Verify again after dataset aggregation.
        verify_training_reuse(config, layout, args.reuse_training_evidence)
    state_file = layout['root']/'workflow_state.json'
    state = {'status': 'running', 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
             'protocol_fingerprint': protocol_fingerprint(config), 'global_optimality_proven': False,
             'target_s11_db': target_db, 'target_is_reference': target_is_reference,
             'allow_unvalidated_surrogate_requested': args.allow_unvalidated_surrogate, **qualification}
    if fast_sampling:
        state.update(sampling_labels_converged=False,
            strict_verification_workspace=str(strict_layout['root']),
            strict_verification_config=str(config['execution_plan']['verification_config_path']))
    def update(stage, **values):
        state.update(stage=stage, updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **values)
        state_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
        with (layout['root']/'workflow_events.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(state, ensure_ascii=False)+'\n')
        print(stage, values, flush=True)
    def log(message):
        print(message, flush=True)
    try:
        if fast_sampling:
            log('Quick broadband training labels are not converged HF; only the separate strict profile may establish a real winner')
        baseline = config['protected_designs'][0]
        paper, domain = None, None
        if mode == 'fgsa_pca':
            settings = PaperDomainSettings(**config['paper_domain'])
            paper = PaperDomainController(config, variable_bounds(config), baseline, settings,
                event_callback=lambda event, value: log(value) if event == 'log' else None,
                protected_designs=config['protected_designs'])
            config = paper.config
            campaign = paper.campaign
        else:
            campaign = CampaignController(config, log_callback=log)
        if not campaign.approval_status().get('approved'):
            update('build_real_preview')
            campaign.build_preview()
            # The user explicitly authorized direct controller use. Geometric
            # invariants and both full structures were audited before approval.
            campaign.approve_preview()
        update('calibrate_lf_hf')
        calibration = campaign.calibrate_fidelity()
        if not calibration['passed']:
            raise RuntimeError('LF/HF calibration failed; bulk sampling remains blocked')
        observation_tasks = calibration_observation_tasks(campaign, calibration)
        strict_observation_tasks = []
        manifests = []
        if mode == 'fgsa_pca':
            update('fgsa_real_hf', samples=settings.fgsa_samples)
            paper.run_fgsa()
            update('performance_screening_real_hf', samples=settings.prescreen_samples)
            domain = paper.run_prescreen()
            config = copy.deepcopy(paper.config)
            config.update(schema_version=3, model_domain=domain.space.to_dict())
            manifests.extend([paper._manifest_path('fgsa'), paper._manifest_path('prescreen')])
        if mode == 'full_bounds_baseline' or fast_sampling:
            update('verify_protected_anchors_in_full_bounds', count=len(config['protected_designs']))
            anchors = []
            anchor_config = strict_config if fast_sampling else config
            anchor_campaign = CampaignController(anchor_config, log_callback=log) if fast_sampling else campaign
            for parameters in config['protected_designs']:
                # A calibration reference can be the same complete protected
                # structure. Reuse its immutable HF job only after the normal
                # full geometry/material/port/frequency/mesh identity check.
                reusable = protected_hf_source(anchor_config, parameters)
                if reusable is None and not fast_sampling:
                    reusable = next((item for item in observation_tasks if item['fidelity'] == 'hf'
                    and all(float(item[name]) == float(value) for name, value in parameters.items())
                    and completed_job_status(anchor_config, item) is not None), None)
                if reusable is not None:
                    task = {**reusable, 'split': 'protected_anchor',
                            'reused_from_calibration': not reusable.get('reused_from_protected_hf_sources', False)}
                    log(f"Protected anchor reuses verified native HF job: {task['task_id']}")
                else:
                    result = anchor_campaign.validate_prediction(parameters)
                    task = {'task_id': result['task_id'], 'design_id': result['design_id'],
                        'fidelity': 'hf', 'split': 'protected_anchor', **parameters}
                if completed_job_status(anchor_config, task) is None:
                    raise RuntimeError('A protected anchor lacks matching native HF completion evidence')
                anchors.append(task)
            pd.DataFrame(anchors).to_csv(layout['campaign']/'protected_anchors_manifest.csv', index=False)
            if fast_sampling:
                strict_observation_tasks.extend(anchors)
            else:
                observation_tasks.extend(anchors)
        if not fast_sampling:
            strict_config = config
        config_file = save_workspace_bundle(config, layout['root'])
        campaign = CampaignController(config, log_callback=log)
        update('collect_formal_lf_hf_and_independent_hf',
               domain_id=domain.space.to_dict()['domain_id'] if domain else None,
               sampling_method='affine_hit_and_run' if domain else 'feasible_lhs')
        manifest = campaign.run(resume=True)
        if not (manifest.status == 'completed').all():
            raise RuntimeError('Some real CST samples failed; preserve evidence and resolve before training')
        update('train_real_mfsnn_in_centos8')
        launcher = Path(__file__).resolve().parents[1]/'linux_train.py'
        python = config.get('execution_environment', {}).get('wsl_python_path')
        if python is None:
            python = linux_path(Path(__file__).resolve().parents[1]/'.venv-linux/bin/python')
        command = ['wsl.exe', '-d', 'CentOS8', '--', 'env', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4',
            python, '-u', linux_path(launcher), 'train', '--config', linux_path(config_file),
            '--workspace', linux_path(layout['root'])]
        model_path = layout['training']/'mfsnn_model.pt'
        training_reuse = None
        if args.reuse_training_evidence:
            training_reuse = verify_training_reuse(config, layout, args.reuse_training_evidence)
            update('reused_verified_real_training', training_reuse=training_reuse)
        else:
            # A previous completed model is preserved before any requested retrain.
            if model_path.exists():
                old = layout['root']/'training_attempts'/str(time.time_ns())
                old.parent.mkdir(exist_ok=True)
                shutil.copytree(layout['training'], old)
            with (layout['logs']/'real_training.log').open('w', encoding='utf-8') as handle:
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode:
                raise RuntimeError('Real CentOS8 training failed; see real_training.log')
        from optimization.mfsnn_surrogate import MFSNNSurrogate
        from optimization.controller import OptimizationController
        from optimization.optimizer import OptimizationSettings
        from optimization.objective import S11ObjectiveConfig
        from optimization.pso import PSOConfig
        surrogate = MFSNNSurrogate(model_path)
        if training_reuse:
            accuracy_report = json.loads((layout['training']/'independent_design_accuracy.json').read_text(encoding='utf-8'))
        else:
            accuracy = []
            for design_id, curve in pd.read_csv(layout['training']/'test_predictions.csv').groupby('design_id'):
                f = curve.frequency.to_numpy()
                real = curve.ReS11.to_numpy()+1j*curve.ImS11.to_numpy()
                predicted = curve.PredReS11.to_numpy()+1j*curve.PredImS11.to_numpy()
                actual = response_metrics(f, real, target_db)
                estimated = response_metrics(f, predicted, target_db)
                accuracy.append({'design_id': str(design_id), 'actual_worst_db': actual['worst_s11_db'],
                    'predicted_worst_db': estimated['worst_s11_db'],
                    'worst_db_error': estimated['worst_s11_db']-actual['worst_s11_db'],
                    'complex_rmse': float(np.sqrt(np.mean(abs(predicted-real)**2)))})
            accuracy_report = {'designs': accuracy,
                'max_absolute_worst_db_error': max(abs(v['worst_db_error']) for v in accuracy),
                'max_complex_rmse': max(v['complex_rmse'] for v in accuracy),
                'acceptance': {'max_absolute_worst_db_error': 1., 'max_complex_rmse': .05}}
            if fast_sampling:
                accuracy_report.update(reference_profile='single_broadband_sweep_training_labels',
                                       accuracy_against_converged_hf_proven=False)
            accuracy_report['passed'] = (accuracy_report['max_absolute_worst_db_error'] <= 1.
                                         and accuracy_report['max_complex_rmse'] <= .05)
            (layout['training']/'independent_design_accuracy.json').write_text(json.dumps(accuracy_report, indent=2))
        override_used = bool(args.allow_unvalidated_surrogate and not accuracy_report['passed'])
        qualification.update(surrogate_validation_override_used=override_used)
        if override_used:
            qualification.update(unvalidated_surrogate_research_only=True)
        update('independent_model_accuracy_measured', surrogate_validation_passed=accuracy_report['passed'],
               surrogate_validation_override_used=override_used)
        observations, sampling_observations = [], []
        manifests.append(layout['campaign']/'manifest.csv')
        def record(task, sampling_only=False):
            source_config = config if sampling_only else strict_config
            source_layout = layout if sampling_only else strict_layout
            if task['fidelity'] != 'hf' or completed_job_status(source_config, task) is None:
                return False
            folder = source_layout['cst_jobs']/str(task['task_id'])
            curve = pd.read_csv(folder/'s11.csv')
            parameters = {name: float(task[name]) for name in variable_bounds(config)}
            metrics = response_metrics(curve.frequency.to_numpy(),
                curve.ReS11.to_numpy()+1j*curve.ImS11.to_numpy(), target_db)
            destination = sampling_observations if sampling_only else observations
            destination.append({'parameters': parameters, 'task_id': str(task['task_id']),
                'source_split': task.get('split'), 'project': str(folder/'model.cst'), **metrics})
            return True
        for task in observation_tasks:
            record(task, sampling_only=fast_sampling)
        for path in manifests:
            for task in pd.read_csv(path).to_dict('records'):
                record(task, sampling_only=fast_sampling)
        for task in strict_observation_tasks:
            record(task)
        if fast_sampling:
            for source in strict_config.get('completed_hf_observations', []):
                parameters = source.get('parameters', {})
                bounds = variable_bounds(config)
                if set(parameters) != set(bounds) or not all(
                        np.isfinite(parameters[name]) and low <= parameters[name] <= high
                        for name, (low, high) in bounds.items()):
                    raise ValueError('Prior strict HF observations require all physical parameters within the current bounds')
                task = {'task_id': str(source['task_id']), 'fidelity': 'hf',
                        'split': source.get('source_split', 'previous_strict_sampling'), **parameters}
                if not record(task):
                    raise RuntimeError('A prior strict HF observation lacks matching completed convergence evidence')
        if not observations:
            raise RuntimeError('No valid real HF observations exist')
        baseline = min([*observations, *sampling_observations], key=lambda v: v['worst_s11_db'])['parameters']
        bounds = variable_bounds(config)
        baseline_in_domain = (domain.space.contains([baseline[name] for name in domain.space.names]) if domain
            else all(low <= baseline[name] <= high for name, (low, high) in bounds.items()))
        if not baseline_in_domain:
            raise RuntimeError('The best actual observed HF design was lost from the model domain')
        plan = config['optimization_plan']
        deliver = layout['root']/'deliverables'/str(time.time_ns())
        deliver.mkdir(parents=True)
        verifications, attempts = [], []
        def save_real_progress():
            winner = copy.deepcopy(min(observations, key=lambda v: v['worst_s11_db']))
            winner.update(complete_parameters={**strict_config['antenna']['fixed'], **winner['parameters']},
                numerical_settings={'geometry': strict_config['antenna']['geometry'], 'hf': strict_config['fidelity']['hf']},
                objective=plan, global_optimality_proven=False, best_observed_in_finite_search=True,
                target_s11_db=target_db, target_is_reference=target_is_reference,
                target_band_ghz=[plan['start_ghz'], plan['stop_ghz']],
                surrogate_validation=accuracy_report, **qualification)
            payload = json.dumps(winner, indent=2)
            (deliver/'best_complete_parameters.json').write_text(payload, encoding='utf-8')
            (layout['root']/'current_best_real_hf.json').write_text(payload, encoding='utf-8')
            for name, values in (('all_real_hf_observations.json', observations),
                                 ('candidate_verifications.json', verifications),
                                 ('candidate_hf_attempts.json', attempts),
                                 ('protocol_qualification.json', qualification)):
                (deliver/name).write_text(json.dumps(values, indent=2), encoding='utf-8')
            if fast_sampling:
                (deliver/'sampling_hf_observations_unconverged.json').write_text(
                    json.dumps({'used_for_pso_baseline_only': True, 'converged_hf': False,
                                'observations': sampling_observations}, indent=2), encoding='utf-8')
            return winner
        preserved_winner = save_real_progress()
        update('real_hf_best_available', deliverables=str(deliver),
               current_best_real_hf=str(layout['root']/'current_best_real_hf.json'))
        accuracy_gate = {'accuracy_report': accuracy_report,
            'independent_accuracy_passed': bool(accuracy_report['passed']),
            'override_requested': args.allow_unvalidated_surrogate, 'override_used': override_used,
            'research_only': override_used,
            'default_policy': 'Preserve validated real-HF observations, then block PSO and new candidate HF when independent accuracy fails',
            'reliable_surrogate_approved': bool(accuracy_report['passed'])}
        (deliver/'surrogate_validation_gate.json').write_text(json.dumps(accuracy_gate, indent=2), encoding='utf-8')
        if not accuracy_report['passed'] and not override_used:
            update('blocked_before_pso_due_to_surrogate_accuracy', status='needs_attention',
                surrogate_validation_passed=False, reliable_surrogate_approved=False,
                surrogate_validation_override_used=False, pso_runs_started=0,
                candidate_hf_attempts=0, candidate_hf_successes=0, candidate_hf_failures=0,
                candidate_hf_budget=candidate_budget,
                best_worst_s11_db=preserved_winner['worst_s11_db'],
                meets_target_on_evaluated_grid=preserved_winner['meets_target_on_evaluated_grid'],
                target_band_ghz=[plan['start_ghz'], plan['stop_ghz']],
                reason='Independent surrogate accuracy failed its declared acceptance thresholds. Validated real-HF observations were saved; no PSO or new candidate HF was started.')
            return 2
        if override_used:
            log('Research-only override: independent surrogate accuracy remains failed; finite PSO/HF cannot establish surrogate reliability')
            update('research_override_for_unvalidated_surrogate', surrogate_validation_passed=False,
                   reliable_surrogate_approved=False, surrogate_validation_override_used=True)
        controllers, candidates = [], []
        for seed in plan['random_seeds']:
            update('finite_pso', random_seed=seed)
            options = OptimizationSettings(parameter_bounds=variable_bounds(config), baseline_parameters=baseline,
                objective=S11ObjectiveConfig(plan['start_ghz'], plan['stop_ghz'], plan['target_s11_db'], plan['mode']),
                pso=PSOConfig(population_size=plan['population_size'], iterations=plan['iterations'], random_seed=seed),
                evaluation_points=plan['evaluation_points'], top_n=10)
            controller = OptimizationController(config, surrogate, options,
                campaign_controller_factory=lambda **kwargs: CampaignController(strict_config, **kwargs))
            result = controller.run()
            controllers.append(controller)
            candidates.extend((v.fitness, controller, rank, v.parameters)
                              for rank,v in enumerate(result.top_candidates, 1))
        selected_candidates, selection_report = select_diverse_candidates(candidates, variable_bounds(config),
            plan.get('candidate_min_normalized_distance', .001))
        selection_report.update(candidate_hf_budget=candidate_budget,
            planned_candidate_hf_count=min(candidate_budget, len(selected_candidates)))
        (deliver/'candidate_selection.json').write_text(json.dumps(selection_report, indent=2), encoding='utf-8')
        update('distinct_hf_candidates_selected', candidate_pool_count=len(candidates),
            near_duplicate_candidates=selection_report['near_duplicate_candidates'],
            distinct_candidate_count=len(selected_candidates),
            planned_candidate_hf_count=selection_report['planned_candidate_hf_count'],
            minimum_normalized_distance=selection_report['minimum_normalized_distance'])
        for _, controller, rank, parameters in selected_candidates:
            if len(attempts) >= candidate_budget:
                break
            archive = controller.output_dir/'verification_archive'/f'attempt_{len(attempts)+1:03d}_rank_{rank:03d}_{time.time_ns()}'
            archive.mkdir(parents=True, exist_ok=False)
            names = ('verification_metrics.json', 's11_comparison.png', 'comparison.csv', 'cst_hf_result.csv')
            before = {name: (controller.output_dir/name).stat().st_mtime_ns
                      for name in names if (controller.output_dir/name).exists()}
            attempt = {'attempt_number': len(attempts)+1, 'candidate_rank': rank,
                'parameters': dict(parameters), 'status': 'running', 'archive': str(archive),
                'cst_jobs_root': str(strict_layout['cst_jobs'])}
            attempts.append(attempt)
            save_real_progress()
            update('candidate_real_hf', candidate_number=len(attempts), candidate_hf_budget=candidate_budget)
            try:
                verification = controller.verify_best(rank)
                attempt['cst_task_id'] = verification.get('cst_task_id')
                if not record({'task_id': verification['cst_task_id'], 'fidelity': 'hf',
                               'split': 'pso_candidate', **parameters}):
                    raise RuntimeError('Candidate HF completion or mesh evidence is not valid')
                verifications.append(verification)
                attempt['status'] = 'completed'
            except Exception as error:
                attempt.update(status='failed', error=repr(error), traceback=traceback.format_exc())
                log(f'Candidate HF attempt {len(attempts)}/{candidate_budget} failed; evidence retained: {error}')
            finally:
                # The native job directories remain untouched. Only files written
                # by this attempt belong in its derived-output archive.
                for name in names:
                    source = controller.output_dir/name
                    if source.exists() and source.stat().st_mtime_ns != before.get(name):
                        shutil.copy2(source, archive/name)
                (archive/'attempt.json').write_text(json.dumps(attempt, indent=2), encoding='utf-8')
                save_real_progress()
        winner = save_real_progress()
        shutil.copytree(Path(winner['project']).parent, deliver/'best_cst')
        shutil.copy2(model_path, deliver/'mfsnn_model.pt')
        truth = pd.read_csv(Path(winner['project']).parent/'s11.csv')
        prediction = surrogate.predict_s11(winner['parameters'], truth.frequency.to_numpy())
        overlay = pd.DataFrame({'frequency': truth.frequency, 'HF_ReS11': truth.ReS11,
            'HF_ImS11': truth.ImS11, 'Pred_ReS11': prediction['re_s11'], 'Pred_ImS11': prediction['im_s11']})
        overlay.to_csv(deliver/'best_prediction_and_hf.csv', index=False)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10,5))
        hf_label = 'Native HF (fixed reference)' if exploratory else 'Real validated HF'
        ax.plot(truth.frequency, 20*np.log10(np.maximum(np.hypot(truth.ReS11, truth.ImS11),1e-15)), label=hf_label)
        ax.plot(truth.frequency, prediction['s11_db'], '--', label='MFSNN')
        target_label = 'reference' if target_is_reference else 'requirement'
        ax.axhline(target_db, linestyle=':', color='gray', label=f'{target_db:g} dB {target_label}')
        ax.set(xlim=(plan['start_ghz'],plan['stop_ghz']), xlabel='Frequency / GHz', ylabel='S11 / dB')
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(deliver/'best_prediction_and_hf.png', dpi=160); plt.close(fig)
        failures = sum(attempt['status'] == 'failed' for attempt in attempts)
        target_met = winner['meets_target_on_evaluated_grid']
        reference_completed = not failures and bool(attempts)
        acceptance_passed = accuracy_report['passed'] and reference_completed and (target_is_reference or target_met)
        completed = acceptance_passed and not exploratory
        qualification.update(reference_workflow_completed=reference_completed,
            reference_acceptance_passed=acceptance_passed)
        save_real_progress()
        reasons = []
        if not accuracy_report['passed']:
            reasons.append('Independent surrogate accuracy requires improvement')
        if override_used:
            reasons.append('Explicit research-only override was used; surrogate reliability remains unapproved')
        if failures:
            reasons.append(f'{failures} candidate HF attempts failed; their native evidence is retained')
        if not attempts:
            reasons.append('No unique PSO candidate was verified')
        if not target_is_reference and not target_met:
            reasons.append(f'The best validated HF design does not meet the {target_db:g} dB whole-band requirement on the evaluated grid')
        if exploratory:
            reasons.append('Strict port stability gate remains failed; physical certification awaits matching multi-scenario HF evidence')
        update('finished_finite_workflow', status='completed' if completed else 'needs_attention',
               best_worst_s11_db=winner['worst_s11_db'], deliverables=str(deliver),
               meets_target_on_evaluated_grid=target_met,
               target_band_ghz=[plan['start_ghz'], plan['stop_ghz']],
               reliable_surrogate_approved=accuracy_report['passed'],
               candidate_hf_attempts=len(attempts), candidate_hf_failures=failures,
               candidate_hf_successes=len(verifications), candidate_hf_budget=candidate_budget,
               reference_workflow_completed=reference_completed, reference_acceptance_passed=acceptance_passed,
               reason='; '.join(reasons) if reasons else 'Independent model accuracy and finite candidate HF verification passed')
        return 0 if completed else 2
    except BaseException as error:
        update('stopped_for_evidence_or_error', status='needs_attention', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    raise SystemExit(main())
