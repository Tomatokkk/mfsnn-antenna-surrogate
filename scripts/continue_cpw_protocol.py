"""Finite sequential port controls, followed by the existing real workflow.

One active computation, no recurring automation. Failed evidence stops the
continuation before formal sampling; targets never trigger unlimited searches.
"""
import argparse
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import save_workspace_bundle
from shared.em_validation import read_network, compare_responses
from scripts.run_verified_cpw_workflow import protocol_fingerprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--draft-config', required=True, type=Path)
    parser.add_argument('--diagnostics-root', required=True, type=Path)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--air-clearance-mm', type=float)
    parser.add_argument('--outer-clearance-control-mm', type=float)
    parser.add_argument('--candidate-air-factor', type=float, default=2.5)
    parser.add_argument('--height-control-factor', type=float, default=2.)
    args = parser.parse_args()
    code = Path(__file__).resolve().parents[1]
    config = json.loads(args.draft_config.read_text(encoding='utf-8'))
    root = args.diagnostics_root/'protocol_continuation'
    root.mkdir(exist_ok=False)
    cst_python = Path(config['cst']['install_dir'])/'AMD64/python/python.bat'
    state = {'status': 'running', 'formal_sampling_started': False, 'approved': False,
             'candidate_width_factor': 4., 'candidate_air_factor': args.candidate_air_factor,
             'physical_air_clearance_mm': args.air_clearance_mm,
             'thresholds': {'max_complex_delta': .003, 'absolute_worst_change_db': .1}}
    def update(**values):
        state.update(updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **values)
        (root/'state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
        with (root/'events.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(state)+'\n')
        print(json.dumps(values), flush=True)
    def case(point, width, air, clearance=None):
        clearance = args.air_clearance_mm if clearance is None else clearance
        suffix = 'engineering' if clearance is None else 'box'+f'{clearance:.3f}'.replace('.','p')+'_r2'
        label = f'point{point}_fd_boundary_w{width}_h{int(air*10)}_'+suffix
        folder = args.diagnostics_root/label
        if not folder.exists():
            task = '2210414958230dda' if point == '0054' else '096b737b730634c5'
            command = [str(cst_python), str(code/'scripts/diagnose_cpw_port.py'), '--job',
                str(args.source_root/'cst/jobs'/task/'job.json'), '--output', str(args.diagnostics_root),
                '--label', label, '--full', '--cpw-width-factor', str(width), '--cpw-air-factor', str(air),
                '--yz-symmetry', 'magnetic', '--solver-kind', 'fd-tet', '--feed-boundary', '--adaptive',
                '--adapt-passes', '10', '--min-adapt-passes', '8', '--max-delta-s', '.001', '--no-power-loss']
            if clearance is not None:
                command.extend(['--air-clearance-mm', str(clearance)])
            update(stage='port_control_real_cst', active_case=label)
            with (root/(label+'.log')).open('w', encoding='utf-8') as handle:
                process = subprocess.Popen(command, cwd=code, stdout=handle, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                update(active_pid=process.pid)
                # A timeout stops orchestration; do not spawn more cases while
                # an unresolved native calculation may still be alive.
                if process.wait(timeout=7200):
                    raise RuntimeError('Real CST control failed: '+label)
        deadline = time.monotonic()+3600
        while not (folder/'diagnostic_report.json').exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('Existing real port control has not completed: '+label)
            time.sleep(10)
        report = json.loads((folder/'diagnostic_report.json').read_text(encoding='utf-8'))
        if report.get('error') or (folder/'controlled_stop.json').exists():
            raise RuntimeError('Stopped or failed port control is excluded: '+label)
        evidence_path = folder/'independent_validation.json'
        if not evidence_path.exists():
            subprocess.run([str(cst_python), str(code/'scripts/validate_cpw_hf_evidence.py'), str(folder/'model.cst')],
                cwd=code, check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
        if not evidence['approved']:
            raise RuntimeError('Mesh/mode validation failed: '+label)
        return folder
    try:
        update(stage='waiting_for_required_active_port_control')
        controls = []
        for point in ('0054', '0059'):
            # Test the candidate at the same air height for width independence,
            # and the same width for height independence; no mixed comparisons.
            baseline = case(point, 4, args.candidate_air_factor)
            variants = [(4, args.height_control_factor, 'port_air_height', args.air_clearance_mm),
                        (5, args.candidate_air_factor, 'port_width', args.air_clearance_mm)]
            if args.outer_clearance_control_mm is not None:
                variants.append((4, args.candidate_air_factor, 'outer_air_clearance', args.outer_clearance_control_mm))
            for width, air, kind, clearance in variants:
                variant = case(point, width, air, clearance)
                f, s = read_network(baseline/'network.s1p')
                g, t = read_network(variant/'network.s1p')
                comparison = compare_responses((f, s[:,0]), (g, t[:,0]))
                passed = comparison['max_complex_delta'] <= .003 and abs(comparison['worst_s11_delta_db']) <= .1
                controls.append({'point': point, 'kind': kind, 'base': str(baseline),
                    'variant': str(variant), 'passed': passed, **comparison})
                update(stage='port_control_measured', controls=controls)
                if not passed:
                    raise RuntimeError('Predeclared port stability criterion not met; formal sampling remains blocked')
        config['antenna']['numerical_protocol'] = (
            f'boundary_even_fd_w4_h{args.candidate_air_factor:g}_clearance{args.air_clearance_mm}_verified_v1')
        config['antenna']['geometry']['ports'][0]['z'] = [
            f'substrate_thickness-{args.candidate_air_factor}*(w0+2*g)',
            f'substrate_thickness+metal_thickness+{args.candidate_air_factor}*(w0+2*g)']
        config['experiment_readiness'].update(approved_for_formal_sampling=True,
            reason='Both full structures passed native/independent mesh and same-setting width/height controls')
        workspace = Path(config['project']['workspace'])
        if workspace.exists():
            raise FileExistsError('New formal workspace must not replace existing files: '+str(workspace))
        workspace.mkdir()
        snapshot = workspace/'source_snapshot'
        snapshot.mkdir()
        for name in ('shared','sensitivity','windows_cst_runner','linux_mfsnn_trainer','optimization','mfsnn','scripts','configs'):
            shutil.copytree(code/name, snapshot/name, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in ('linux_train.py','requirements.txt','README.md'):
            if (code/name).is_file():
                shutil.copy2(code/name, snapshot/name)
        versions = {name: importlib.metadata.version(name) for name in ('numpy','pandas','torch','matplotlib')}
        hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in snapshot.rglob('*') if p.is_file()}
        (workspace/'source_snapshot_manifest.json').write_text(json.dumps({'sha256':hashes,'windows_packages':versions},indent=2))
        config_file = save_workspace_bundle(config, workspace, 'verified_input_experiment.json')
        approval = {'approved':True,'protocol_fingerprint':protocol_fingerprint(config),
            'controls':controls,'strict_error_bound_proven':False,'old_data_imported':False}
        approval_path = workspace/'protocol_approval.json'
        approval_path.write_text(json.dumps(approval,indent=2))
        update(stage='running_finite_real_workflow', approved=True, formal_sampling_started=False,
               workspace=str(workspace), frozen_source=str(snapshot))
        with (workspace/'workflow_console.log').open('w',encoding='utf-8') as handle:
            process = subprocess.Popen([sys.executable,'-u',str(snapshot/'scripts/run_verified_cpw_workflow.py'),
                '--config',str(config_file),'--protocol-evidence',str(approval_path)],cwd=snapshot,
                stdout=handle,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            update(workflow_pid=process.pid)
            result = process.wait()
        update(stage='workflow_returned',status='completed' if result==0 else 'needs_attention',return_code=result)
    except BaseException as error:
        update(status='needs_attention',error=repr(error),traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
