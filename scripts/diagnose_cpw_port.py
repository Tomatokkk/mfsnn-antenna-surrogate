"""Isolated CST port-only diagnostic; never writes to campaign datasets."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windows_cst_runner.cst_worker import _build_project


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--case', choices=['original', 'original_two_modes', 'compact_two_modes'], default='original')
    parser.add_argument('--full', action='store_true', help='Run full antenna simulation, still isolated from datasets')
    parser.add_argument('--fine', action='store_true', help='Refine mesh by 40 percent for a diagnostic comparison')
    parser.add_argument('--mesh-scale', type=float, default=1.4)
    parser.add_argument('--label', help='Explicit unique diagnostic folder name')
    parser.add_argument('--adaptive', action='store_true', help='Controlled mesh convergence pilot')
    parser.add_argument('--adapt-passes', type=int, default=4)
    parser.add_argument('--steady-state-db', type=float)
    parser.add_argument('--reference-design', action='store_true', help='Use the paper response comparison dimensions')
    parser.add_argument('--design-file', help='JSON with a parameters object from the PSO pilot')
    parser.add_argument('--ellipse-convention', choices=['semi-axis', 'full-axis'], default='semi-axis',
                        help='Isolated test of the ambiguous Rx/Ry dimension arrows; does not edit the recipe')
    args = parser.parse_args()
    job = json.loads(Path(args.job).read_text(encoding='utf-8'))
    job = copy.deepcopy(job)
    if args.reference_design:
        job['design'].update(Rx=7.31, Ry=9.90, Gx=10.56, Gy=6.39)
    if args.design_file:
        if args.reference_design:
            raise ValueError('Choose either reference design or design file')
        supplied = json.loads(Path(args.design_file).read_text(encoding='utf-8'))['parameters']
        if not supplied or set(supplied) - set(job['design']):
            raise ValueError('Diagnostic design has unknown parameters')
        job['design'].update({name: float(value) for name, value in supplied.items()})
    if args.steady_state_db is not None:
        job['mesh']['steady_state_db'] = args.steady_state_db
    if args.ellipse_convention == 'full-axis':
        ellipse = next(operation for operation in job['antenna']['geometry']['operations']
                       if operation.get('op') == 'ellipse' and operation.get('name') == 'radiator')
        ellipse.update(center=[0, 'Gy+H1+g+Ry/2'], diameter_x='Rx', diameter_y='Ry')
        job['diagnostic_ellipse_convention'] = 'full-axis; no production recipe change'
    if args.adaptive:
        if not args.full or not 3 <= args.adapt_passes <= 6:
            raise ValueError('Adaptive pilot requires --full and 3..6 passes (minimum is 3)')
        job['mesh']['mesh_adaptation'] = True
    label = args.label or (args.case + ('_full' if args.full else '') + ('_fine' if args.fine else ''))
    if Path(label).name != label or label in ('.', '..'):
        raise ValueError('label must be a single directory name')
    output = Path(args.output).resolve() / label
    output.mkdir(parents=True, exist_ok=False)
    port = job['antenna']['geometry']['ports'][0]
    if args.case != 'original':
        port['modes'] = 2
    if args.case == 'compact_two_modes':
        port['x'] = ['-1.5*(w0+2*g)', '1.5*(w0+2*g)']
        port['z'] = ['substrate_thickness-(w0+2*g)', 'substrate_thickness+metal_thickness+(w0+2*g)']
    if args.fine:
        for setting in ('lines_per_wavelength', 'minimum_step_number'):
            job['mesh'][setting] = round(job['mesh'][setting] * args.mesh_scale)
    (output / 'diagnostic_input.json').write_text(json.dumps(job, indent=2), encoding='utf-8')
    import cst.interface
    environment = cst.interface.DesignEnvironment.new()
    project = environment.new_mws()
    started = time.time()
    report = {'case': label, 'mode_only': not args.full, 'source_job': args.job}
    try:
        print('BUILDING', args.case, flush=True)
        _build_project(project, job)
        if args.adaptive:
            project.model3d.add_to_history('Controlled diagnostic mesh adaptation', '\n'.join([
                'With MeshAdaption3D',
                # CST's transient hexahedral solver uses the "Time" settings;
                # HighFrequencyHex configures the frequency-domain solver.
                ' .SetType "Time"',
                ' .SetAdaptionStrategy "Energy"',
                ' .MinPasses 3',
                ' .MaxPasses ' + str(args.adapt_passes),
                ' .CellIncreaseFactor 0.5',
                ' .MaxDeltaS 0.005',
                ' .SetFrequencyRange False, 3.1, 10.6',
                ' .ClearStopCriteria',
                ' .AddSParameterStopCriterion False, 3.1, 10.6, 0.01, 2, True',
                'End With',
            ]))
            project.model3d.add_to_history('Diagnostic port mesh accuracy', '\n'.join([
                'Solver.AdaptivePortMeshing True',
                'Solver.AccuracyAdaptivePortMeshing 1',
                'Solver.PassesAdaptivePortMeshing 8',
            ]))
        project.model3d.add_to_history('Diagnostic solver settings', 'Solver.CalculateModesOnly ' + ('False' if args.full else 'True'))
        project.save(str(output / 'model.cst'), include_results=True)
        print('RUNNING FULL SOLVER' if args.full else 'RUNNING PORT MODES', flush=True)
        result = project.model3d.run_solver()
        report['solver_return'] = str(result)
        project.save(include_results=True)
        if result is False:
            raise RuntimeError('CST solver returned False; inspect diagnostic log')
        if args.full:
            from cst.post_processing.s_parameters import export_touchstone
            export_touchstone(project, str(output / 'network'), impedance=50, format='RI', n_samples=201)
            report['touchstone_files'] = [str(p) for p in output.glob('network.s*p')]
        report['elapsed_seconds'] = time.time() - started
        print('SAVED', output, report, flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        (output / 'diagnostic_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        project.close()
        environment.close()


if __name__ == '__main__':
    main()
