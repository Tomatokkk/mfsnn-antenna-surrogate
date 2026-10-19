"""Isolated CST port-only diagnostic; never writes to campaign datasets."""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windows_cst_runner.cst_worker import (
    _build_project, _evaluate, _verify_calculation_box, _fd_port_settings_history,
)


def _prepare_mode_frequency(job, solver_kind, full, requested):
    """FD modes-only uses the global range center, not the TD mode factor."""
    original = [float(job['frequency']['start_ghz']), float(job['frequency']['stop_ghz'])]
    metadata = {'source_frequency_range_ghz': original,
                'diagnostic_frequency_range_ghz': original.copy(),
                'mode_frequency_method': None,
                'mode_only_diagnostic_not_training_data': not full}
    if requested is None:
        return metadata
    if not math.isfinite(requested) or not original[0] <= requested <= original[1] or requested <= 0:
        raise ValueError('Mode frequency must be finite, positive and inside the source simulation band')
    if solver_kind == 'fd-tet':
        if full:
            raise ValueError('FD full simulations do not accept --mode-frequency-ghz; use the complete source band')
        # CST FD ModesOnly calculates at the center of the global frequency
        # range. This narrow range is solely a mode diagnostic, never a label.
        half_width = max(1e-6, requested * 1e-6)
        interval = [requested-half_width, requested+half_width]
        if interval[0] <= 0:
            raise ValueError('Diagnostic mode frequency range must remain positive')
        job['frequency'].update(start_ghz=interval[0], stop_ghz=interval[1])
        metadata.update(diagnostic_frequency_range_ghz=interval,
                        mode_frequency_method='fd_modes_only_narrow_global_range_center',
                        physical_geometry_materials_unchanged_by_frequency_probe=True)
    else:
        metadata['mode_frequency_method'] = 'td_mode_frequency_factor'
    return metadata


def _extend_cpw_feed(job, length_mm):
    """Add a diagnostic fixture to the one recognized CPW layout.

    Extending a finite substrate and ground may change radiation. Moving the
    modal reference plane does not make it electromagnetically the same antenna.
    """
    if isinstance(length_mm, bool) or not isinstance(length_mm, (int, float)) or not math.isfinite(length_mm) or not 0 < length_mm <= 50:
        raise ValueError('feed-extension-mm must be finite, positive and at most 50 mm')
    antenna = job['antenna']
    geometry = antenna['geometry']
    core_parameters = {**antenna['fixed'], **job['design']}
    core_names = {'Rx', 'Ry', 'Gx', 'Gy', 'epsilon_r', 'substrate_thickness', 'H1', 'w1', 'w0',
                  'board_width', 'board_length', 'g', 'loss_tangent', 'metal_thickness',
                  'connection_overlap', 'port_air_margin_factor'}
    if set(core_parameters) != core_names or not all(math.isfinite(float(v)) for v in core_parameters.values()):
        raise ValueError('Feed extension requires the complete recognized 16-parameter CPW core')
    operations = geometry.get('operations', [])
    known_names = ['substrate', 'left_ground', 'right_ground', 'feed_strip', 'radiator', 'add']
    names = [op.get('name', op.get('op')) for op in operations]
    # This digest fixes the complete operation names, expression layout,
    # materials, upper radiator/ground topology and final union of the existing
    # CPW recipe. A changed/unknown layout must be reviewed, never guessed.
    layout_sha = hashlib.sha256(json.dumps(operations, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (antenna.get('name') != 'paper_2024_antenna1_wideband_monopole'
            or geometry.get('schema_version') != 2 or geometry.get('units') != 'mm'
            or names != known_names
            or layout_sha != '70210c3c2aeafc159eb0b13adbbf98047752daf60620d75545645839323eda0e'):
        raise ValueError('Feed extension rejects an unknown CPW operation layout')
    ports = geometry.get('ports', [])
    box = geometry.get('background', {}).get('calculation_box')
    if (job['mesh'].get('solver_kind') != 'fd-tet' or len(ports) != 1
            or ports[0].get('kind', 'waveguide') != 'waveguide'
            or ports[0].get('orientation', 'ymin') != 'ymin'
            or not ports[0].get('on_boundary') or geometry['boundaries'].get('ymin') != 'open'
            or not box or any(geometry['boundaries'].get(axis+side) != 'open'
                              for axis in ('x', 'y', 'z') for side in ('min', 'max'))):
        raise ValueError('Feed extension requires fd-tet, one ymin boundary port and a fixed open calculation box')
    port = ports[0]
    if (any(_evaluate(value, core_parameters) != 0 for value in port['y'])
            or _evaluate(port.get('reference_plane_distance', 0), core_parameters) != 0
            or _evaluate(box['y'][0], core_parameters) != 0):
        raise ValueError('Feed extension requires the original port/reference/domain ymin at y=0')
    original_revision = antenna.get('physics_revision')
    if isinstance(original_revision, bool) or not isinstance(original_revision, int) or original_revision < 2:
        raise ValueError('Feed extension requires the recognized CPW physics revision >=2')
    # All validation precedes mutation, including the physical-version fields.
    for operation in operations:
        if operation.get('name') in ('substrate', 'feed_strip'):
            operation['y'][0] = '-feed_extension_mm'
        elif operation.get('name') in ('left_ground', 'right_ground'):
            operation['points'][0][1] = '-feed_extension_mm'
            operation['points'][1][1] = '-feed_extension_mm'
    antenna['fixed']['feed_extension_mm'] = float(length_mm)
    antenna['physics_revision'] = original_revision+1
    fixture = {'revision': 'cpw_uniform_feed_fixture_v1', 'core_physics_revision': original_revision,
               'fixed_feed_extension_mm': float(length_mm), 'rf_reference_plane_y_mm': 0,
               'actual_total_board_length_mm': float(core_parameters['board_length'])+length_mm,
               'core_geometry_y_nonnegative_unchanged': True, 'materials_unchanged': True,
               'physical_geometry_differs_from_unextended_antenna': True,
               'may_not_reuse_unextended_training_labels': True,
               'complete_original_core_parameters': core_parameters,
               'original_operation_layout_sha256': layout_sha,
               'deembedding_scope': 'CST documents phase deembedding; full loss removal is not asserted.',
               'finite_ground_and_substrate_radiation_may_change': True}
    antenna['diagnostic_feed_fixture'] = copy.deepcopy(fixture)
    port['y'] = ['-feed_extension_mm', '-feed_extension_mm']
    port['reference_plane_distance'] = '-feed_extension_mm'
    box['y'][0] = '-feed_extension_mm'
    return fixture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--case', choices=['original', 'original_two_modes', 'compact_two_modes'], default='original')
    parser.add_argument('--full', action='store_true', help='Run full antenna simulation, still isolated from datasets')
    parser.add_argument('--build-only', action='store_true', help='Save and inspect geometry only; do not run any solver')
    parser.add_argument('--fine', action='store_true', help='Refine mesh by 40 percent for a diagnostic comparison')
    parser.add_argument('--mesh-scale', type=float, default=1.4)
    parser.add_argument('--label', help='Explicit unique diagnostic folder name')
    parser.add_argument('--adaptive', action='store_true', help='Controlled mesh convergence pilot')
    parser.add_argument('--adapt-passes', type=int, default=4)
    parser.add_argument('--min-adapt-passes', type=int, default=3)
    parser.add_argument('--steady-state-db', type=float)
    parser.add_argument('--port-height-factor', type=float, help='Air margin in substrate thicknesses; changes only the port')
    parser.add_argument('--port-width-scale', type=float, help='Scale original port width without changing the antenna')
    parser.add_argument('--cpw-width-factor', type=float, help='Port width divided by w0+2*g, centered at x=0')
    parser.add_argument('--cpw-air-factor', type=float, help='Air margin above/below metal divided by w0+2*g')
    parser.add_argument('--yz-symmetry', choices=['none', 'magnetic', 'electric'])
    parser.add_argument('--mode-frequency-ghz', type=float)
    parser.add_argument('--broadband-port', action='store_true')
    parser.add_argument('--port-shield', choices=['none', 'PEC', 'PMC'])
    parser.add_argument('--feed-boundary', action='store_true',
                        help='Place port on the board-edge calculation boundary, without space behind the feed')
    parser.add_argument('--feed-extension-mm', type=float,
                        help='Diagnostic uniform CPW fixture at negative y; requires fd-tet/feed-boundary/fixed box')
    parser.add_argument('--no-power-loss', action='store_true',
                        help='Diagnostic of optional volume-loss postprocessing; does not remove material loss')
    parser.add_argument('--air-clearance-mm', type=float,
                        help='Fixed physical-model air clearance, independent of port extents; requires feed-boundary')
    parser.add_argument('--solver-kind', choices=['td', 'fd-tet'], default='td',
                        help='Independent frequency-domain tetrahedral cross-check')
    parser.add_argument('--fd-port-accuracy', type=float,
                        help='FD port propagation-constant tolerance kz/k0, with two consecutive checks')
    parser.add_argument('--match-port-3d', action='store_true',
                        help='Make adaptive tetrahedral port mesh refine the 3D surface mesh directly')
    parser.add_argument('--max-delta-s', type=float, default=.005)
    parser.add_argument('--export-points', type=int, default=1001)
    parser.add_argument('--reference-design', action='store_true', help='Use the paper response comparison dimensions')
    parser.add_argument('--design-file', help='JSON with a parameters object from the PSO pilot')
    parser.add_argument('--ellipse-convention', choices=['semi-axis', 'full-axis'], default='semi-axis',
                        help='Isolated test of the ambiguous Rx/Ry dimension arrows; does not edit the recipe')
    args = parser.parse_args()
    if args.build_only and (args.full or args.adaptive or args.mode_frequency_ghz is not None):
        parser.error('build-only cannot request full/adaptive simulation or a mode frequency probe')
    if args.feed_extension_mm is not None:
        if (args.solver_kind != 'fd-tet' or not args.feed_boundary or args.air_clearance_mm is None
                or not math.isfinite(args.feed_extension_mm) or not 0 < args.feed_extension_mm <= 50):
            parser.error('feed-extension-mm requires fd-tet, feed-boundary, explicit air-clearance-mm and finite 0<L<=50 mm')
    if args.no_power_loss and args.solver_kind != 'fd-tet':
        parser.error('no-power-loss is a frequency-domain postprocessing option')
    if args.solver_kind == 'fd-tet' and args.full and args.mode_frequency_ghz is not None:
        parser.error('FD full simulations reject --mode-frequency-ghz because that TD setting is ignored by FD')
    fd_port_settings = {}
    if args.fd_port_accuracy is not None:
        fd_port_settings.update(propagation_constant_accuracy=args.fd_port_accuracy,
                                propagation_constant_checks=2)
    if args.match_port_3d:
        fd_port_settings['match_3d_mesh'] = True
    if fd_port_settings:
        try:
            _fd_port_settings_history({'solver_kind': args.solver_kind,
                                       'fd_port_settings': fd_port_settings})
        except ValueError as exc:
            parser.error(str(exc))
    job = json.loads(Path(args.job).read_text(encoding='utf-8'))
    job = copy.deepcopy(job)
    job['mesh']['solver_kind'] = args.solver_kind
    if fd_port_settings:
        job['mesh'].setdefault('fd_port_settings', {}).update(fd_port_settings)
    # Reject configuration-file errors before creating an output folder or CST.
    fd_port_history = _fd_port_settings_history(job['mesh'])
    frequency_diagnostic = _prepare_mode_frequency(
        job, args.solver_kind, args.full, args.mode_frequency_ghz)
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
    if args.no_power_loss:
        job['mesh']['calculate_power_loss'] = False
    if args.ellipse_convention == 'full-axis':
        ellipse = next(operation for operation in job['antenna']['geometry']['operations']
                       if operation.get('op') == 'ellipse' and operation.get('name') == 'radiator')
        ellipse.update(center=[0, 'Gy+H1+g+Ry/2'], diameter_x='Rx', diameter_y='Ry')
        job['diagnostic_ellipse_convention'] = 'full-axis; no production recipe change'
    if args.adaptive:
        if not args.full or not 3 <= args.min_adapt_passes <= args.adapt_passes <= 10:
            raise ValueError('Adaptive pilot requires --full and 3..10 passes (minimum is 3)')
        job['mesh']['mesh_adaptation'] = True
    if not 0 < args.max_delta_s < 1 or args.export_points < 201:
        raise ValueError('Invalid convergence tolerance or export grid')
    label = args.label or (args.case + ('_full' if args.full else '') + ('_fine' if args.fine else ''))
    if Path(label).name != label or label in ('.', '..'):
        raise ValueError('label must be a single directory name')
    output = Path(args.output).resolve() / label
    port = job['antenna']['geometry']['ports'][0]
    if args.port_shield is not None:
        port['shield'] = args.port_shield
    if args.feed_boundary:
        job['antenna']['geometry']['boundaries']['ymin'] = 'open'
        port['on_boundary'] = True
    if args.air_clearance_mm is not None:
        if not args.feed_boundary or not 0 < args.air_clearance_mm < 100:
            raise ValueError('Explicit air clearance requires feed-boundary and 0..100 mm')
        margin = args.air_clearance_mm
        geometry = job['antenna']['geometry']
        for axis in ('x','y','z'):
            for side in ('min','max'):
                geometry['boundaries'][axis+side] = 'open'
        geometry['background'] = {'calculation_box': {
            'x': [f'-board_width/2-{margin}', f'board_width/2+{margin}'],
            'y': [0, f'board_length+{margin}'],
            'z': [-margin, f'substrate_thickness+metal_thickness+{margin}']}}
    if args.case != 'original':
        port['modes'] = 2
    if args.case == 'compact_two_modes':
        port['x'] = ['-1.5*(w0+2*g)', '1.5*(w0+2*g)']
        port['z'] = ['substrate_thickness-(w0+2*g)', 'substrate_thickness+metal_thickness+(w0+2*g)']
    if args.port_height_factor is not None:
        if args.port_height_factor <= 0:
            raise ValueError('Port height factor must be positive')
        port['z'] = [f'-{args.port_height_factor}*substrate_thickness',
                     f'(1+{args.port_height_factor})*substrate_thickness+metal_thickness']
    if args.port_width_scale is not None:
        if args.port_width_scale <= 0:
            raise ValueError('Port width scale must be positive')
        port['x'] = [f'-{args.port_width_scale}*board_width/2', f'{args.port_width_scale}*board_width/2']
    if args.cpw_width_factor is not None:
        if args.cpw_width_factor < 2:
            raise ValueError('CPW port width factor must be at least 2')
        port['x'] = [f'-{args.cpw_width_factor/2}*(w0+2*g)', f'{args.cpw_width_factor/2}*(w0+2*g)']
    if args.cpw_air_factor is not None:
        if args.cpw_air_factor < .5:
            raise ValueError('CPW air factor must be at least .5')
        port['z'] = [f'substrate_thickness-{args.cpw_air_factor}*(w0+2*g)',
                     f'substrate_thickness+metal_thickness+{args.cpw_air_factor}*(w0+2*g)']
    feed_fixture = _extend_cpw_feed(job, args.feed_extension_mm) if args.feed_extension_mm is not None else None
    if args.fine:
        for setting in ('lines_per_wavelength', 'minimum_step_number'):
            job['mesh'][setting] = round(job['mesh'][setting] * args.mesh_scale)
    source_design = {**job['antenna']['fixed'], **job['design']}
    physical_design = {k: v for k, v in source_design.items() if k != 'port_air_margin_factor'}
    output.mkdir(parents=True, exist_ok=False)
    report = {'case': label, 'mode_only': not args.full and not args.build_only, 'source_job': args.job,
              'build_only': args.build_only, 'solver_executed': False,
              'command_arguments': sys.argv[1:],
              'diagnostic_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'worker_sha256': hashlib.sha256((Path(__file__).resolve().parents[1]/'windows_cst_runner/cst_worker.py').read_bytes()).hexdigest(),
              'source_job_sha256': hashlib.sha256(Path(args.job).read_bytes()).hexdigest(),
              'complete_parameters': source_design, 'physical_parameters': physical_design,
              'complete_core_parameters': feed_fixture['complete_original_core_parameters'] if feed_fixture else source_design.copy(),
              'feed_fixture': feed_fixture,
              'diagnostic_physics_revision': job['antenna'].get('physics_revision'),
              'numerical_protocol_revision': 'fd_explicit_reference_plane_fixture_v1' if feed_fixture else None,
              'port': copy.deepcopy(port), 'yz_symmetry': args.yz_symmetry or 'none',
              'boundaries': copy.deepcopy(job['antenna']['geometry']['boundaries']),
              'background': copy.deepcopy(job['antenna']['geometry'].get('background')),
              'resolved_port_mm': {axis: [_evaluate(value, source_design) for value in port[axis]]
                                   for axis in ['x', 'y', 'z']},
              'normalization_ohm': 50, 'export_points': args.export_points,
              'reference_plane_distance_mm': _evaluate(port.get('reference_plane_distance', 0), source_design),
              'rf_reference_plane_y_mm': 0 if feed_fixture else None,
              'deembedding_does_not_certify_full_loss_removal': bool(feed_fixture),
              'mode_frequency_ghz': args.mode_frequency_ghz,
              'broadband_port': args.broadband_port,
              'solver_kind': args.solver_kind,
              'fd_port_settings': copy.deepcopy(job['mesh'].get('fd_port_settings')),
              'fd_port_settings_vba': fd_port_history,
              'diagnostic_mesh': copy.deepcopy(job['mesh']),
              'calculate_power_loss': not args.no_power_loss,
              'max_delta_s': args.max_delta_s if args.adaptive else None,
              **frequency_diagnostic}
    job['output_dir'] = str(output)
    job['frequency']['export_points'] = args.export_points
    (output / 'diagnostic_input.json').write_text(json.dumps(job, indent=2), encoding='utf-8')
    report['diagnostic_input_sha256'] = hashlib.sha256((output / 'diagnostic_input.json').read_bytes()).hexdigest()
    import cst.interface
    environment = cst.interface.DesignEnvironment.new()
    project = environment.new_mws()
    started = time.time()
    try:
        print('BUILDING', args.case, flush=True)
        _build_project(project, job)
        report['calculation_box'] = _verify_calculation_box(
            project, job['antenna']['geometry'], source_design, output)
        if args.yz_symmetry:
            project.model3d.add_to_history('Diagnostic excitation parity',
                                          'Boundary.Xsymmetry "' + args.yz_symmetry + '"')
        if args.mode_frequency_ghz is not None and args.solver_kind == 'td':
            factor = (args.mode_frequency_ghz-job['frequency']['start_ghz']) / (job['frequency']['stop_ghz']-job['frequency']['start_ghz'])
            if not 0 <= factor <= 1:
                raise ValueError('Mode frequency outside simulation band')
            project.model3d.add_to_history('Diagnostic mode frequency', 'Solver.SetModeFreqFactor ' + str(factor))
        if args.broadband_port:
            project.model3d.add_to_history('Diagnostic broadband port operator', 'Solver.WaveguidePortBroadband True')
        if args.solver_kind == 'fd-tet':
            project.model3d.add_to_history('Independent tetrahedral frequency-domain check', '\n'.join([
                'ChangeSolverType "HF Frequency Domain"',
                'With FDSolver',
                ' .Reset',
                ' .SetMethod "Tetrahedral", "General purpose"',
                ' .AccuracyTet 1e-8',
                ' .SetAllowFloatDirectSolver False',
                ' .Stimulation "All", "All"',
                ' .AutoNormImpedance True',
                ' .NormingImpedance 50',
                ' .CalcPowerLoss '+('False' if args.no_power_loss else 'True'),
                ' .MeshAdaptionTet ' + ('True' if args.adaptive else 'False'),
                ' .SetSweepThreshold "S-Parameters", 0.0001',
                ' .SweepErrorChecks 2',
                ' .SweepMinimumSamples 9',
                ' .SetNumberOfResultDataSamples ' + str(args.export_points),
                ' .UseDistributedComputing False',
                ' .ModesOnly ' + ('False' if args.full else 'True'),
                'End With',
            ]))
        if args.adaptive:
            project.model3d.add_to_history('Controlled diagnostic mesh adaptation', '\n'.join([
                'With MeshAdaption3D',
                # CST's transient hexahedral solver uses the "Time" settings;
                # HighFrequencyHex configures the frequency-domain solver.
                ' .SetType "' + ('Time' if args.solver_kind == 'td' else 'HighFrequencyTet') + '"',
                ' .SetAdaptionStrategy "' + ('Energy' if args.solver_kind == 'td' else 'ExpertSystem') + '"',
                ' .MinPasses '+str(args.min_adapt_passes),
                ' .MaxPasses ' + str(args.adapt_passes),
                ' .CellIncreaseFactor 0.5',
                ' .MaxDeltaS ' + str(args.max_delta_s),
                ' .NumberOfDeltaSChecks 2',
                ' .SetFrequencyRange False, 3.1, 10.6',
                ' .ClearStopCriteria',
                ' .AddSParameterStopCriterion False, 3.1, 10.6, ' + str(args.max_delta_s) + ', 2, True',
                'End With',
            ]))
            if args.solver_kind == 'td':
                project.model3d.add_to_history('Diagnostic time-domain port mesh accuracy', '\n'.join([
                    'Solver.AdaptivePortMeshing True',
                    'Solver.AccuracyAdaptivePortMeshing 1',
                    'Solver.PassesAdaptivePortMeshing 8',
                ]))
        if fd_port_history:
            # Apply after the diagnostic FDSolver.Reset and 3D stop-criterion
            # setup, so the requested optional settings cannot be reset away.
            project.model3d.add_to_history('Diagnostic FD port discretization', fd_port_history)
        project.model3d.add_to_history('Diagnostic solver settings', 'Solver.CalculateModesOnly ' + ('False' if args.full else 'True'))
        project.save(str(output / 'model.cst'), include_results=True)
        if args.build_only:
            report['status'] = 'geometry_saved_no_solver_run_no_training_data'
            print('SAVED BUILD ONLY', output, flush=True)
            return
        print('RUNNING FULL SOLVER' if args.full else 'RUNNING PORT MODES', flush=True)
        report['solver_executed'] = True
        result = project.model3d.run_solver()
        report['solver_return'] = str(result)
        project.save(include_results=True)
        if result is False:
            raise RuntimeError('CST solver returned False; inspect diagnostic log')
        if args.full:
            from cst.post_processing.s_parameters import export_touchstone
            export_touchstone(project, str(output / 'network'), impedance=50, format='RI', renormalize=True, n_samples=args.export_points)
            report['touchstone_files'] = [str(p) for p in output.glob('network.s*p')]
        import cst.results
        native = cst.results.ProjectFile(str(output / 'model.cst'), allow_interactive=True).get_3d()
        report['result_tree'] = native.get_tree_items()
        report['line_impedances'] = {}
        report['adaptive_results'] = {}
        report['port_mode_results'] = {}
        for key in report['result_tree']:
            if 'Line Impedance' in key:
                item = native.get_result_item(key)
                report['line_impedances'][key] = {'frequency': item.get_xdata(),
                                                'values': [str(v) for v in item.get_ydata()]}
            if 'Adaptive Meshing' in key:
                item = native.get_result_item(key)
                report['adaptive_results'][key] = {'x': item.get_xdata(),
                                                  'y': [str(v) for v in item.get_ydata()]}
            if any(name in key for name in ('Port Information\\Gamma', 'Port Information\\Distance (-40 dB)',
                                             'Port Information\\Effective Dielectric Constant',
                                             'Port Information\\Wave Impedance')):
                item = native.get_result_item(key)
                report['port_mode_results'][key] = {'frequency': item.get_xdata(),
                                                    'values': [str(v) for v in item.get_ydata()]}
        if args.solver_kind == 'fd-tet' and not args.full and args.mode_frequency_ghz is not None:
            frequencies = [float(value) for item in report['line_impedances'].values()
                           for value in item['frequency']]
            tolerance = 1e-6
            matched = bool(frequencies) and all(
                math.isfinite(value) and abs(value-args.mode_frequency_ghz) <= tolerance
                for value in frequencies)
            report['native_mode_frequency_verification'] = {
                'requested_ghz': args.mode_frequency_ghz,
                'actual_line_impedance_frequencies_ghz': frequencies,
                'absolute_tolerance_ghz': tolerance, 'passed': matched}
            if not matched:
                raise RuntimeError('FD native line impedance frequencies do not match the requested mode diagnostic')
        report['elapsed_seconds'] = time.time() - started
        print('SAVED', output, 'elapsed_seconds=', round(report['elapsed_seconds'], 2), flush=True)
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        report['elapsed_seconds'] = time.time()-started
        (output / 'diagnostic_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        project.close()
        environment.close()


if __name__ == '__main__':
    main()
