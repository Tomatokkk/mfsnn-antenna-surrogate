"""Saved CST convergence evidence; standard library only for CST Python."""

import bisect
import csv
import json
import math
import re
import time
from pathlib import Path


def mesh_stop_evidence(model_log, output_log):
    """Distinguish initial single-frequency and final broadband stopping."""
    initial_limit = bool(re.search(r'maximum (?:number of )?(?:mesh adaptation )?passes|maximum number of adaptation', model_log, re.I))
    final_success = 'Desired accuracy limit reached, mesh adaptation stopped.' in output_log
    final_limit = 'Maximum number of passes reached, mesh adaptation stopped.' in output_log
    return {'any_initial_or_final_pass_limit': initial_limit or final_limit,
            'final_broadband_accuracy_reached': final_success and not final_limit,
            'maximum_passes_reached': final_limit or (initial_limit and not final_success)}


def _interpolate(frequency, values, point):
    index = bisect.bisect_left(frequency, point)
    if index == 0:
        return values[0]
    if index == len(frequency):
        return values[-1]
    fraction = (point-frequency[index-1])/(frequency[index]-frequency[index-1])
    return values[index-1]+fraction*(values[index]-values[index-1])


def maximum_complex_delta(first, second, band):
    """All native points and endpoints, with complex linear interpolation."""
    low, high = band
    for f, s in (first, second):
        if (len(f) != len(s) or len(f) < 3 or f[0] > low+1e-9 or f[-1] < high-1e-9
                or not all(math.isfinite(v) for v in f)
                or not all(math.isfinite(v.real) and math.isfinite(v.imag) for v in s)
                or any(b <= a for a, b in zip(f[:-1], f[1:]))):
            raise ValueError('Native mesh curves must be finite, increasing and cover the validation band')
    grid = sorted({low, high, *(f for f in first[0] if low < f < high),
                   *(f for f in second[0] if low < f < high)})
    return max(abs(_interpolate(*first, f)-_interpolate(*second, f)) for f in grid)


def validate_single_sweep_settings(settings):
    """Validate the deliberately weaker training-label gate before starting CST."""
    if (not isinstance(settings, dict)
            or set(settings) != {'mode', 'band_ghz', 'max_abs_s11'}
            or settings['mode'] != 'single_broadband_sweep'):
        raise ValueError('sampling_validation requires mode single_broadband_sweep, band_ghz and max_abs_s11')
    band = settings['band_ghz']
    limit = settings['max_abs_s11']
    if (not isinstance(band, (list, tuple)) or len(band) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in band)
            or not 0 < band[0] < band[1]
            or isinstance(limit, bool) or not isinstance(limit, (int, float))
            or not math.isfinite(limit) or limit <= 0):
        raise ValueError('Invalid finite sampling_validation frequency band or passivity tolerance')
    return {'mode': settings['mode'], 'band_ghz': list(map(float, band)), 'max_abs_s11': float(limit)}


def validate_single_sweep_saved_cst(project_path, settings, adaptation_settings=None):
    """Check one actual broadband sweep for sampling; never assert mesh convergence.

    This accepts initial single-frequency adaptation hitting its finite pass cap,
    records that fact, and cannot replace validate_saved_cst_mesh for final HF.
    Only the standard library and CST's own result reader are required.
    """
    settings = validate_single_sweep_settings(settings)
    import cst.results

    path = Path(project_path)
    logs = path.with_suffix('')/'Result'
    model_text = (logs/'Model.log').read_text(encoding='utf-8', errors='replace')
    output_text = (logs/'output.txt').read_text(encoding='utf-8', errors='replace')
    result = cst.results.ProjectFile(str(path), allow_interactive=True).get_3d()
    reflection = '1D Results\\S-Parameters\\S1,1'
    if reflection not in result.get_tree_items():
        raise ValueError('Single-sweep sampling requires the single even-mode S1,1 network')
    item = result.get_result_item(reflection)
    frequency = list(map(float, item.get_xdata()))
    values = list(map(complex, item.get_ydata()))
    references = list(map(complex, item.get_ref_imp_data()))
    finite = (len(frequency) == len(values) == len(references) and len(frequency) >= 3
        and all(math.isfinite(v) for v in frequency)
        and all(math.isfinite(v.real) and math.isfinite(v.imag) for v in values + references)
        and all(b > a for a, b in zip(frequency[:-1], frequency[1:])))
    real_positive_reference = finite and all(abs(z.imag) <= 1e-9 and z.real > 0 for z in references)
    reference_50 = real_positive_reference and all(abs(z.real-50.) <= 1e-9 for z in references)
    normalized = ([((z.real-50.)+(z.real+50.)*s)/((z.real+50.)+(z.real-50.)*s)
                   for s, z in zip(values, references)] if real_positive_reference else [])
    normalized_finite = bool(normalized) and all(math.isfinite(v.real) and math.isfinite(v.imag) for v in normalized)
    low, high = settings['band_ghz']
    covered = finite and frequency[0] <= low+1e-9 and frequency[-1] >= high-1e-9
    max_abs = max(map(abs, normalized)) if normalized_finite else None
    warning = any(value.lower() in (model_text+'\n'+output_text).lower() for value in (
        'Some (Q)TEM modes are not defined', 'At least one propagating mode is not considered'))
    sweeps = len(re.findall(r'Finished the general purpose interpolative broadband frequency sweep:', model_text, re.I))
    successes = len(re.findall(r'All broadband sweep convergence criteria have been satisfied', output_text, re.I))
    first_sweep_end = re.search(r'All broadband sweep convergence criteria have been satisfied', output_text, re.I)
    initial_text = output_text[:first_sweep_end.start()] if first_sweep_end else output_text
    initial_passes = [int(v) for v in re.findall(r'Adaptive mesh refinement pass\s+(\d+)', initial_text, re.I)]
    initial_delta = [float(v) for v in re.findall(r'All S-Parameters\s*=\s*([0-9.eE+-]+)', initial_text)]
    initial_cap = bool(re.search(r'Mesh adaptation terminated because the maximum number of passes is reached', initial_text, re.I))
    if adaptation_settings is None:
        job_path = path.parent/'job.json'
        adaptation_settings = (json.loads(job_path.read_text(encoding='utf-8')).get('mesh', {}).get('adaptation_settings', {})
                               if job_path.is_file() else {})
    delta_limit = adaptation_settings.get('max_delta_s')
    inner_criterion = (isinstance(delta_limit, (int, float)) and not isinstance(delta_limit, bool)
        and math.isfinite(delta_limit) and len(initial_delta) >= 2
        and all(math.isfinite(v) and 0 <= v <= delta_limit for v in initial_delta[-2:]) and not initial_cap)
    mesh_counts = re.findall(r'Number of mesh cells\s*:\s*([0-9,]+)', model_text)
    checks = {'finite_increasing_native_curve': bool(finite and normalized_finite),
        'complete_validation_band': bool(covered), 'native_reference_50_ohm': bool(reference_50),
        'passivity_with_declared_tolerance': max_abs is not None and max_abs <= settings['max_abs_s11'],
        'no_missing_or_undefined_mode_warning': not warning,
        'exactly_one_completed_broadband_sweep': sweeps == 1,
        'exactly_one_converged_frequency_interpolation': successes == 1}
    report = {'project': str(path), 'mode': settings['mode'], 'band_ghz': settings['band_ghz'],
        'approved': all(checks.values()), 'checks': checks, 'reference_ohm': 50,
        'native_reference_min_ohm': min((z.real for z in references), default=None) if finite else None,
        'native_reference_max_ohm': max((z.real for z in references), default=None) if finite else None,
        'native_frequency_points': len(frequency), 'max_abs_s11': max_abs,
        'max_abs_s11_limit': settings['max_abs_s11'], 'broadband_sweep_count': sweeps,
        'broadband_interpolation_success_count': successes,
        'mesh_cells': int(mesh_counts[-1].replace(',', '')) if mesh_counts else None,
        'initial_adaptation': {'requested_settings': adaptation_settings,
            'pass_count': max(initial_passes, default=0), 'delta_s': initial_delta,
            'maximum_passes_reached': initial_cap, 'inner_delta_criterion_met': bool(inner_criterion)},
        'mesh_convergence_proven': False, 'strict_error_bound_proven': False,
        'continuous_band_certified': False, 'final_hf_target_certified': False,
        'scope': 'training_sampling_label_only_not_final_converged_hf'}
    folder = path.parent/'single_sweep_sampling_evidence'
    if folder.exists():
        folder = path.parent/('single_sweep_sampling_evidence_'+str(time.time_ns()))
    folder.mkdir(exist_ok=False)
    if finite and normalized_finite:
        with (folder/'native_s11_50ohm.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['frequency', 'ReS11', 'ImS11', 'native_reference_ohm'])
            writer.writerows((f, s.real, s.imag, z.real) for f, s, z in zip(frequency, normalized, references))
    report_path = folder/'report.json'
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return report | {'report_path': str(report_path)}


def validate_saved_cst_mesh(project_path, settings):
    """Export one even-mode network and enforce the explicit FD HF gate.

    This is an engineering stopping check, not a rigorous error bound.
    A solver's successful return alone never passes this gate.
    """
    import cst.results

    threshold = float(settings['max_delta_s'])
    band = list(map(float, settings['band_ghz']))
    consecutive = int(settings.get('consecutive', 2))
    if (not math.isfinite(threshold) or not 0 < threshold < 1 or len(band) != 2
            or not all(math.isfinite(v) for v in band) or not 0 < band[0] < band[1]
            or consecutive < 2):
        raise ValueError('Invalid explicit electromagnetic mesh validation settings')
    path = Path(project_path)
    folder = path.parent/'native_mesh_history'
    if folder.exists():
        folder = path.parent/('native_mesh_history_'+str(time.time_ns()))
    folder.mkdir(exist_ok=False)
    result = cst.results.ProjectFile(str(path), allow_interactive=True).get_3d()
    reflection = '1D Results\\S-Parameters\\S1,1'
    names = result.get_tree_items()
    if reflection not in names:
        raise ValueError('HF validation requires the single even-mode S1,1 network')
    report = {'project': str(path), 'reference_ohm': 50, 'band_ghz': band,
              'threshold': threshold, 'consecutive_required': consecutive,
              'strict_error_bound_proven': False, 'runs': {}, 'adaptive_results': {}}
    curves = []
    for run in result.get_all_run_ids(max_mesh_passes_only=False):
        item = result.get_result_item(reflection, run_id=run)
        frequency = list(item.get_xdata())
        values, impedances = list(item.get_ydata()), list(item.get_ref_imp_data())
        if len(frequency) != len(values) or len(values) != len(impedances):
            raise ValueError('Native reference impedance grid mismatch')
        normalized = []
        for value, z in zip(values, impedances):
            if not math.isfinite(z.real) or not math.isfinite(z.imag) or abs(z.imag) > 1e-9 or z.real <= 0:
                raise ValueError('Native reference must be real positive for this wave convention')
            normalized.append(((z.real-50)+(z.real+50)*value)/((z.real+50)+(z.real-50)*value))
        filename = 'run_'+str(run)+'_50ohm.csv'
        with (folder/filename).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['frequency', 'ReS11', 'ImS11', 'native_reference_ohm'])
            writer.writerows((f, s.real, s.imag, z.real) for f, s, z in zip(frequency, normalized, impedances))
        parameters = item.get_parameter_combination()
        report['runs'][str(run)] = {'parameters': parameters, 'csv': filename,
            'reference_min_ohm': min(z.real for z in impedances),
            'reference_max_ohm': max(z.real for z in impedances)}
        if 'Mesh Pass' in parameters:
            curves.append((float(parameters['Mesh Pass']), (frequency, normalized)))
    for key in names:
        if 'Adaptive Meshing' in key:
            item = result.get_result_item(key)
            report['adaptive_results'][key] = {'x': item.get_xdata(), 'y': [str(v) for v in item.get_ydata()]}
    curves.sort(key=lambda v: v[0])
    passes = [v[0] for v in curves]
    if not passes or passes != list(range(1, len(passes)+1)):
        raise ValueError('Native broadband mesh pass sequence is incomplete')
    independent = [maximum_complex_delta(a[1], b[1], band) for a, b in zip(curves[:-1], curves[1:])]
    native = [float(complex(v).real) for v in report['adaptive_results'].get(
        '1D Results\\Adaptive Meshing\\Delta S', {}).get('y', [])]
    logs = path.with_suffix('')/'Result'
    model_text = (logs/'Model.log').read_text(encoding='utf-8', errors='replace')
    output_text = (logs/'output.txt').read_text(encoding='utf-8', errors='replace')
    text = model_text+'\n'+output_text
    stop = mesh_stop_evidence(model_text, output_text)
    native_ok = len(native) == len(passes)-1 and len(native) >= consecutive and all(
        math.isfinite(v) and 0 <= v <= threshold for v in native[-consecutive:])
    independent_ok = len(independent) >= consecutive and all(v <= threshold for v in independent[-consecutive:])
    warning = any(w in text for w in ('Some (Q)TEM modes are not defined',
                                     'At least one propagating mode is not considered'))
    report.update({'native_delta_s': native, 'independent_complex_delta_s': independent,
        'mesh_stop_evidence': stop, 'native_criterion_met': bool(native_ok),
        'independent_criterion_met': bool(independent_ok), 'missing_or_undefined_mode_warning': warning,
        'approved': bool(native_ok and independent_ok and stop['final_broadband_accuracy_reached']
                         and not stop['maximum_passes_reached'] and not warning)})
    report_path = folder/'history.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return {key: value for key, value in report.items() if key not in ('runs', 'adaptive_results')} | {
        'report_path': str(report_path)}
