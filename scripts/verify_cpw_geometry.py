"""Build isolated CPW pilot models and test native CAD volumes/connectivity."""

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windows_cst_runner.cst_worker import _build_project
from shared.constraints import design_validator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--exact', action='store_true',
                        help='Verify the complete source design without replacing any parameter')
    args = parser.parse_args()
    job = json.loads(Path(args.job).read_text(encoding='utf-8'))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cases = {
        'representative': dict(Rx=10.25, Ry=10.25, Gx=8.5, Gy=8.5, H1=7, w1=3, w0=1.6, g=.3),
        'small_extreme': dict(Rx=5, Ry=5, Gx=6, Gy=6, H1=5.5, w1=2, w0=1.2, g=.15),
        'large_feasible': dict(Rx=15.5, Ry=12, Gx=11, Gy=8, H1=8.5, w1=4, w0=2, g=.55),
    }
    if args.exact:
        cases = {job['task_id']: copy.deepcopy(job['design'])}
    import cst.interface
    environment = cst.interface.DesignEnvironment.new()
    report = {}
    try:
        for name, design in cases.items():
            case = output / name
            case.mkdir()
            current = copy.deepcopy(job)
            current['design'] = {**job['design'], **design}
            validator = design_validator({'antenna': current['antenna']})
            if validator and not validator(design):
                raise ValueError('Invalid pilot geometry: ' + name)
            parameters = {**current['antenna']['fixed'], **design}
            project = environment.new_mws()
            try:
                _build_project(project, current)
                z = parameters['substrate_thickness'] + .5 * parameters['metal_thickness']
                rows = [
                    'Sub Main', 'Dim f As Integer', 'f = FreeFile',
                    'Open "' + str(case / 'native_cad_checks.csv') + '" For Output As #f',
                    'Print #f, "key,value"',
                    'Print #f, "shape_count," & CStr(Solid.GetNumberOfShapes)',
                ]
                for shape in ('substrate', 'left_ground', 'right_ground', 'feed_strip'):
                    rows.append('Print #f, "volume_' + shape + '," & CStr(Solid.GetVolume("antenna:' + shape + '"))')
                rows.append('Print #f, "separate_radiator_exists," & CStr(Solid.DoesExist("antenna:radiator"))')
                checks = {
                    'feed_center_inside': (0, design['Gy'] / 2, z, 'feed_strip'),
                    'radiator_center_inside': (0, design['Gy'] + design['H1'] + design['g'] + design['Ry'], z, 'feed_strip'),
                    'feed_radiator_overlap_inside': (0, design['Gy'] + design['H1'] + design['g'] + parameters['connection_overlap'] / 2, z, 'feed_strip'),
                    'gap_outside_feed': (design['w0']/2 + design['g']/2, design['Gy']/2, z, 'feed_strip'),
                    'gap_outside_ground': (design['w0']/2 + design['g']/2, design['Gy']/2, z, 'right_ground'),
                }
                for key, (x, y, zz, shape) in checks.items():
                    rows.append(f'Print #f, "{key}," & CStr(Solid.IsPointInsideShape({x:.12g}, {y:.12g}, {zz:.12g}, "antenna:{shape}"))')
                rows.extend(['Close #f', 'End Sub'])
                project.model3d._execute_vba_code('\n'.join(rows))
                with (case / 'native_cad_checks.csv').open(newline='') as handle:
                    native = {row['key']: row['value'] for row in csv.DictReader(handle)}
                expected_substrate = parameters['board_width'] * parameters['board_length'] * parameters['substrate_thickness']
                expected_ground = (design['Gx'] * (design['Gy'] + design['H1']) - .5*design['w1']*design['H1']) * parameters['metal_thickness']
                tests = {
                    'exactly_four_solids': int(native['shape_count']) == 4,
                    'substrate_volume': math.isclose(float(native['volume_substrate']), expected_substrate, rel_tol=1e-7),
                    'left_ground_volume': math.isclose(float(native['volume_left_ground']), expected_ground, rel_tol=1e-7),
                    'right_ground_volume': math.isclose(float(native['volume_right_ground']), expected_ground, rel_tol=1e-7),
                    'union_removed_radiator': native['separate_radiator_exists'] in ('False', '0'),
                    'metal_union_positive': float(native['volume_feed_strip']) > 0,
                }
                tests.update({key: native[key] in (('False', '0') if key.startswith('gap_') else ('True', '-1', '1')) for key in checks})
                report[name] = {'parameters': parameters, 'native': native, 'checks': tests, 'passed': all(tests.values())}
                project.save(str(case / 'model.cst'), include_results=True)
                print(name, 'PASS' if all(tests.values()) else 'FAIL', tests, flush=True)
            finally:
                project.close()
    finally:
        environment.close()
        (output / 'geometry_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return 0 if len(report) == len(cases) and all(case['passed'] for case in report.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
