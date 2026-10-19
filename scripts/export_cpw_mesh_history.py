"""Read saved CST one-mode mesh passes and independently renormalize to 50 ohms."""
import argparse
import csv
import json
from pathlib import Path
import cst.results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    args = parser.parse_args()
    path = args.project.resolve()
    folder = path.parent/'native_mesh_history'
    folder.mkdir(exist_ok=False)
    results = cst.results.ProjectFile(str(path)).get_3d()
    names = results.get_tree_items()
    reflection = '1D Results\\S-Parameters\\S1,1'
    if reflection not in names:
        raise ValueError('Independent renormalization supports the single even-mode network only')
    report = {'project': str(path), 'reference_ohm': 50, 'runs': {}, 'adaptive_results': {}}
    for run in results.get_all_run_ids(max_mesh_passes_only=False):
        item = results.get_result_item(reflection, run_id=run)
        f, s, z = item.get_xdata(), item.get_ydata(), item.get_ref_imp_data()
        if len(f) != len(s) or len(z) != len(s):
            raise ValueError('Native reference impedance grid mismatch')
        normalized = []
        for value, impedance in zip(s, z):
            if abs(impedance.imag) > 1e-9 or impedance.real <= 0:
                raise ValueError('Complex reference requires another wave convention')
            reference = impedance.real
            normalized.append(((reference-50)+(reference+50)*value)/((reference+50)+(reference-50)*value))
        filename = folder/('run_'+str(run)+'_50ohm.csv')
        with filename.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['frequency', 'ReS11', 'ImS11', 'native_reference_ohm'])
            writer.writerows((ff, ss.real, ss.imag, zz.real) for ff, ss, zz in zip(f, normalized, z))
        report['runs'][str(run)] = {'parameters': item.get_parameter_combination(),
                                   'csv': filename.name, 'reference_min_ohm': min(v.real for v in z),
                                   'reference_max_ohm': max(v.real for v in z)}
    for key in names:
        if 'Adaptive Meshing' in key:
            item = results.get_result_item(key)
            report['adaptive_results'][key] = {'x': item.get_xdata(), 'y': [str(v) for v in item.get_ydata()]}
    (folder/'history.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'runs': report['runs'], 'adaptive_results': report['adaptive_results']}, indent=2))


if __name__ == '__main__':
    main()
