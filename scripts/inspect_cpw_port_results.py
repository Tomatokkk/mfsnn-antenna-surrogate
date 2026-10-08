"""Export saved CST port fields without running another solver."""
import argparse
import json
import time
from pathlib import Path

import cst.interface
import cst.results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project')
    parser.add_argument('--hold-seconds', type=int, default=0, help='Leave diagnostic project open for UI inspection')
    args = parser.parse_args()
    path = Path(args.project).resolve()
    results = cst.results.ProjectFile(str(path)).get_3d()
    data = {}
    for key in results.get_tree_items():
        if 'Line Impedance' in key:
            item = results.get_result_item(key)
            data[key] = {'x': item.get_xdata(), 'y': [str(v) for v in item.get_ydata()]}
    environment = cst.interface.DesignEnvironment.new()
    environment.set_quiet_mode(False)
    project = environment.open_project(str(path))
    try:
        project.activate()
        tree = project.model3d.get_tree_items()
        data['tree'] = tree
        print(json.dumps(data, indent=2), flush=True)
        for key in tree:
            if 'Port Modes' in key and key.rsplit('\\', 1)[-1] in ('e1', 'e2'):
                target = path.parent / (key.rsplit('\\', 1)[-1] + '_field.txt')
                project.model3d._execute_vba_code('Sub Main\nSelectTreeItem "' + key + '"\nDoEvents\nEnd Sub')
                time.sleep(1)
                code = '\n'.join([
                    'Sub Main',
                    'If Not SelectTreeItem("' + key + '") Then Err.Raise 1001, , "Missing mode"',
                    'With ASCIIExport', ' .Reset',
                    ' .FileName "' + str(target) + '"',
                    ' .Mode "FixedNumber"', ' .StepX 121', ' .StepY 1', ' .StepZ 121',
                    ' .Execute', 'End With', 'End Sub'])
                try:
                    project.model3d._execute_vba_code(code)
                    print('EXPORTED', target, flush=True)
                except RuntimeError as exc:
                    data.setdefault('export_errors', {})[key] = str(exc)
                image_path = target.with_suffix('.png')
                try:
                    project.model3d._execute_vba_code('Sub Main\nPlot.ExportImage "' + str(image_path) + '", 1200, 900\nEnd Sub')
                    print('IMAGE', image_path, flush=True)
                except RuntimeError as exc:
                    data.setdefault('image_errors', {})[key] = str(exc)
        (path.parent / 'port_results.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
        if args.hold_seconds:
            print('OPEN FOR UI INSPECTION', flush=True)
            time.sleep(args.hold_seconds)
    finally:
        project.close()
        environment.close()


if __name__ == '__main__':
    main()
