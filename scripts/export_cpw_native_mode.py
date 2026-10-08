"""Ask CST to read one explicit-frequency saved port field through Result3D."""
import argparse
from pathlib import Path
import cst.interface


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('project')
    args = parser.parse_args()
    path = Path(args.project).resolve()
    env = cst.interface.DesignEnvironment.new()
    project = env.open_project(str(path))
    try:
        for mode in (1, 2):
            output = path.parent / ('mode' + str(mode) + '_native.txt')
            code = '\n'.join([
                'Sub Main', 'Dim field As Object',
                'Set field = Result3D("Port1_e' + str(mode) + '[7].prt")',
                'Open "' + str(output) + '" For Output As #1',
                'Print #1, "length=";field.GetLength',
                'Print #1, "active=";field.GetActive',
                'Print #1, "nx=";field.GetNx',
                'Print #1, "ny=";field.GetNy',
                'Print #1, "nz=";field.GetNz',
                'Print #1, "frequency=";field.GetFrequency',
                'Close #1', 'End Sub'])
            try:
                project.model3d._execute_vba_code(code)
                print(output.read_text(), flush=True)
            except RuntimeError as exc:
                print(str(exc), flush=True)
    finally:
        project.close()
        env.close()


if __name__ == '__main__':
    main()
