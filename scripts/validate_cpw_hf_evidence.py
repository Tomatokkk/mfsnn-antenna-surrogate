"""Validate an already saved real CST project; never starts a solver."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.cst_evidence import validate_saved_cst_mesh

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    args = parser.parse_args()
    evidence = validate_saved_cst_mesh(args.project, {'max_delta_s': .001, 'band_ghz': [3.1, 10.6]})
    (args.project.parent/'independent_validation.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print(json.dumps({'approved': evidence['approved'], 'report_path': evidence['report_path']}))
