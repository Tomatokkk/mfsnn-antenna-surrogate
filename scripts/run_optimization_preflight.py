"""Isolated PSO smoke run with an existing WSL model; no CST auto-approval."""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.config import load_config
from windows_cst_runner.wsl_predictor import validate_model_config
from optimization.controller import OptimizationController
from optimization.optimizer import OptimizationSettings
from optimization.objective import S11ObjectiveConfig
from optimization.pso import PSOConfig
from optimization.surrogate import WSLPersistentSurrogate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    settings_path = Path.home() / 'AppData/Local/MFSNN-CST-Desktop/settings.json'
    backend = json.loads(settings_path.read_text(encoding='utf-8'))
    config = copy.deepcopy(load_config(args.config))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config['project']['workspace'] = str(output)
    surrogate = WSLPersistentSurrogate(
        distribution=backend['wsl_distribution'],
        project_dir=backend['wsl_project_dir'],
        model_path=backend['wsl_model_path'],
        python_path=backend['wsl_python_path'],
    )
    try:
        # This is a MODEL smoke run only. Use its original band and keep the
        # active workspace/configuration unchanged. CST diagnostics run apart.
        config['frequency'] = dict(surrogate.metadata['frequency'])
        validate_model_config(surrogate.metadata, config)
        names = surrogate.metadata['design_columns']
        baseline = {name: config['antenna']['parameters'][name]['value'] for name in names}
        settings = OptimizationSettings(
            parameter_bounds={name: tuple(surrogate.metadata['bounds'][name]) for name in names},
            baseline_parameters=baseline,
            objective=S11ObjectiveConfig(3.1, 10.6, -10.0),
            pso=PSOConfig(population_size=20, iterations=40, random_seed=42),
            evaluation_points=201,
            top_n=10,
        )
        controller = OptimizationController(config, surrogate, settings,
            event_callback=lambda event, payload: print(payload, flush=True) if event == 'log' else None)
        result = controller.run()
        manifest = {
            'scope': 'Existing four-parameter model smoke run; not a new sensitivity/training result',
            'result_directory': str(controller.output_dir),
            'parameters': result.best.parameters,
            'predicted_worst_s11_db': result.best.worst_s11_db,
            'baseline_predicted_worst_s11_db': result.baseline.worst_s11_db,
            'model_metadata': dict(surrogate.metadata),
        }
        (output / 'pilot_summary.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(json.dumps(manifest, indent=2), flush=True)
    finally:
        surrogate.close()


if __name__ == '__main__':
    main()
