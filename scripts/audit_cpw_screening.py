"""Read-only historical CPW audit, saving evidence outside the source experiment."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.affine_domain import AffineDomain
from shared.em_validation import read_network, response_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    paths = {'initial': source/'results/sensitivity/fgsa_data_db7abb19ae603aa5/fgsa_manifest.csv',
             'reduced': source/'results/sensitivity/paper_20261011_130444/prescreen_manifest.csv'}
    report = {'read_only_source': str(source), 'target_band_ghz': [3.1, 10.6],
              'target_db': -30, 'historical_screening_threshold_db': -10, 'stages': {}, 'protected_sources': {}}
    for phase, manifest in paths.items():
        results = []
        for row in pd.read_csv(manifest).to_dict('records'):
            folder = source/'cst/jobs'/str(row['task_id'])
            job = json.loads((folder/'job.json').read_text(encoding='utf-8'))
            f, net = read_network(folder/'s11.s1p')
            curve = pd.read_csv(folder/'s11.csv')
            if len(curve) != len(f) or not np.array_equal(curve.frequency.to_numpy(), f):
                # Pandas default float parser can round the last bit; use a bounded comparison.
                if len(curve) != len(f) or not np.allclose(curve.frequency.to_numpy(), f, rtol=0, atol=1e-12):
                    raise ValueError('CSV frequency differs from native Touchstone')
            error = float(np.max(np.abs(curve.ReS11.to_numpy()+1j*curve.ImS11.to_numpy()-net[:, 0])))
            text = (folder/'model/Result/Model.log').read_text(encoding='utf-8', errors='replace')
            results.append({**response_metrics(f, net[:, 0]), 'task_id': row['task_id'],
                            'csv_native_max_delta': error,
                            'undefined_qtem_warning': 'Some (Q)TEM modes are not defined' in text,
                            'steady_state_met': 'Steady state energy criterion met' in text,
                            'mesh_adaptation': job['mesh']['mesh_adaptation']})
        report['stages'][phase] = {'count': len(results),
                                  'minus10_count': sum(r['worst_s11_db'] <= -10 for r in results),
                                  'minus30_count': sum(r['worst_s11_db'] <= -30 for r in results),
                                  'best_worst_s11_db': min(r['worst_s11_db'] for r in results),
                                  'median_worst_s11_db': float(np.median([r['worst_s11_db'] for r in results])),
                                  'max_csv_native_delta': max(r['csv_native_max_delta'] for r in results),
                                  'undefined_qtem_count': sum(r['undefined_qtem_warning'] for r in results),
                                  'time_stopped_count': sum(r['steady_state_met'] for r in results),
                                  'mesh_adaptation_count': sum(r['mesh_adaptation'] for r in results),
                                  'records': results}
    domain = AffineDomain.from_dict(json.loads((source/'results/sensitivity/paper_20261011_130444/reduced_domain.json').read_text()))
    for task in ['2210414958230dda', '096b737b730634c5']:
        path = source/'cst/jobs'/task/'job.json'
        job = json.loads(path.read_text())
        x = np.array([job['design'][name] for name in domain.names])
        projected = domain.decode(domain.encode(x, check=False))
        report['protected_sources'][task] = {'parameters': job['design'],
                                              'source_job_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                              'inside_old_domain': bool(domain.contains(x)),
                                              'normalized_l2_residual': float(np.linalg.norm((x-projected)/domain._scale))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError('Audit refuses to overwrite an existing report')
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: {name:value for name,value in v.items() if name != 'records'}
                      for k,v in report['stages'].items()}, indent=2))


if __name__ == '__main__':
    main()
