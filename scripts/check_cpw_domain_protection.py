"""Replay the two historical good designs through the production domain fix.

This is a read-only replay of existing CST data, not a new EM validation or
permission to reuse historical labels with a changed numerical protocol.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sensitivity.fgsa import analyze_fgsa
from sensitivity.performance_domain import confine_domain
from shared.affine_domain import AffineDomain
from shared.constraints import design_validator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    previous = source/'results/sensitivity/paper_20261011_130444'
    metadata = json.loads((previous/'config.json').read_text(encoding='utf-8'))
    manifest = pd.read_csv(source/'results/sensitivity/fgsa_data_db7abb19ae603aa5/fgsa_manifest.csv')
    prescreen = pd.read_csv(previous/'prescreen_manifest.csv')
    names = list(metadata['bounds'])
    features = pd.read_csv(previous/'fgsa_response_vectors.csv').to_numpy(float)
    scores = features.max(axis=1)
    result = analyze_fgsa(manifest[names].to_numpy(float), features, metadata['bounds'],
                          metadata['settings']['threshold'], metadata['settings']['scaling'])
    old = AffineDomain.from_dict(json.loads((previous/'reduced_domain.json').read_text()))
    frequency = np.linspace(3.1, 10.6, metadata['settings']['response_points'])
    prescreen_scores = []
    for row in prescreen.itertuples():
        curve = pd.read_csv(source/'cst/jobs'/str(row.task_id)/'s11.csv')
        values = np.interp(frequency, curve.frequency, curve.ReS11)+1j*np.interp(frequency, curve.frequency, curve.ImS11)
        prescreen_scores.append(float((20*np.log10(abs(values))).max()))
    known_ids = ['2210414958230dda', '096b737b730634c5']
    known = np.asarray([[json.loads((source/'cst/jobs'/task/'job.json').read_text())['design'][name]
                         for name in names] for task in known_ids])
    report = {'scope': 'historical CST coordinate replay; does not certify EM accuracy',
              'old_dimensions': old.dimensions, 'old_known_points_inside': old.contains(known).tolist(),
              'target_results': {}, 'old_data_modified': False, 'em_accuracy_certified': False}
    for target in (-10., -30.):
        protected = scores <= target
        protected[np.argsort(scores, kind='stable')[:2]] = True
        points = manifest.loc[protected, names].to_numpy(float)
        reduced = result.space(protected_points=points)
        all_points = np.vstack((prescreen[names].to_numpy(float), points))
        all_scores = np.r_[prescreen_scores, scores[protected]]
        mask = np.r_[np.zeros(len(prescreen), dtype=bool), np.ones(len(points), dtype=bool)]
        final = confine_domain(reduced, all_points, all_scores, target=target, protected=mask)
        fresh, _ = final.space.sample(100, 20261017,
            validator=design_validator({'antenna': metadata['antenna']}))
        record = {'fgsa_spectral_dimensions': result.retained,
                  'protected_dimensions': reduced.dimensions,
                  'protected_task_ids': manifest.loc[protected, 'task_id'].tolist(),
                  'known_points_inside_reduced': reduced.contains(known).tolist(),
                  'known_points_inside_final': final.space.contains(known).tolist(),
                  'fresh_100_geometrically_feasible_and_in_domain': bool(final.space.contains(fresh).all()),
                  'pca_report': final.report, 'domain': final.space.to_dict()}
        if not all(record['known_points_inside_final']) or not record['fresh_100_geometrically_feasible_and_in_domain']:
            raise RuntimeError('Historical good-design protection failed')
        report['target_results'][str(target)] = record
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({key: {name: value for name, value in row.items() if name != 'domain'}
                      for key, row in report['target_results'].items()}, indent=2))


if __name__ == '__main__':
    main()
