"""Summarize independently computed CST diagnostic Touchstone curves."""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_network(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    header = next(line.upper() for line in lines if line.startswith('#'))
    if not all(token in header.split() for token in ('GHZ', 'RI', 'S')):
        raise ValueError('Diagnostics expect GHZ S RI Touchstone output')
    ports = int(re.fullmatch(r'.*\.s(\d+)p', str(path), re.IGNORECASE).group(1))
    values = np.loadtxt(path, comments=['!', '#'])
    if values.ndim != 2 or values.shape[1] != 1 + 2 * ports * ports:
        raise ValueError('Unexpected Touchstone row shape')
    if not np.isfinite(values).all() or not np.all(np.diff(values[:, 0]) > 0):
        raise ValueError('Invalid diagnostic network data')
    return values[:, 0], values[:, 1] + 1j * values[:, 2], values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    curves = {}
    summary = {'band_ghz': [3.1, 10.6], 'reference_design_is_not_optimized': True, 'cases': {}, 'comparisons': {}}
    for directory in root.iterdir():
        files = list(directory.glob('network.s*p')) if directory.is_dir() else []
        if len(files) != 1:
            continue
        frequency, s11, network = read_network(files[0])
        mask = (frequency >= 3.1 - 1e-10) & (frequency <= 10.6 + 1e-10)
        db = 20 * np.log10(np.maximum(np.abs(s11), 1e-15))
        curves[directory.name] = (frequency, s11, db)
        log = (directory / 'model/Result/Model.log').read_text(encoding='utf-8', errors='replace')
        mesh = re.findall(r'Number of mesh cells:\s*([0-9,]+)', log)
        case = {'worst_s11_db': float(db[mask].max()), 'minimum_s11_db': float(db[mask].min()),
                'worst_frequency_ghz': float(frequency[mask][np.argmax(db[mask])]),
                'mesh_cells': int(mesh[-1].replace(',', '')) if mesh else None,
                'solver_success': 'Steady state energy criterion met' in log,
                'missing_qtem_warning': 'Some (Q)TEM modes are not defined' in log,
                'passes_minus10_entire_band': bool(np.all(db[mask] <= -10))}
        if network.shape[1] == 9:
            case['maximum_mode_conversion_db'] = float((20*np.log10(np.maximum(np.hypot(network[mask, 3], network[mask, 4]), 1e-15))).max())
        summary['cases'][directory.name] = case
        np.savetxt(directory / 'diagnostic_s11.csv', np.column_stack((frequency, s11.real, s11.imag, db)),
                   delimiter=',', header='frequency_GHz,ReS11,ImS11,S11_dB', comments='')
    pairs = [('original_full', 'original_two_modes_full'),
             ('original_two_modes_full', 'compact_two_modes_full'),
             ('original_two_modes_full', 'original_two_modes_full_fine'),
             ('original_two_modes_full_fine', 'original_two_modes_full_finer')]
    for first, second in pairs:
        if first not in curves or second not in curves:
            continue
        fa, sa, da = curves[first]
        fb, sb, db = curves[second]
        if not np.allclose(fa, fb, rtol=0, atol=1e-10):
            raise ValueError('Diagnostic frequency grids differ')
        mask = (fa >= 3.1 - 1e-10) & (fa <= 10.6 + 1e-10)
        summary['comparisons'][first + '__' + second] = {
            'complex_rmse': float(np.sqrt(np.mean(abs(sa[mask]-sb[mask])**2))),
            'db_rmse': float(np.sqrt(np.mean((da[mask]-db[mask])**2))),
            'maximum_db_difference': float(np.max(abs(da[mask]-db[mask]))),
            'worst_s11_difference_db': float(db[mask].max()-da[mask].max())}
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    labels = {'original_full': 'Original port, 1 mode', 'original_two_modes_full': 'Original port, 2 modes',
              'compact_two_modes_full': 'Compact port, 2 modes', 'original_two_modes_full_fine': 'Original port, refined mesh',
              'original_two_modes_full_finer': 'Original port, further refined mesh'}
    for key, (frequency, _, db) in curves.items():
        ax.plot(frequency, db, label=labels.get(key, key), linewidth=1.4)
    ax.axhline(-10, color='black', linestyle='--', label='-10 dB target')
    ax.axvspan(3.1, 10.6, alpha=.06, color='green')
    ax.set(xlabel='Frequency (GHz)', ylabel='S11 (dB)', xlim=(2, 12),
           title='CST diagnostic comparison: identical CPW geometry, 50-ohm normalization')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.savefig(root / 's11_diagnostic_comparison.png', dpi=180)
    plt.close(fig)
    (root / 'fullwave_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
