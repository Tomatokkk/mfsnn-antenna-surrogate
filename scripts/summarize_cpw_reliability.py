"""Summarize isolated real CST checks; never imports diagnostics into training."""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.em_validation import read_network, response_metrics, compare_responses, assess_mesh, mesh_stop_evidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--target-db', type=float, default=-30.)
    parser.add_argument('--target-is-reference', action='store_true')
    parser.add_argument('--acceptance-delta-s', type=float, default=.001,
                        help='Independent engineering mesh criterion; separate from a tighter solver stopping tolerance')
    args = parser.parse_args()
    if not np.isfinite(args.acceptance_delta_s) or not 0 < args.acceptance_delta_s < 1:
        parser.error('acceptance-delta-s must be a finite value between zero and one')
    root = args.root.resolve()
    if not np.isfinite(args.target_db):
        parser.error('target-db must be finite')
    summary = {'target_band_ghz': [3.1, 10.6], 'target_db': args.target_db,
               'target_is_hard_constraint': not args.target_is_reference,
               'normalization_ohm': 50, 'global_optimality_proven': False,
               'reliable_physics_approved': False, 'mesh_acceptance_delta_s': args.acceptance_delta_s,
               'cases': {}, 'geometry': {}, 'incomplete_or_stopped_cases': {}}
    for report in root.glob('geometry_*/geometry_report.json'):
        summary['geometry'].update(json.loads(report.read_text(encoding='utf-8')))
    for point, task in [('0054', '2210414958230dda'), ('0059', '096b737b730634c5')]:
        old = args.source_root/'cst'/'jobs'/task
        f0, n0 = read_network(old/'s11.s1p')
        original = json.loads((old/'job.json').read_text(encoding='utf-8'))
        summary['cases']['old_'+point] = {**response_metrics(f0, n0[:, 0], args.target_db),
                                        'complete_parameters': original['design'],
                                        'mesh_convergence_demonstrated': False}
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        ax.plot(f0, 20*np.log10(np.maximum(abs(n0[:, 0]), 1e-15)), '--', label='Original one-mode HF (unconverged)')
        for directory in sorted(root.glob('point'+point+'_*')):
            controlled_stop = directory/'controlled_stop.json'
            report_path = directory/'diagnostic_report.json'
            if controlled_stop.exists() or not report_path.exists():
                summary['incomplete_or_stopped_cases'][directory.name] = {
                    'controlled_stop_requested': controlled_stop.exists(),
                    'final_report_exists': report_path.exists(),
                    'approved_for_training': False}
                continue
            paths = list(directory.glob('network.s*p'))
            if len(paths) != 1:
                continue
            f, network = read_network(paths[0])
            s11 = network[:, 0]
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report.get('error') or report.get('solver_return') == 'False':
                summary['incomplete_or_stopped_cases'][directory.name] = {
                    'error': report.get('error'), 'solver_return': report.get('solver_return'),
                    'approved_for_training': False}
                continue
            job = json.loads((directory/'diagnostic_input.json').read_text(encoding='utf-8'))
            log = directory/'model'/'Result'/'Model.log'
            text = log.read_text(encoding='utf-8', errors='replace') if log.exists() else ''
            output_log = directory/'model'/'Result'/'output.txt'
            output_text = ''
            if output_log.exists():
                output_text = output_log.read_text(encoding='utf-8', errors='replace')
            stop = mesh_stop_evidence(text, output_text)
            text += '\n'+output_text
            delta = report.get('adaptive_results', {}).get('1D Results\\Adaptive Meshing\\Delta S', {}).get('y', [])
            native_history = directory/'native_mesh_history/history.json'
            independent_delta = []
            if native_history.exists():
                history = json.loads(native_history.read_text())
                runs = sorted((v['parameters'].get('Mesh Pass'), v['csv']) for v in history['runs'].values()
                              if 'Mesh Pass' in v['parameters'])
                previous = None
                for _, filename in runs:
                    data = np.genfromtxt(native_history.parent/filename, delimiter=',', names=True)
                    if data.ndim == 0 or data['frequency'][0] > 3.1 or data['frequency'][-1] < 10.6:
                        previous = None
                        continue
                    current = (data['frequency'], data['ReS11']+1j*data['ImS11'])
                    if previous is not None:
                        independent_delta.append(compare_responses(previous, current)['max_complex_delta'])
                    previous = current
            if not delta and native_history.exists():
                delta = json.loads(native_history.read_text())['adaptive_results'].get('1D Results\\Adaptive Meshing\\Delta S', {}).get('y', [])
            delta = [float(complex(v).real) for v in delta]
            row = {**response_metrics(f, s11, args.target_db), 'parameters': job['design'],
                   'source_job_sha256': report.get('source_job_sha256'),
                   'port': report['port'], 'yz_symmetry': report['yz_symmetry'],
                   'boundaries': report.get('boundaries', job['antenna']['geometry']['boundaries']),
                   'broadband_port': report.get('broadband_port', False),
                   'solver_kind': report.get('solver_kind', 'td'),
                   'mesh': job['mesh'], 'line_impedances': report.get('line_impedances', {}),
                   'elapsed_seconds': report.get('elapsed_seconds'),
                   'steady_state_met': 'Steady state energy criterion met' in text,
                   'undefined_qtem_warning': 'Some (Q)TEM modes are not defined' in text,
                   'unconsidered_propagating_mode_warning': 'At least one propagating mode is not considered' in text,
                   'solver_requested_delta_s': report.get('max_delta_s'),
                   'mesh_stop_evidence': stop,
                   'mesh_evidence': assess_mesh(delta, args.acceptance_delta_s,
                                                maximum_passes_reached=stop['maximum_passes_reached'], independent_delta_s=independent_delta),
                   'difference_from_old_unconverged': compare_responses((f0, n0[:, 0]), (f, s11))}
            cells = re.findall(r'Number of mesh cells:\s*([0-9,]+)', text)
            row['mesh_cells_by_run'] = [int(v.replace(',', '')) for v in cells]
            if network.shape[1] == 4:
                row['max_mode_conversion_s21'] = float(abs(network[(f >= 3.1) & (f <= 10.6), 1]).max())
            with (directory/'diagnostic_s11.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle)
                writer.writerow(['frequency_GHz', 'ReS11', 'ImS11', 'S11_dB'])
                writer.writerows(zip(f, s11.real, s11.imag, 20*np.log10(np.maximum(abs(s11), 1e-15))))
            summary['cases'][directory.name] = row
            ax.plot(f, 20*np.log10(np.maximum(abs(s11), 1e-15)), label=directory.name.replace('point'+point+'_', ''))
        ax.axhline(args.target_db, color='black', linestyle=':',
                   label=f'Whole-band {args.target_db:g} dB '+('reference' if args.target_is_reference else 'target'))
        ax.axhline(-10, color='gray', linestyle=':', label='-10 dB reference')
        ax.set(xlim=(3.1, 10.6), xlabel='Frequency / GHz', ylabel='S11 / dB',
               title='Complete structure '+point+': real CST, 50 ohms')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.savefig(root/('comparison_'+point+'.png'), dpi=160)
        plt.close(fig)
    (root/'reliability_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for name, row in summary['cases'].items():
        evidence = row.get('mesh_evidence', {})
        native = evidence.get('native_delta_s', [])
        independent = evidence.get('independent_complex_delta_s', [])
        if native:
            ax.semilogy(np.arange(2, len(native)+2), native, 'o-', label=name+' native')
        if independent:
            ax.semilogy(np.arange(2, len(independent)+2), independent, 's--', label=name+' independent 50-ohm complex')
    ax.axhline(args.acceptance_delta_s, color='black', linestyle=':',
               label=f'Required delta = {args.acceptance_delta_s:g}, twice consecutively')
    ax.set(xlabel='Mesh pass', ylabel='S11 difference', title='Mesh evidence: native and independent curves')
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    fig.savefig(root/'mesh_convergence_evidence.png', dpi=160)
    plt.close(fig)
    print(json.dumps({name: {key: row.get(key) for key in ['worst_s11_db', 'minimum_s11_db',
                        'undefined_qtem_warning', 'mesh_evidence']} for name, row in summary['cases'].items()}, indent=2))


if __name__ == '__main__':
    main()
