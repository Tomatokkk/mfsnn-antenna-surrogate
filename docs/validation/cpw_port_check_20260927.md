# CPW port diagnostic — 2026-09-27

## Follow-up: completed full-wave comparisons

Five independent full-wave CST runs have now completed successfully. They use the SAME representative geometry listed below, 2–12 GHz simulation, 201 exported samples, and 50-ohm renormalization. The evaluation band is 3.1–10.6 GHz. This representative geometry is not an optimized design.

| Case | Mesh cells | Worst in-band S11 (dB) | Meets -10 dB over entire band |
|---|---:|---:|---|
| Original port, one mode | 356,212 | -6.5234 | No |
| Original port, two modes | 356,212 | -6.5220 | No |
| Compact port, two modes | 262,472 | -7.5620 | No |
| Original port, two modes, mesh settings scaled 1.4 | 839,040 | -6.8344 | No |
| Original port, two modes, mesh settings scaled 2.0 | 2,371,976 | -7.1845 | No |

### Findings supported by these runs

- Adding a second mode while retaining the original port and mesh changes the S11 curve by at most 0.02587 dB in-band. Complex-S11 RMSE is 0.00018798. Worst in-band S11 changes by only 0.00137 dB. The missing-mode warning is NOT the main explanation for poor broadband matching in this representative case. This conclusion does not establish mode identity or apply automatically to every parameter combination.
- Reducing port width AND height changes complex-S11 RMSE by 0.10235 and in-band dB RMSE by 4.7485 dB. The largest dB difference is 20.5916 dB near a deep dip. This test changes two port dimensions together; it does not isolate their effects or validate the compact port.
- Refining the original port's mesh from 356,212 to 839,040 cells gives complex-S11 RMSE 0.02260 and dB RMSE 1.14936. Refining again to 2,371,976 cells gives complex-S11 RMSE 0.04619 and dB RMSE 2.30161 relative to the previous level. Differences do not decrease in this sequence. Numerical convergence has NOT been demonstrated. Larger cell count is not evidence that the result is the exact physical response.
- The compact case has a -43.93 dB minimum but a -7.56 dB worst value in-band. It still does not meet the broadband target. Do not use the deepest resonance alone as the acceptance criterion.
- Two-mode CST exports `network.s2p`, with mode 1 assigned to Touchstone port 1 and mode 2 assigned to Touchstone port 2. The application worker's current `.s1p` expectation is not compatible with a simple global change to two modes. The diagnostic parser explicitly checks GHZ/RI headers and row dimensions, and takes the mode-1 reflection from the first complex entry. Application export was NOT changed.
- Inspecting native port fields remains incomplete. Both ASCII plotting export and a direct `Result3D` read were attempted; CST explicitly rejects loading `.prt` port fields through `Result3D` with “results on ports are not supported.” Port impedance/log/S-parameter data are available, but no verified port-field image was obtained.

### Decision

Do not approve the current settings as a numerically converged HF baseline for a new sensitivity/training campaign. There is no evidence here that the overall antenna topology is wrong. The representative design is not broadband-matched, and port-size independence plus HF mesh convergence need further work. Do not overwrite old training data or declare them invalid solely from this diagnostic.

Before approval, establish the intended port mode, compare independently varied port dimensions, and run controlled mesh convergence/adaptation with an explicit S11 error criterion. Keep the selected excitation, normalization, frequency grid and geometry fixed in those comparisons. Verify convergence at a representative geometry and at screening-domain extremes; one central design does not validate the full domain.

Artifacts in the D-drive diagnostic root: `fullwave_summary.json`, `s11_diagnostic_comparison.png`, each case's `diagnostic_s11.csv`, full Touchstone network, `diagnostic_input.json`, `diagnostic_report.json`, and CST solver logs. Regenerate the summary with the project virtual environment's Python and `scripts/summarize_cpw_diagnostics.py`.

## Scope

Actual CST Studio Suite 2025 port-mode-only calculations, not a fake simulator.
Source: `D:\KJJproject\ann_cpw_20260927\cst\jobs\preview_2f9a1e798103a3ad\job.json`.
Results: `D:\KJJproject\ann_cpw_20260927\results\port_diagnostics_20260927`.
The original preview, active configuration, campaign datasets and application code were not changed.
The initial check below ran port modes only; the follow-up above ran five full-wave comparisons. No Morris batch was run.

## Conditions and observed results

Representative geometry: Rx=Ry=10.25, Gx=Gy=8.5, H1=7, w1=3, w0=1.6, g=0.3 mm.
Simulation band: 2–12 GHz. Port-mode calculation frequency: 7 GHz.
All three isolated cases returned solver success.

| Diagnostic case | Port X extent (mm) | Port Z extent (mm) | Defined modes | Final line impedances at 7 GHz (ohm, rounded) |
|---|---|---|---|---|
| original | -15.5 to 15.5 | -6.4 to 8.035 | 1 | Mode 1: 54.5; internally detected mode 2: 117 |
| original_two_modes | -15.5 to 15.5 | -6.4 to 8.035 | 2 | Mode 1: 54.5455; mode 2: 116.5630 |
| compact_two_modes | -3.3 to 3.3 | -0.6 to 3.835 | 2 | Mode 1: 57.0; mode 2: 177 |

The original case explicitly warns that some QTEM modes are not defined and will be absorbed automatically in the time-domain calculation, potentially making energy balance inaccurate. That warning does not appear in either two-mode diagnostic log. This establishes an unresolved modeling risk, NOT that all previous S11 results are wrong.

The compact port is a diagnostic alternative, not a validated replacement. Both its width and height differ from the original; these three tests are not a port-size convergence study. Near-50-ohm line impedance alone does not establish antenna matching or identify the intended CPW excitation.

## Limitations / required next validation

1. Port-field ASCII export failed with “ASCII export option is not available for the current view (0)”. Exported `e1_field.png` and `e2_field.png` show geometry, NOT verified field distributions. Do not use them as mode-validation evidence.
2. Mode identity, high-frequency port behavior, full-band S11, and port-size/mesh convergence remain unverified.
3. Before changing the campaign to two modes, audit modal excitation and Touchstone export/parsing. The current worker expects a `.s1p` file and a single complex response; a multimode calculation cannot be assumed compatible without testing.
4. Run isolated representative full-wave comparisons after choosing and verifying the intended feed mode. Then validate LF/HF consistency before collecting the Morris screening dataset.
5. No claim of achieving -10 dB broadband matching, sensitivity-ranking validity, or paper reproduction follows from these port-only calculations.

Reference: installed CST 2025 help, `Online Help/mergedProjects/3D/special_overview/special_overview_waveguideover.htm`, Coplanar Lines. It describes two fundamental modes without symmetry, mode-order dependence on geometry/frequency, and port-size tradeoffs.

## Reproducibility

Run `scripts/diagnose_cpw_port.py` with CST's bundled Python, the source job, a NEW diagnostic output directory, and `--case original`, `original_two_modes`, or `compact_two_modes`. It refuses to overwrite an existing case directory. Geometry and mesh reuse the application's `_build_project`; only diagnostic port settings and `CalculateModesOnly` differ. Diagnostic artifacts must never be imported as training samples.
