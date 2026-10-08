"""Report real CST pilots separately from surrogate predictions and convergence."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


def network_curve(path):
    rows = []
    header = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("!", 1)[0].strip()
        if line.startswith("#"):
            header = line.upper().split()
        elif line:
            row = [float(value) for value in line.split()]
            if len(row) != 9 or not all(math.isfinite(value) for value in row):
                raise ValueError("Expected finite two-mode RI Touchstone rows")
            rows.append(row)
    if header is None or not all(token in header for token in ("GHZ", "S", "RI")):
        raise ValueError("Expected GHZ S RI header")
    if len(rows) < 2 or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("Invalid frequency grid")
    return [(row[0], row[1], row[2], 20*math.log10(max(math.hypot(row[1], row[2]), 1e-15))) for row in rows]


def native_results(root):
    import cst.results
    records = {}
    for directory in root.iterdir():
        if not (directory / "network.s2p").exists():
            continue
        project = cst.results.ProjectFile(str(directory / "model.cst")).get_3d()
        results = {}
        for tree_path in project.get_tree_items():
            if "Adaptive Meshing" not in tree_path and "Line Impedance" not in tree_path:
                continue
            try:
                item = project.get_result_item(tree_path)
                results[tree_path] = {"x": item.get_xdata(), "y": [str(value) for value in item.get_ydata()]}
            except Exception as error:
                results[tree_path] = {"error": str(error)}
        records[directory.name] = results
    (root / "native_convergence.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.native_only:
        native_results(root)
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    native_path = root / "native_convergence.json"
    native = json.loads(native_path.read_text(encoding="utf-8")) if native_path.exists() else {}
    summary = {"band_ghz": [3.1, 10.6], "target_db": -10, "global_optimality_proven": False, "cases": {}}
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for name, label in [("paper_reference_strict", "CST: reference, default mesh stopping"),
                        ("pso_candidate_strict", "CST: PSO candidate, default mesh stopping"),
                        ("paper_reference_full_axis", "CST: reference, Rx/Ry interpreted as full axes"),
                        ("pso_candidate_time_convergence", "CST: PSO candidate, controlled time-domain mesh")]:
        directory = root / name
        if not (directory / "network.s2p").exists():
            continue
        curve = network_curve(directory / "network.s2p")
        band = [row for row in curve if 3.1-1e-9 <= row[0] <= 10.6+1e-9]
        if curve[0][0] > 3.1 or curve[-1][0] < 10.6 or not band:
            raise ValueError("Target band not covered")
        worst = max(band, key=lambda row: row[3])
        report = json.loads((directory / "diagnostic_report.json").read_text(encoding="utf-8"))
        job = json.loads((directory / "diagnostic_input.json").read_text(encoding="utf-8"))
        delta = native.get(name, {}).get("1D Results\\Adaptive Meshing\\Delta S", {}).get("y", [])
        summary["cases"][name] = {"parameters": job["design"], "worst_s11_db": worst[3],
            "ellipse_convention": job.get("diagnostic_ellipse_convention", "semi-axis, current production recipe"),
            "worst_frequency_ghz": worst[0], "minimum_s11_db": min(row[3] for row in band),
            "passes_target_on_exported_grid": worst[3] <= -10, "solver_seconds": report["elapsed_seconds"],
            "native_delta_s": delta,
            "requested_delta_s_0_005_met": bool(delta) and float(delta[-1]) <= 0.005,
            "mesh_convergence_assessment": ("criterion met on last native pass" if delta and float(delta[-1]) <= .005
                                            else "not demonstrated at delta S <= 0.005")}
        with (directory / "diagnostic_s11.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frequency_GHz", "ReS11", "ImS11", "S11_dB"])
            writer.writerows(curve)
        ax.plot([row[0] for row in curve], [row[3] for row in curve], label=label)
    pilot = json.loads((root / "existing_model_pso/pilot_summary.json").read_text(encoding="utf-8"))
    with (Path(pilot["result_directory"]) / "mfsnn_prediction.csv").open(encoding="utf-8") as stream:
        predicted = list(csv.DictReader(stream))
    ax.plot([float(row["frequency"]) for row in predicted], [float(row["s11_db"]) for row in predicted],
            "--", label="Old four-parameter MFSNN: PSO candidate")
    summary["model_pilot"] = {key: pilot[key] for key in ("parameters", "predicted_worst_s11_db", "baseline_predicted_worst_s11_db")}
    ax.axhline(-10, color="black", linestyle=":", label="-10 dB target")
    ax.set(xlabel="Frequency / GHz", ylabel="S11 / dB", xlim=(3.1, 10.6),
           title="CPW preflight: real CST versus existing surrogate (50-ohm normalization)")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.savefig(root / "preflight_s11_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name, label in [("paper_reference_strict", "Current semi-axis interpretation"),
                        ("paper_reference_full_axis", "Figure's full-axis interpretation")]:
        network = root / name / "network.s2p"
        if not network.exists():
            continue
        curve = network_curve(network)
        for index, ax in enumerate(axes):
            ax.plot([row[0] for row in curve], [row[index+1] for row in curve], label=label)
            ax.set(xlabel="Frequency / GHz", ylabel=("Re(S11)" if index == 0 else "Im(S11)"), xlim=(2, 10))
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Actual CST reference-design curves: dimensions remain under review")
    fig.savefig(root / "reference_dimension_comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for name in summary["cases"]:
        result = native.get(name, {}).get("1D Results\\Adaptive Meshing\\Delta S", {})
        if result.get("x") and result.get("y"):
            ax.plot(result["x"], [float(value) for value in result["y"]], "o-", label=name)
    ax.axhline(.005, color="black", linestyle="--", label="Required Delta S = 0.005")
    ax.set(xlabel="Adaptive mesh pass", ylabel="Native CST Delta S", ylim=(0, None),
           title="Mesh convergence evidence (solver completion is not convergence)")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7)
    fig.savefig(root / "native_mesh_convergence.png", dpi=160)
    plt.close(fig)
    (root / "preflight_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
