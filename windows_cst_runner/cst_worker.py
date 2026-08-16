"""One-shot CST worker executed by CST Studio Suite's bundled Python.

This module intentionally uses only the Python standard library plus the CST
package. The desktop controller writes a JSON job and launches this file with
``D:\\cst2025\\AMD64\\python\\python.bat``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path


def _q(value):
    return '"{}"'.format(str(value).replace('"', '""'))


def _brick(name, component, material, xr, yr, zr):
    return "\n".join(
        [
            "With Brick",
            " .Reset",
            " .Name {}".format(_q(name)),
            " .Component {}".format(_q(component)),
            " .Material {}".format(_q(material)),
            " .Xrange {}, {}".format(_q(xr[0]), _q(xr[1])),
            " .Yrange {}, {}".format(_q(yr[0]), _q(yr[1])),
            " .Zrange {}, {}".format(_q(zr[0]), _q(zr[1])),
            " .Create",
            "End With",
        ]
    )


def _build_project(project, job):
    antenna = job["antenna"]
    fixed = antenna["fixed"]
    frequency = job["frequency"]
    mesh = job["mesh"]
    w_slot = float(job["design"]["W"])
    l_slot = float(job["design"]["L"])
    feed_width = float(fixed["feed_width"])
    feed_gap = float(fixed["feed_gap"])
    h = float(fixed["substrate_thickness"])
    metal_t = float(fixed["metal_thickness"])
    board_w = float(fixed["board_width"])
    board_l = float(fixed["board_length"])
    eps = float(fixed["epsilon_r"])
    tan_d = float(fixed["loss_tangent"]) if mesh.get("lossy_material", True) else 0.0
    f_ref = 0.5 * (float(frequency["start_ghz"]) + float(frequency["stop_ghz"]))

    project.model3d.add_to_history(
        "Set units",
        "\n".join(
            [
                "With Units",
                ' .Geometry "mm"',
                ' .Frequency "GHz"',
                ' .Time "ns"',
                ' .Voltage "V"',
                ' .Current "A"',
                ' .Resistance "Ohm"',
                ' .Conductance "Siemens"',
                ' .Capacitance "PikoF"',
                ' .Inductance "NanoH"',
                "End With",
            ]
        ),
    )
    project.model3d.add_to_history(
        "Create FR4 material",
        "\n".join(
            [
                "With Material",
                " .Reset",
                ' .Name "MFSNN_FR4"',
                ' .FrqType "hf"',
                ' .Type "Normal"',
                " .Epsilon {}".format(_q(eps)),
                ' .Mu "1.0"',
                " .TanD {}".format(_q(tan_d)),
                " .TanDFreq {}".format(_q(f_ref)),
                " .TanDGiven {}".format(_q("True" if tan_d > 0 else "False")),
                ' .TanDModel "ConstTanD"',
                ' .Colour "0.94", "0.82", "0.34"',
                " .Create",
                "End With",
            ]
        ),
    )
    geometry = [
        _brick(
            "substrate",
            "antenna",
            "MFSNN_FR4",
            (-board_w / 2.0, board_w / 2.0),
            (-board_l / 2.0, board_l / 2.0),
            (0.0, h),
        ),
        _brick(
            "ground",
            "antenna",
            "PEC",
            (-board_w / 2.0, board_w / 2.0),
            (-board_l / 2.0, board_l / 2.0),
            (h, h + metal_t),
        ),
        _brick(
            "left_slot_tool",
            "tools",
            "Vacuum",
            (-(feed_width / 2.0 + feed_gap + l_slot), -(feed_width / 2.0 + feed_gap)),
            (-w_slot / 2.0, w_slot / 2.0),
            (h - metal_t, h + 2.0 * metal_t),
        ),
        'Solid.Subtract "antenna:ground", "tools:left_slot_tool"',
        _brick(
            "right_slot_tool",
            "tools",
            "Vacuum",
            (feed_width / 2.0 + feed_gap, feed_width / 2.0 + feed_gap + l_slot),
            (-w_slot / 2.0, w_slot / 2.0),
            (h - metal_t, h + 2.0 * metal_t),
        ),
        'Solid.Subtract "antenna:ground", "tools:right_slot_tool"',
        _brick(
            "feed_gap_tool",
            "tools",
            "Vacuum",
            (-(feed_width / 2.0 + feed_gap), feed_width / 2.0 + feed_gap),
            (-board_l / 2.0, w_slot / 2.0),
            (h - metal_t, h + 2.0 * metal_t),
        ),
        'Solid.Subtract "antenna:ground", "tools:feed_gap_tool"',
        _brick(
            "feed_strip",
            "antenna",
            "PEC",
            (-feed_width / 2.0, feed_width / 2.0),
            (-board_l / 2.0, w_slot / 2.0),
            (h, h + metal_t),
        ),
    ]
    project.model3d.add_to_history("Create CPW slot dipole", "\n".join(geometry))

    boundary = "\n".join(
        [
            "With Boundary",
            ' .Xmin "expanded open"',
            ' .Xmax "expanded open"',
            ' .Ymin "expanded open"',
            ' .Ymax "expanded open"',
            ' .Zmin "expanded open"',
            ' .Zmax "expanded open"',
            ' .Xsymmetry "none"',
            ' .Ysymmetry "none"',
            ' .Zsymmetry "none"',
            " .ApplyInAllDirections False",
            "End With",
        ]
    )
    project.model3d.add_to_history("Open boundaries", boundary)

    port_half_width = feed_width / 2.0 + feed_gap + float(fixed["port_ground_margin"])
    port = "\n".join(
        [
            "With Port",
            " .Reset",
            ' .PortNumber "1"',
            ' .NumberOfModes "1"',
            " .AdjustPolarization False",
            ' .PolarizationAngle "0.0"',
            ' .ReferencePlaneDistance "0"',
            ' .TextSize "50"',
            ' .Coordinates "Free"',
            ' .Orientation "ymin"',
            " .PortOnBound False",
            " .ClipPickedPortToBound False",
            " .Xrange {}, {}".format(_q(-port_half_width), _q(port_half_width)),
            " .Yrange {}, {}".format(_q(-board_l / 2.0), _q(-board_l / 2.0)),
            " .Zrange {}, {}".format(_q(0.0), _q(h + metal_t)),
            " .Create",
            "End With",
        ]
    )
    project.model3d.add_to_history("Create CPW waveguide port", port)

    project.model3d.add_to_history(
        "Configure mesh",
        "\n".join(
            [
                "With Mesh",
                ' .MeshType "PBA"',
                " .LinesPerWavelength {}".format(int(mesh["lines_per_wavelength"])),
                " .MinimumStepNumber {}".format(int(mesh["minimum_step_number"])),
                " .RatioLimit {}".format(int(mesh["ratio_limit"])),
                " .UseRatioLimit True",
                " .Automesh True",
                "End With",
            ]
        ),
    )
    solver = "\n".join(
        [
            'ChangeSolverType "HF Time Domain"',
            "Solver.FrequencyRange {}, {}".format(
                _q(frequency["start_ghz"]), _q(frequency["stop_ghz"])
            ),
            "With Solver",
            ' .CalculationType "TD-S"',
            ' .StimulationPort "All"',
            ' .StimulationMode "All"',
            " .MeshAdaption {}".format("True" if mesh.get("mesh_adaptation") else "False"),
            " .CalculateModesOnly False",
            " .SparaSymmetry False",
            " .StoreTDResultsInCache False",
            " .FullDeembedding False",
            " .UseDistributedComputing False",
            " .SteadyStateLimit {}".format(_q(mesh["steady_state_db"])),
            "End With",
        ]
    )
    project.model3d.add_to_history("Configure time-domain solver", solver)


def _parse_touchstone(source, target, job):
    unit_scale = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}
    frequency_unit = "GHZ"
    data_format = "RI"
    values = []
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("#"):
                parts = line[1:].upper().split()
                if parts:
                    frequency_unit = parts[0]
                for candidate in ("RI", "MA", "DB"):
                    if candidate in parts:
                        data_format = candidate
                continue
            fields = line.replace(",", " ").split()
            if len(fields) < 3:
                continue
            frequency = float(fields[0]) * unit_scale.get(frequency_unit, 1.0)
            first, second = float(fields[1]), float(fields[2])
            if data_format == "RI":
                real, imag = first, second
            else:
                magnitude = first if data_format == "MA" else 10.0 ** (first / 20.0)
                angle = math.radians(second)
                real, imag = magnitude * math.cos(angle), magnitude * math.sin(angle)
            values.append((frequency, real, imag))
    if not values:
        raise RuntimeError("Touchstone export contains no S11 samples: {}".format(source))
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["design_id", "fidelity", "W", "L", "frequency", "ReS11", "ImS11"])
        for frequency, real, imag in values:
            writer.writerow(
                [
                    job["design_id"],
                    job["fidelity"],
                    job["design"]["W"],
                    job["design"]["L"],
                    frequency,
                    real,
                    imag,
                ]
            )
    return len(values)


def _solver_statistics(project_path):
    """Read lightweight, version-stable statistics from CST's solver log."""
    log_path = project_path.with_suffix("") / "Result" / "Model.log"
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    cells = re.findall(r"Number of mesh cells:\s*([0-9,]+)", text)
    times = re.findall(r"Total solver time:\s*([0-9.]+)\s*s", text)
    result = {}
    if cells:
        result["mesh_cells"] = int(cells[-1].replace(",", ""))
    if times:
        result["solver_seconds"] = float(times[-1])
    return result


def run_job(job_path, build_only=False):
    with Path(job_path).open("r", encoding="utf-8") as handle:
        job = json.load(handle)
    output_dir = Path(job["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "status.json"
    project_path = output_dir / "model.cst"
    started = time.time()
    status = {"task_id": job["task_id"], "status": "running", "started_at": started}
    with status_path.open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2)

    environment = None
    project = None
    try:
        import cst.interface
        from cst.post_processing.s_parameters import export_touchstone

        environment = cst.interface.DesignEnvironment.new()
        project = environment.new_mws()
        _build_project(project, job)
        project.save(str(project_path), include_results=True, allow_overwrite=True)
        result_points = 0
        if not build_only:
            solver_result = project.model3d.run_solver()
            if solver_result is False:
                raise RuntimeError("CST solver returned False")
            project.save(str(project_path), include_results=True, allow_overwrite=True)
            # CST appends the port-count suffix automatically (".s1p").
            touchstone_base = output_dir / "s11"
            touchstone_path = output_dir / "s11.s1p"
            export_touchstone(
                project,
                str(touchstone_base),
                impedance=50,
                format="RI",
                n_samples=int(job["frequency"]["export_points"]),
            )
            result_points = _parse_touchstone(touchstone_path, output_dir / "s11.csv", job)
            status.update(_solver_statistics(project_path))
        status.update(
            {
                "status": "built" if build_only else "completed",
                "elapsed_seconds": time.time() - started,
                "result_points": result_points,
                "project_path": str(project_path),
            }
        )
    except Exception as error:
        status.update(
            {
                "status": "failed",
                "elapsed_seconds": time.time() - started,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        if project is not None:
            try:
                project.close()
            except Exception:
                pass
        if environment is not None:
            try:
                environment.close()
            except Exception:
                pass
        with status_path.open("w", encoding="utf-8") as handle:
            json.dump(status, handle, indent=2, ensure_ascii=False)
    print(json.dumps(status, ensure_ascii=False))
    return 0 if status["status"] in {"built", "completed"} else 1


def main():
    parser = argparse.ArgumentParser(description="CST 2025 one-shot antenna simulation worker")
    parser.add_argument("--job", required=True)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    return run_job(args.job, args.build_only)


if __name__ == "__main__":
    sys.exit(main())
