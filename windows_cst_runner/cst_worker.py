"""One-shot CST worker executed by CST Studio Suite's bundled Python.

This module intentionally uses only the Python standard library plus the CST
package. The desktop controller writes a JSON job and launches this file with
``D:\\cst2025\\AMD64\\python\\python.bat``.
"""

from __future__ import annotations

import argparse
import ast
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


_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.Pow: lambda left, right: left**right,
}
_UNARY_OPERATORS = {ast.UAdd: lambda value: value, ast.USub: lambda value: -value}


def _evaluate(expression, parameters):
    """Evaluate the small arithmetic language accepted by geometry recipes."""
    if isinstance(expression, (int, float)):
        return float(expression)
    tree = ast.parse(str(expression), mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in parameters:
            return float(parameters[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            return _BINARY_OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](visit(node.operand))
        raise ValueError("Unsafe or unknown geometry expression: {!r}".format(expression))

    value = visit(tree)
    if not math.isfinite(value):
        raise ValueError("Non-finite geometry expression: {!r}".format(expression))
    return value


def _value(expression, parameters):
    return "{:.12g}".format(_evaluate(expression, parameters))


def _range(specification, parameters):
    if not isinstance(specification, list) or len(specification) != 2:
        raise ValueError("Geometry ranges must contain exactly two expressions")
    return (_value(specification[0], parameters), _value(specification[1], parameters))


def _cylinder(name, component, material, axis, center, radius, axis_range, parameters):
    if str(axis).lower() != "z":
        raise ValueError("Declarative cylinder currently supports only the z axis")
    return "\n".join(
        [
            "With Cylinder",
            " .Reset",
            " .Name {}".format(_q(name)),
            " .Component {}".format(_q(component)),
            " .Material {}".format(_q(material)),
            " .Axis {}".format(_q(axis)),
            " .OuterRadius {}".format(_q(_value(radius, parameters))),
            ' .InnerRadius "0"',
            " .Xcenter {}".format(_q(_value(center[0], parameters))),
            " .Ycenter {}".format(_q(_value(center[1], parameters))),
            " .Zcenter {}".format(_q(_value(center[2], parameters))),
            " .Zrange {}, {}".format(
                _q(_value(axis_range[0], parameters)),
                _q(_value(axis_range[1], parameters)),
            ),
            " .Create",
            "End With",
        ]
    )


def _extrude_polygon(name, component, material, points, zr, parameters):
    if len(points) < 3:
        raise ValueError("A polygon requires at least three points")
    z0 = _evaluate(zr[0], parameters)
    z1 = _evaluate(zr[1], parameters)
    if z1 <= z0:
        raise ValueError("Polygon extrusion z range must be increasing")
    resolved = [
        (_value(point[0], parameters), _value(point[1], parameters)) for point in points
    ]
    lines = [
        "With Extrude",
        " .Reset",
        " .Name {}".format(_q(name)),
        " .Component {}".format(_q(component)),
        " .Material {}".format(_q(material)),
        ' .Mode "Pointlist"',
        " .Height {}".format(_q("{:.12g}".format(z1 - z0))),
        ' .Twist "0.0"',
        ' .Taper "0.0"',
        " .Origin {}, {}, {}".format(_q(0), _q(0), _q("{:.12g}".format(z0))),
        ' .Uvector "1.0", "0.0", "0.0"',
        ' .Vvector "0.0", "1.0", "0.0"',
        " .Point {}, {}".format(_q(resolved[0][0]), _q(resolved[0][1])),
    ]
    lines.extend(
        " .LineTo {}, {}".format(_q(x_value), _q(y_value))
        for x_value, y_value in resolved[1:]
    )
    lines.extend(
        [
            " .LineTo {}, {}".format(_q(resolved[0][0]), _q(resolved[0][1])),
            " .Create",
            "End With",
        ]
    )
    return "\n".join(lines)


def _ellipse_points(operation, parameters):
    center = operation.get("center", [0, 0])
    center_x = _evaluate(center[0], parameters)
    center_y = _evaluate(center[1], parameters)
    diameter_x = _evaluate(operation["diameter_x"], parameters)
    diameter_y = _evaluate(operation["diameter_y"], parameters)
    if diameter_x <= 0 or diameter_y <= 0:
        raise ValueError("Ellipse diameters must be positive")
    segments = int(operation.get("segments", 96))
    if segments < 24 or segments > 720:
        raise ValueError("Ellipse segments must be between 24 and 720")
    return [
        [
            center_x + 0.5 * diameter_x * math.cos(2.0 * math.pi * index / segments),
            center_y + 0.5 * diameter_y * math.sin(2.0 * math.pi * index / segments),
        ]
        for index in range(segments)
    ]


def _geometry_history(geometry, parameters):
    commands = []
    for operation in geometry["operations"]:
        kind = operation["op"]
        if kind == "brick":
            commands.append(
                _brick(
                    operation["name"],
                    operation.get("component", "antenna"),
                    operation.get("material", "PEC"),
                    _range(operation["x"], parameters),
                    _range(operation["y"], parameters),
                    _range(operation["z"], parameters),
                )
            )
        elif kind == "cylinder":
            commands.append(
                _cylinder(
                    operation["name"],
                    operation.get("component", "antenna"),
                    operation.get("material", "PEC"),
                    operation.get("axis", "z"),
                    operation.get("center", [0, 0, 0]),
                    operation["radius"],
                    operation["range"],
                    parameters,
                )
            )
        elif kind == "polygon":
            commands.append(
                _extrude_polygon(
                    operation["name"],
                    operation.get("component", "antenna"),
                    operation.get("material", "PEC"),
                    operation["points"],
                    operation["z"],
                    parameters,
                )
            )
        elif kind == "ellipse":
            commands.append(
                _extrude_polygon(
                    operation["name"],
                    operation.get("component", "antenna"),
                    operation.get("material", "PEC"),
                    _ellipse_points(operation, parameters),
                    operation["z"],
                    parameters,
                )
            )
        elif kind in {"subtract", "add", "intersect"}:
            macro = {"subtract": "Subtract", "add": "Add", "intersect": "Intersect"}[kind]
            commands.append(
                'Solid.{} {}, {}'.format(macro, _q(operation["target"]), _q(operation["tool"]))
            )
        elif kind == "delete":
            commands.append("Solid.Delete {}".format(_q(operation["target"])))
        else:
            raise ValueError("Unsupported geometry operation: {}".format(kind))
    return "\n".join(commands)


def _material_history(material, parameters, mesh, reference_frequency):
    if material.get("kind", "dielectric") != "dielectric":
        raise ValueError("Only dielectric recipe materials need explicit CST creation")
    epsilon = _value(material["epsilon_r"], parameters)
    loss = _evaluate(material.get("loss_tangent", 0), parameters)
    if not mesh.get("lossy_material", True):
        loss = 0.0
    return "\n".join(
        [
            "With Material",
            " .Reset",
            " .Name {}".format(_q(material["name"])),
            ' .FrqType "hf"',
            ' .Type "Normal"',
            " .Epsilon {}".format(_q(epsilon)),
            ' .Mu "1.0"',
            " .TanD {}".format(_q("{:.12g}".format(loss))),
            " .TanDFreq {}".format(_q(reference_frequency)),
            " .TanDGiven {}".format(_q("True" if loss > 0 else "False")),
            ' .TanDModel "ConstTanD"',
            ' .Colour "0.94", "0.82", "0.34"',
            " .Create",
            "End With",
        ]
    )


def _boundary_history(boundaries):
    return "\n".join(
        [
            "With Boundary",
            " .Xmin {}".format(_q(boundaries.get("xmin", "expanded open"))),
            " .Xmax {}".format(_q(boundaries.get("xmax", "expanded open"))),
            " .Ymin {}".format(_q(boundaries.get("ymin", "expanded open"))),
            " .Ymax {}".format(_q(boundaries.get("ymax", "expanded open"))),
            " .Zmin {}".format(_q(boundaries.get("zmin", "expanded open"))),
            " .Zmax {}".format(_q(boundaries.get("zmax", "expanded open"))),
            ' .Xsymmetry {}'.format(_q(boundaries.get("x_symmetry", "none"))),
            ' .Ysymmetry {}'.format(_q(boundaries.get("y_symmetry", "none"))),
            ' .Zsymmetry {}'.format(_q(boundaries.get("z_symmetry", "none"))),
            " .ApplyInAllDirections False",
            "End With",
        ]
    )


def _port_history(port, parameters):
    if port.get("kind", "waveguide") != "waveguide":
        raise ValueError("This release supports waveguide ports in declarative recipes")
    xr = _range(port["x"], parameters)
    yr = _range(port["y"], parameters)
    zr = _range(port["z"], parameters)
    shield = port.get("shield")
    if shield is not None and shield not in ("none", "PEC", "PMC"):
        raise ValueError("Waveguide port shield must be none, PEC or PMC")
    reference = port.get('reference_plane_distance', 0)
    if isinstance(reference, bool):
        raise ValueError('Port reference_plane_distance must be a finite numeric expression')
    reference = _evaluate(reference, parameters)
    if not math.isfinite(reference):
        raise ValueError('Port reference_plane_distance must be finite')
    return "\n".join(
        [
            "With Port",
            " .Reset",
            " .PortNumber {}".format(_q(port.get("number", 1))),
            " .NumberOfModes {}".format(_q(port.get("modes", 1))),
            " .AdjustPolarization False",
            ' .PolarizationAngle "0.0"',
            ' .ReferencePlaneDistance {}'.format(_q('{:.12g}'.format(reference))),
            ' .TextSize "50"',
            ' .Coordinates "Free"',
            " .Orientation {}".format(_q(port.get("orientation", "ymin"))),
            " .PortOnBound {}".format("True" if port.get("on_boundary", False) else "False"),
            " .ClipPickedPortToBound False",
            " .Xrange {}, {}".format(_q(xr[0]), _q(xr[1])),
            " .Yrange {}, {}".format(_q(yr[0]), _q(yr[1])),
            " .Zrange {}, {}".format(_q(zr[0]), _q(zr[1])),
            *([" .Shield {}".format(_q(shield))] if shield is not None else []),
            " .Create",
            "End With",
        ]
    )


def _background_history(background, parameters):
    """Hold the calculation box fixed when port dimensions change.

    CST includes free-port extents in its structure box. Explicit added space
    must therefore compensate those extents, rather than add a fixed distance
    to an already port-dependent box. All boundary faces must use plain open.
    """
    box = {axis: tuple(_evaluate(value, parameters) for value in background['calculation_box'][axis])
           for axis in ('x','y','z')}
    if not all(math.isfinite(v) for pair in box.values() for v in pair) or any(a >= b for a,b in box.values()):
        raise ValueError('Explicit calculation box must have finite increasing coordinates')
    variables = ('cbxmin','cbxmax','cbymin','cbymax','cbzmin','cbzmax')
    spaces = ('bgxmin','bgxmax','bgymin','bgymax','bgzmin','bgzmax')
    lines = ['Dim '+', '.join(v+' As Double' for v in (*variables,*spaces)),
             'Boundary.GetStructureBox '+','.join(variables)]
    expressions = []
    for index,axis in enumerate(('x','y','z')):
        low, high = box[axis]
        minimum, maximum = variables[2*index:2*index+2]
        lines.extend([f'If {minimum} < {low:.16g}-0.000001 Then Err.Raise 1001, , "Port/model exceeds fixed box"',
                      f'If {maximum} > {high:.16g}+0.000001 Then Err.Raise 1001, , "Port/model exceeds fixed box"'])
        lower_space, upper_space = spaces[2*index:2*index+2]
        lines.extend([f'{lower_space} = {minimum}-({low:.16g})',
                      f'{upper_space} = ({high:.16g})-{maximum}'])
        expressions.extend([f' .{axis.upper()}minSpace {lower_space}',
                            f' .{axis.upper()}maxSpace {upper_space}'])
    lines.extend(['With Background',' .ApplyInAllDirections False',*expressions,'End With'])
    return '\n'.join(lines)


def _verify_calculation_box(project, geometry, parameters, output_dir):
    if not geometry.get('background'):
        return None
    path = Path(output_dir)/'calculation_box.csv'
    if path.exists():
        raise FileExistsError('Calculation-box evidence already exists')
    variables = ('bxmin','bxmax','bymin','bymax','bzmin','bzmax')
    code = ['Sub Main','Dim '+', '.join(v+' As Double' for v in variables),
            'Dim f As Integer','f = FreeFile',
            'Boundary.GetCalculationBox '+','.join(variables),
            'Open '+_q(path)+' For Output As #f',
            'Print #f, "xmin,xmax,ymin,ymax,zmin,zmax"',
            'Print #f, '+ ' & "," & '.join('CStr('+v+')' for v in variables),
            'Close #f','End Sub']
    project.model3d._execute_vba_code('\n'.join(code))
    with path.open(newline='') as handle:
        actual = {key: float(value) for key,value in next(csv.DictReader(handle)).items()}
    target = geometry['background']['calculation_box']
    expected = {axis+side: _evaluate(value, parameters) for axis,pair in target.items()
                for side,value in zip(('min','max'), pair)}
    if any(not math.isclose(actual[key], value, rel_tol=0, abs_tol=1e-6) for key,value in expected.items()):
        raise RuntimeError('CST calculation box differs from explicit target: '+repr(actual))
    return actual


def validate_antenna_recipe(antenna):
    """Validate a recipe without importing CST or starting a licensed process."""
    design = {}
    for name, supplied in antenna["variables"].items():
        bounds = supplied.get("bounds") if isinstance(supplied, dict) else supplied
        design[name] = 0.5 * (float(bounds[0]) + float(bounds[1]))
    parameters = {str(name): float(value) for name, value in antenna["fixed"].items()}
    parameters.update(design)
    geometry = antenna["geometry"]
    _geometry_history(geometry, parameters)
    for material in geometry.get("materials", []):
        _material_history(material, parameters, {"lossy_material": True}, 1.0)
    ports = geometry.get("ports", [])
    if not ports:
        raise ValueError("antenna.geometry.ports must contain at least one port")
    for port in ports:
        _port_history(port, parameters)
    if geometry.get('background'):
        _background_history(geometry['background'], parameters)
    return {
        "name": antenna.get("name", antenna.get("type", "unnamed")),
        "design_variables": design,
        "geometry_operations": len(geometry["operations"]),
        "ports": len(ports),
    }


def _mesh_history(mesh):
    """Create explicit CST 2025 hexahedral mesh settings for one fidelity."""
    near_wave = int(mesh["lines_per_wavelength"])
    far_wave = max(4, int(round(near_wave * 0.67)))
    near_box = int(mesh["minimum_step_number"])
    far_box = max(3, int(round(near_box * 0.67)))
    ratio = int(mesh["ratio_limit"])
    return "\n".join(
        [
            "With Mesh",
            ' .MeshType "PBA"',
            ' .SetCreator "High Frequency"',
            "End With",
            "With MeshSettings",
            ' .SetMeshType "Hex"',
            ' .Set "Version", 1%',
            ' .Set "StepsPerWaveNear", "{}"'.format(near_wave),
            ' .Set "StepsPerWaveFar", "{}"'.format(far_wave),
            ' .Set "WavelengthRefinementSameAsNear", "0"',
            ' .Set "StepsPerBoxNear", "{}"'.format(near_box),
            ' .Set "StepsPerBoxFar", "{}"'.format(far_box),
            ' .Set "MaxStepNear", "0"',
            ' .Set "MaxStepFar", "0"',
            ' .Set "ModelBoxDescrNear", "maxedge"',
            ' .Set "ModelBoxDescrFar", "maxedge"',
            ' .Set "UseMaxStepAbsolute", "0"',
            ' .Set "GeometryRefinementSameAsNear", "0"',
            ' .Set "UseRatioLimitGeometry", "1"',
            ' .Set "RatioLimitGeometry", "{}"'.format(ratio),
            ' .Set "MinStepGeometryX", "0"',
            ' .Set "MinStepGeometryY", "0"',
            ' .Set "MinStepGeometryZ", "0"',
            ' .Set "UseSameMinStepGeometryXYZ", "1"',
            "End With",
        ]
    )


def _frequency_solver_history(mesh, frequency):
    """The same FD settings exercised in isolated real CST diagnostics."""
    return '\n'.join([
        'ChangeSolverType "HF Frequency Domain"', 'With FDSolver', ' .Reset',
        ' .SetMethod "Tetrahedral", "General purpose"', ' .AccuracyTet 1e-8',
        ' .SetAllowFloatDirectSolver False', ' .Stimulation "All", "All"',
        ' .AutoNormImpedance True', ' .NormingImpedance 50',
        ' .CalcPowerLoss '+('True' if mesh.get('calculate_power_loss', True) else 'False'),
        ' .MeshAdaptionTet '+('True' if mesh.get('mesh_adaptation') else 'False'),
        ' .SetSweepThreshold "S-Parameters", 0.0001', ' .SweepErrorChecks 2',
        ' .SweepMinimumSamples 9', ' .SetNumberOfResultDataSamples '+str(int(frequency['export_points'])),
        ' .UseDistributedComputing False', ' .ModesOnly False', 'End With'])


def _fd_tet_mesh_history(mesh):
    """Explicit tetrahedral sizing, opt-in to preserve existing profile semantics.

    Use the CST 2025 version-one Tet settings used by its installed templates.
    Legacy Mesh.*Tet setters do not update these active settings. Geometric
    refinement is explicit; the solver's automatic wavelength policy is retained.
    """
    settings = mesh.get('fd_tet_mesh')
    if settings is None:
        return ''
    expected = {'steps_per_box_near', 'steps_per_box_far'}
    if not isinstance(settings, dict) or set(settings) != expected:
        raise ValueError('mesh.fd_tet_mesh requires exactly steps_per_box_near and steps_per_box_far')
    if mesh.get('solver_kind', 'td') != 'fd-tet':
        raise ValueError('mesh.fd_tet_mesh requires solver_kind fd-tet')
    for name, value in settings.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f'mesh.fd_tet_mesh.{name} must be a finite positive number')
    return '\n'.join([
        'With Mesh', ' .MeshType "Tetrahedral"',
        'End With', 'With MeshSettings', ' .SetMeshType "Tet"', ' .Set "Version", 1%',
        ' .Set "StepsPerBoxNear", "'+str(settings['steps_per_box_near'])+'"',
        ' .Set "StepsPerBoxFar", "'+str(settings['steps_per_box_far'])+'"',
        ' .Set "ModelBoxDescrNear", "maxedge"', ' .Set "ModelBoxDescrFar", "maxedge"',
        ' .Set "UseMaxStepAbsolute", "0"', ' .Set "MaxStepNear", "0"',
        ' .Set "MaxStepFar", "0"', ' .Set "UseSameNearToAndFarFrom", "0"', 'End With'])


def _adaptation_history(settings, solver_kind, frequency):
    broadband_check = settings.get('broadband_check', True)
    if not isinstance(broadband_check, bool):
        raise ValueError('adaptation_settings.broadband_check must be a boolean')
    if not broadband_check and solver_kind != 'fd-tet':
        raise ValueError('Disabling the broadband mesh check requires solver_kind fd-tet')
    passes, delta = int(settings['max_passes']), float(settings['max_delta_s'])
    minimum = int(settings.get('min_passes', 3))
    if not 3 <= minimum <= passes <= 30 or not 0 < delta < 1:
        raise ValueError('Invalid explicit mesh adaptation settings')
    low, high = settings.get('band_ghz', [frequency['start_ghz'], frequency['stop_ghz']])
    if not float(frequency['start_ghz']) <= low < high <= float(frequency['stop_ghz']):
        raise ValueError('Mesh adaptation band exceeds simulation frequency range')
    lines = [
        'With MeshAdaption3D',
        ' .SetType "'+('HighFrequencyTet' if solver_kind == 'fd-tet' else 'Time')+'"',
        ' .SetAdaptionStrategy "'+('ExpertSystem' if solver_kind == 'fd-tet' else 'Energy')+'"',
        ' .MinPasses '+str(minimum), ' .MaxPasses '+str(passes), ' .CellIncreaseFactor 0.5',
        ' .MaxDeltaS '+str(delta), ' .NumberOfDeltaSChecks 2',
        f' .SetFrequencyRange False, {low}, {high}', ' .ClearStopCriteria',
        f' .AddSParameterStopCriterion False, {low}, {high}, {delta}, 2, '+('True' if broadband_check else 'False')]
    if not broadband_check:
        # Preserve the initial discrete-frequency adaptive mesh refinement. Only
        # the additional, repeated broadband mesh checks are disabled.
        lines.append(' .EnableInnerSParameterAdaptation True')
    return '\n'.join([*lines, 'End With'])


def _fd_port_settings_history(mesh):
    """Optional FD port discretization controls; absence preserves CST defaults."""
    settings = mesh.get('fd_port_settings')
    if settings is None:
        return ''
    if not isinstance(settings, dict) or not settings:
        raise ValueError('mesh.fd_port_settings must be a nonempty object')
    allowed = {'propagation_constant_accuracy', 'propagation_constant_checks', 'match_3d_mesh'}
    if set(settings) - allowed:
        raise ValueError('Unknown mesh.fd_port_settings option')
    if mesh.get('solver_kind', 'td') != 'fd-tet':
        raise ValueError('mesh.fd_port_settings requires solver_kind fd-tet')
    lines = []
    if 'match_3d_mesh' in settings:
        matches = settings['match_3d_mesh']
        if not isinstance(matches, bool):
            raise ValueError('match_3d_mesh must be a boolean')
        lines.extend(['With FDSolver',
                      ' .SetPortMeshMatches3DMeshTet '+('True' if matches else 'False'), 'End With'])
    if 'propagation_constant_checks' in settings and 'propagation_constant_accuracy' not in settings:
        raise ValueError('propagation_constant_checks requires propagation_constant_accuracy')
    if 'propagation_constant_accuracy' in settings:
        accuracy = settings['propagation_constant_accuracy']
        if isinstance(accuracy, bool) or not isinstance(accuracy, (float, int)) or not math.isfinite(accuracy) or not 0 < accuracy < 1:
            raise ValueError('propagation_constant_accuracy must be finite and between 0 and 1')
        checks = settings.get('propagation_constant_checks', 2)
        if isinstance(checks, bool) or not isinstance(checks, int) or not 1 <= checks <= 10:
            raise ValueError('propagation_constant_checks must be an integer between 1 and 10')
        # These controls belong to MeshAdaption3D, not FDSolver or the TD
        # Solver.AccuracyAdaptivePortMeshing interface (relative line impedance).
        lines.extend(['With MeshAdaption3D', ' .SetType "HighFrequencyTet"',
                      ' .EnablePortPropagationConstantAdaptation True',
                      ' .PropagationConstantAccuracy '+str(accuracy),
                      ' .NumberOfPropConstChecks '+str(checks), 'End With'])
    return '\n'.join(lines)


def _build_project(project, job):
    antenna = job["antenna"]
    fixed = antenna["fixed"]
    geometry_recipe = antenna.get("geometry")
    if not geometry_recipe:
        raise ValueError("antenna.geometry is required for CST model generation")
    if geometry_recipe.get('background') and any(
            geometry_recipe['boundaries'].get(axis+side) != 'open'
            for axis in ('x','y','z') for side in ('min','max')):
        raise ValueError('A fixed calculation box requires plain open boundaries on all faces')
    frequency = job["frequency"]
    mesh = job["mesh"]
    solver_kind = mesh.get('solver_kind', 'td')
    if mesh.get('validation') and (solver_kind != 'fd-tet' or not mesh.get('mesh_adaptation')):
        raise ValueError('Explicit mesh validation currently requires adaptive fd-tet HF settings')
    if solver_kind not in ('td', 'fd-tet'):
        raise ValueError('Unsupported configured solver_kind')
    fd_tet_mesh_history = _fd_tet_mesh_history(mesh)
    fd_port_history = _fd_port_settings_history(mesh)
    parameters = {str(name): float(value) for name, value in fixed.items()}
    parameters.update({str(name): float(value) for name, value in job["design"].items()})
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
    for material in geometry_recipe.get("materials", []):
        project.model3d.add_to_history(
            "Create material {}".format(material["name"]),
            _material_history(material, parameters, mesh, f_ref),
        )
    project.model3d.add_to_history(
        "Create configured antenna geometry",
        _geometry_history(geometry_recipe, parameters),
    )
    project.model3d.add_to_history(
        "Configure boundaries",
        _boundary_history(geometry_recipe.get("boundaries", {})),
    )
    ports = geometry_recipe.get("ports", [])
    if not ports:
        raise ValueError("antenna.geometry.ports must contain at least one port")
    for port in ports:
        project.model3d.add_to_history(
            "Create configured port {}".format(port.get("number", 1)),
            _port_history(port, parameters),
        )
    if geometry_recipe.get('background'):
        project.model3d.add_to_history('Configure fixed calculation box',
            _background_history(geometry_recipe['background'], parameters))

    project.model3d.add_to_history(
        "Configure mesh",
        _mesh_history(mesh),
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
    if solver_kind == 'fd-tet':
        project.model3d.add_to_history('Configure frequency-domain solver', _frequency_solver_history(mesh, frequency))
    if fd_tet_mesh_history:
        project.model3d.add_to_history('Configure explicit tetrahedral mesh', fd_tet_mesh_history)
    if mesh.get('mesh_adaptation') and mesh.get('adaptation_settings'):
        project.model3d.add_to_history('Configure explicit mesh convergence',
            _adaptation_history(mesh['adaptation_settings'], solver_kind, frequency))
    if fd_port_history:
        project.model3d.add_to_history('Configure explicit FD port discretization', fd_port_history)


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
                if frequency_unit not in unit_scale or "S" not in parts:
                    raise ValueError("Unsupported Touchstone frequency unit or network type")
                continue
            fields = line.replace(",", " ").split()
            if len(fields) != 3:
                raise ValueError("Expected one-port Touchstone rows with exactly 3 values")
            frequency = float(fields[0]) * unit_scale.get(frequency_unit, 1.0)
            first, second = float(fields[1]), float(fields[2])
            if data_format == "RI":
                real, imag = first, second
            else:
                magnitude = first if data_format == "MA" else 10.0 ** (first / 20.0)
                angle = math.radians(second)
                real, imag = magnitude * math.cos(angle), magnitude * math.sin(angle)
            if not all(math.isfinite(value) for value in (frequency, real, imag)):
                raise ValueError("Touchstone contains non-finite frequency or S11")
            if values and frequency <= values[-1][0]:
                raise ValueError("Touchstone frequency grid must be strictly increasing")
            values.append((frequency, real, imag))
    if not values:
        raise RuntimeError("Touchstone export contains no S11 samples: {}".format(source))
    design_names = list(job["design"])
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["design_id", "fidelity"] + design_names + ["frequency", "ReS11", "ImS11"]
        )
        for frequency, real, imag in values:
            writer.writerow(
                [
                    job["design_id"],
                    job["fidelity"],
                    *[job["design"][name] for name in design_names],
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
    cells = re.findall(r"Number of mesh cells\s*:\s*([0-9,]+)", text)
    times = re.findall(r"Total solver time(?: \(all cycles\))?\s*:\s*([0-9.]+)\s*s", text, re.I)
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
        if job['mesh'].get('sampling_validation'):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from shared.cst_evidence import validate_single_sweep_settings
            sampling_settings = validate_single_sweep_settings(job['mesh']['sampling_validation'])
            if job['mesh'].get('solver_kind') != 'fd-tet' or job['mesh'].get('validation'):
                raise ValueError('Single-sweep sampling validation requires fd-tet and must be separate from strict validation')
            low, high = sampling_settings['band_ghz']
            if not float(job['frequency']['start_ghz']) <= low < high <= float(job['frequency']['stop_ghz']):
                raise ValueError('Sampling validation band exceeds the simulation frequency range')
        import cst.interface
        from cst.post_processing.s_parameters import export_touchstone

        environment = cst.interface.DesignEnvironment.new()
        project = environment.new_mws()
        _build_project(project, job)
        project.save(str(project_path), include_results=True, allow_overwrite=True)
        if job['antenna']['geometry'].get('background'):
            parameters = {**job['antenna']['fixed'], **job['design']}
            status['calculation_box'] = _verify_calculation_box(
                project, job['antenna']['geometry'], parameters, output_dir)
        result_points = 0
        if not build_only:
            solver_started = time.perf_counter()
            solver_result = project.model3d.run_solver()
            solver_seconds = time.perf_counter()-solver_started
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
            if 'solver_seconds' in status:
                status['solver_log_seconds'] = status['solver_seconds']
            status['solver_seconds'] = solver_seconds
            status['solver_seconds_source'] = 'CST_run_solver_wall_time_including_all_adaptation_passes'
            if job['mesh'].get('validation'):
                # Import only for the explicit gate; preserve the legacy worker
                # interface and keep CST Python independent of desktop packages.
                sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
                from shared.cst_evidence import validate_saved_cst_mesh
                status['electromagnetic_validation'] = validate_saved_cst_mesh(
                    project_path, job['mesh']['validation'])
                if not status['electromagnetic_validation']['approved']:
                    raise RuntimeError('CST solved but electromagnetic mesh validation failed; retain raw results, exclude from training')
            if job['mesh'].get('sampling_validation'):
                from shared.cst_evidence import validate_single_sweep_saved_cst
                status['sampling_validation'] = validate_single_sweep_saved_cst(
                    project_path, job['mesh']['sampling_validation'], job['mesh'].get('adaptation_settings', {}))
                if not status['sampling_validation']['approved']:
                    raise RuntimeError('CST single-sweep sampling checks failed; retain raw results, exclude from training')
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
