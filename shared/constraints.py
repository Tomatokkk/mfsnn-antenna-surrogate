"""Safe arithmetic constraints shared by screening and formal sampling."""

from __future__ import annotations

import ast
from typing import Callable, Mapping, Optional


_ARITHMETIC = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}
_COMPARISONS = {
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b,
}


def geometry_constraints(config):
    constraints = list(config.get("antenna", {}).get("screening", {}).get("constraints", []))
    if config.get("antenna", {}).get("name") == "paper_2024_antenna1_wideband_monopole":
        # Broad, explicitly supplied engineering bounds must not admit metal
        # outside the board. Existing nominal CPW designs remain unchanged.
        constraints.extend([
            "Rx > 0", "Ry > 0", "Gx > 0", "Gy > 0", "H1 >= 0",
            "w0 > 0", "g > 0", "w1 >= 0", "board_width > 0", "board_length > 0",
            "w0/2 + g + Gx <= board_width/2",
            "Gy + H1 + g + 2*Ry <= board_length", "w1 <= Gx", "2*Rx <= board_width",
        ])
    return list(dict.fromkeys(constraints))


def evaluate_constraint(expression: str, values: Mapping[str, float]) -> bool:
    """Evaluate a deliberately small arithmetic/comparison expression."""

    tree = ast.parse(str(expression), mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return _ARITHMETIC[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return all(bool(evaluate(value)) for value in node.values)
        if isinstance(node, ast.Compare):
            left = evaluate(node.left)
            for operator, comparator in zip(node.ops, node.comparators):
                right = evaluate(comparator)
                function = _COMPARISONS.get(type(operator))
                if function is None or not function(left, right):
                    return False
                left = right
            return True
        raise ValueError(f"Unsupported screening constraint: {expression!r}")

    return bool(evaluate(tree))


def design_validator(config: Mapping) -> Optional[Callable[[Mapping[str, float]], bool]]:
    constraints = geometry_constraints(config)
    if not constraints:
        return None
    fixed = {name: float(value) for name, value in config["antenna"].get("fixed", {}).items()}

    def validate(design: Mapping[str, float]) -> bool:
        values = {**fixed, **{name: float(value) for name, value in design.items()}}
        return all(evaluate_constraint(expression, values) for expression in constraints)

    return validate
