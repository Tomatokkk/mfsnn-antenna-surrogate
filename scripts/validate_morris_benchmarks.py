"""Run deterministic antenna Morris benchmarks and write reviewable reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sensitivity.benchmarks import antenna_benchmarks, run_benchmark


def main() -> int:
    root = ROOT
    output = root / "docs" / "validation"
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    lines = [
        "# Morris antenna benchmark validation",
        "",
        "These deterministic benchmarks verify the screening algorithm against transparent antenna scaling laws. They are not CST validation results.",
        "",
        "| Benchmark | Expected dominant | Found ranking | Pass |",
        "|---|---|---|---|",
    ]
    for benchmark in antenna_benchmarks():
        result = run_benchmark(benchmark)
        ranking = result.parameter_sensitivity["parameter"].tolist()
        expected = list(benchmark.expected_dominant)
        found_top = ranking[: len(expected)]
        passed = set(found_top) == set(expected)
        record = {
            "benchmark": benchmark.name,
            "description": benchmark.description,
            "expected_dominant": expected,
            "found_ranking": ranking,
            "passed": passed,
        }
        summary.append(record)
        lines.append(
            f"| {benchmark.name} | {', '.join(expected)} | {', '.join(ranking)} | {'PASS' if passed else 'FAIL'} |"
        )
        result.parameter_sensitivity.to_csv(
            output / f"{benchmark.name}_sensitivity.csv", index=False
        )
    (output / "morris_benchmarks.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "morris_benchmarks.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all(item["passed"] for item in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
