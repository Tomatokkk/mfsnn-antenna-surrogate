"""Command-line entry point for Windows CST collection."""

from __future__ import annotations

import argparse
import json

from shared.config import load_config
from .controller import CampaignController
from .cst_worker import validate_antenna_recipe


def main(argv=None):
    parser = argparse.ArgumentParser(description="Windows CST 2025 automated data collector")
    parser.add_argument(
        "command",
        choices=["validate", "doctor", "prepare", "build", "approve", "calibrate", "run", "package", "transfer", "gui"],
    )
    parser.add_argument("--config", default="configs/antenna1_smoke.json")
    parser.add_argument("--fresh", action="store_true", help="regenerate task manifest")
    parser.add_argument("--limit", type=int, default=None, help="run at most this many tasks")
    args = parser.parse_args(argv)
    if args.command == "gui":
        from .gui import launch

        launch(args.config)
        return 0
    config = load_config(args.config)
    controller = CampaignController(config)
    if args.command == "validate":
        print(json.dumps(validate_antenna_recipe(config["antenna"]), indent=2, ensure_ascii=False))
    elif args.command == "doctor":
        print(json.dumps(controller.doctor(), indent=2, ensure_ascii=False))
    elif args.command == "prepare":
        controller.prepare(overwrite=args.fresh)
    elif args.command == "build":
        print(json.dumps(controller.build_preview(), indent=2, ensure_ascii=False))
    elif args.command == "approve":
        print(controller.approve_preview())
    elif args.command == "calibrate":
        print(json.dumps(controller.calibrate_fidelity(), indent=2, ensure_ascii=False))
    elif args.command == "run":
        controller.run(resume=not args.fresh, limit=args.limit)
    elif args.command == "package":
        controller.package()
    elif args.command == "transfer":
        controller.transfer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
