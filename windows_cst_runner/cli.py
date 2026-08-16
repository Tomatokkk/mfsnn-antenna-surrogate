"""Command-line entry point for Windows CST collection."""

from __future__ import annotations

import argparse
import json

from shared.config import load_config
from .controller import CampaignController


def main(argv=None):
    parser = argparse.ArgumentParser(description="Windows CST 2025 automated data collector")
    parser.add_argument("command", choices=["doctor", "prepare", "build", "run", "package", "transfer", "gui"])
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
    if args.command == "doctor":
        print(json.dumps(controller.doctor(), indent=2, ensure_ascii=False))
    elif args.command == "prepare":
        controller.prepare(overwrite=args.fresh)
    elif args.command == "build":
        controller.run(resume=False, limit=1, build_only=True)
    elif args.command == "run":
        controller.run(resume=not args.fresh, limit=args.limit)
    elif args.command == "package":
        controller.package()
    elif args.command == "transfer":
        controller.transfer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
