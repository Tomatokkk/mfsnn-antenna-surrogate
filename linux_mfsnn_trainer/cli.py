"""Linux command-line interface for ingesting, training and predicting."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import json
from pathlib import Path

from shared.config import load_config, workspace_path
from .pipeline import predict_curve, train_campaign


def _prediction_parameters(items, legacy_w=None, legacy_l=None):
    parameters = {}
    if legacy_w is not None:
        parameters["W"] = legacy_w
    if legacy_l is not None:
        parameters["L"] = legacy_l
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}; expected NAME=VALUE")
        name, value = item.split("=", 1)
        name = name.strip()
        if not name or name == "frequency":
            raise ValueError(f"Invalid design-variable name in --param {item!r}")
        parameters[name] = float(value)
    return parameters


def _unpack(package: Path, destination: Path):
    checksum_file = package.with_suffix(package.suffix + ".sha256")
    if checksum_file.exists():
        expected = checksum_file.read_text(encoding="utf-8").split()[0]
        digest = hashlib.sha256(package.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError("Package checksum verification failed")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(package, "r:gz") as archive:
        destination_root = destination.resolve()
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination_root not in target.parents and target != destination_root:
                raise ValueError(f"Unsafe path in package: {member.name}")
        archive.extractall(destination)
    print(f"Imported CST data to {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Linux MFSNN trainer for CST datasets")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", default="configs/antenna1_paper.json")
    train_parser.add_argument("--workspace", default=None, help="override project workspace")
    unpack_parser = subparsers.add_parser("unpack")
    unpack_parser.add_argument("package")
    unpack_parser.add_argument("--config", default="configs/antenna1_paper.json")
    unpack_parser.add_argument("--workspace", default=None, help="override project workspace")
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--model", required=True)
    predict_parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="repeat once for every design variable",
    )
    predict_parser.add_argument("--W", type=float, help="legacy shortcut for Antenna 1")
    predict_parser.add_argument("--L", type=float, help="legacy shortcut for Antenna 1")
    predict_parser.add_argument("--output", default="prediction.csv")
    inspect_parser = subparsers.add_parser("inspect-model")
    inspect_parser.add_argument("--model", required=True)
    subparsers.add_parser("trainer-doctor")
    serve_parser = subparsers.add_parser("serve-model")
    serve_parser.add_argument("--model", required=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        config = load_config(args.config)
        if args.workspace:
            config["project"]["workspace"] = args.workspace
        train_campaign(config)
    elif args.command == "unpack":
        if args.workspace:
            destination = Path(args.workspace)
        else:
            destination = workspace_path(load_config(args.config))
        _unpack(Path(args.package), destination)
    elif args.command == "predict":
        parameters = _prediction_parameters(args.param, args.W, args.L)
        frame = predict_curve(args.model, parameters, args.output)
        print(f"Saved {len(frame)} predicted frequency points to {args.output}")
    elif args.command == "inspect-model":
        from .pipeline import inspect_model_checkpoint

        print(json.dumps(inspect_model_checkpoint(args.model), ensure_ascii=False))
    elif args.command == "trainer-doctor":
        import torch

        print(
            json.dumps(
                {
                    "status": "ok",
                    "torch_version": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "device": "cuda" if torch.cuda.is_available() else "cpu",
                    "config_schema_version": 3,
                    "features": ["paper_affine_v1"],
                },
                ensure_ascii=False,
            )
        )
    elif args.command == "serve-model":
        from optimization.mfsnn_surrogate import serve_model

        return serve_model(args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
