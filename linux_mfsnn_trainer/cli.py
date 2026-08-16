"""Linux command-line interface for ingesting, training and predicting."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

from shared.config import load_config, workspace_path
from .pipeline import predict_curve, train_campaign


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
    predict_parser.add_argument("--W", type=float, required=True)
    predict_parser.add_argument("--L", type=float, required=True)
    predict_parser.add_argument("--output", default="prediction.csv")
    args = parser.parse_args(argv)
    if args.command == "train":
        config = load_config(args.config)
        if args.workspace:
            config["project"]["workspace"] = args.workspace
        train_campaign(config)
    elif args.command == "unpack":
        config = load_config(args.config)
        if args.workspace:
            config["project"]["workspace"] = args.workspace
        _unpack(Path(args.package), workspace_path(config))
    elif args.command == "predict":
        frame = predict_curve(args.model, args.W, args.L, args.output)
        print(f"Saved {len(frame)} predicted frequency points to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
