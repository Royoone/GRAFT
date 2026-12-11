from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import BadZipFile

from .readout import ASSETS, CORRECTION_SETTINGS, DEFAULT_SOURCES, DEFAULT_TEMPLATE, compile_panel, predict


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def verify_assets(args):
    manifest = args.assets / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(f"Asset manifest not found: {manifest}. Extract graft-assets.tar.gz in the repository root.")
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        asset = args.assets / name
        if not asset.is_file():
            raise FileNotFoundError(f"Missing asset: {asset}. Extract graft-assets.tar.gz in the repository root.")
        checksum = hashlib.sha256()
        with asset.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {asset}")
        checked += 1
    print(f"Verified {checked} assets in {args.assets}")


def main(argv=None):
    cli = argparse.ArgumentParser(description="Predict drug-induced transcriptional responses with GRAFT.")
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify-assets", help="Verify the checksums of the distributed assets.")
    check.add_argument("--assets", type=Path, default=ASSETS)

    build = commands.add_parser("compile", help="Fit a genetic correction panel from a source set and a drug template.")
    build.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    build.add_argument("--queries", type=Path, required=True, help="CSV containing a unique drug ID in each drug row.")
    build.add_argument("--target-context", choices=CORRECTION_SETTINGS, default="external",
                       help="Genetic correction calibration for LINCS benchmarks or external targets (default: external).")
    infer = commands.add_parser("predict", help="Apply a compiled panel to measured target genetic responses.")
    infer.add_argument("--model", type=Path, required=True, help="Compiled panel NPZ.")
    for command in (build, infer):
        command.add_argument("--target", type=Path, required=True, help="Prepared target genetic assay NPZ.")
        command.add_argument("--output", type=Path, required=True, help="New output NPZ path.")

    train = commands.add_parser("train", help="Train new checkpoints from prepared source NPZs.")
    train.add_argument("--checkpoints", type=Path, required=True, help="New directory for the fitted checkpoints.")
    train.add_argument("--population-steps", type=positive_int, default=200)
    train.add_argument("--paired-steps", type=positive_int, default=480)
    train.add_argument("--uniform-weights", action="store_true", help="Use equal gene weights instead of weights_rest.")
    template = commands.add_parser("template", help="Rebuild the template catalogue from trained checkpoints.")
    template.add_argument("--checkpoints", type=Path, default=ASSETS / "checkpoints")
    template.add_argument("--output", type=Path, required=True, help="New catalogue NPZ path.")
    for command in (build, train, template):
        command.add_argument("--sources", type=Path, default=DEFAULT_SOURCES, help="Directory of prepared source NPZs.")
        command.add_argument("--source-cells", nargs="+", help="Ordered source file stems, without .npz.")
    for command in (train, template):
        command.add_argument("--seeds", nargs="+", type=int, default=(52, 229, 564))
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--threads", type=positive_int, default=1, help="PyTorch CPU thread count.")

    args = cli.parse_args(argv)
    handlers = {"verify-assets": verify_assets, "compile": compile_panel, "predict": predict}
    try:
        if args.command in ("train", "template"):
            if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
                raise ValueError("Seeds must be distinct integers from 0 through 2^32−1.")
            try:
                from .training import build_template, train as fit
            except ImportError as exc:
                raise RuntimeError("Training and template rebuilding require PyTorch. Install the training extra.") from exc
            handlers.update(train=fit, template=build_template)
        handlers[args.command](args)
    except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        cli.exit(1, f"Error: {exc}\n")
    return 0
