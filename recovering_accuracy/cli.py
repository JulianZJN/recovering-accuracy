"""Command-line re-selection on a validation archive."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .adapters import from_manifest
from .scores import FOLD_SEED
from .selection import RULES, SCOPES, select


def main(argv=None):
    parser = argparse.ArgumentParser(prog="recovering-accuracy")
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("select", help="Score checkpoints using validation predictions.")
    cmd.add_argument("manifest", type=Path)
    cmd.add_argument("--rule", choices=RULES, default="cal_brier")
    cmd.add_argument("--scope", choices=SCOPES, default="all_evaluated")
    cmd.add_argument("--seed", type=int, default=FOLD_SEED)
    cmd.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = select(from_manifest(args.manifest), rule=args.rule, scope=args.scope, seed=args.seed)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    payload = dict(rule=args.rule, scope=args.scope, **asdict(result))
    report = json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
