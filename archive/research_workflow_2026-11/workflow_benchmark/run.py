"""Unified command entry: prepare / select / audit / extend / report / checks."""

import argparse
import sys
from pathlib import Path

STAGES = ("prepare", "select", "audit", "extend", "report", "checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--output", required=True, type=Path,
                        help="run directory outputs/workflow_benchmark_<stamp>")
    args = parser.parse_args()
    if args.stage != "prepare" and not args.output.is_dir():
        raise SystemExit(f"run directory does not exist: {args.output}")
    module = {"prepare": "prepare", "select": "stage_select", "audit": "audit",
              "extend": "extend", "report": "report", "checks": "checks"}[args.stage]
    sys.argv = [module, "--output", str(args.output)]
    import importlib
    importlib.import_module(module).main(args.output)


if __name__ == "__main__":
    main()
