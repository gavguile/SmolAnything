"""Command-line tool `lap` (called through bin/lap)."""

from __future__ import annotations

import argparse
import sys

from llm_assisted_pruning import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lap", description="Find and optimize parts of an ONNX model that can be "
                                "approximated, simplified or removed.")
    p.add_argument("--version", action="version", version=f"lap {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create a study directory")
    s.add_argument("study")
    s.add_argument("--model", required=True, help="path to the .onnx model")
    s.add_argument("--calibration", required=True, help="directory with one <input_name>.npy per model input")

    s = sub.add_parser("analyze", help="prepare the base model, find regions, write report sections 1-3")
    s.add_argument("study")
    s.add_argument("--force", action="store_true", help="rebuild the base model even if it is up to date")

    for name, hlp in (("fit", "fit a replacement and print its effect (changes nothing)"),
                      ("apply", "fit, verify and apply a replacement")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("study")
        s.add_argument("region", help="region ID, e.g. R042")
        s.add_argument("replacement", help="remove | width=<k> | width=@<file> | rank=<r>")
        if name == "fit":
            s.add_argument("--full", action="store_true", help="fit and evaluate on the full search split")
        else:
            s.add_argument("--finding", required=True, help="finding ID from report section 4, e.g. F003")

    s = sub.add_parser("evaluate", help="global error of the current model")
    s.add_argument("study")
    s.add_argument("--quick", action="store_true", help="use the quick subset")

    s = sub.add_parser("undo", help="remove an edit and all later edits")
    s.add_argument("study")
    s.add_argument("edit", help="edit ID, e.g. E003")

    s = sub.add_parser("finalize", help="final check, optimized model, report section 5")
    s.add_argument("study")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from llm_assisted_pruning import commands as C
    from llm_assisted_pruning.study import StudyError
    from llm_assisted_pruning.transforms import TransformError
    from llm_assisted_pruning.workspace import WorkspaceError
    from llm_assisted_pruning.loader import LoaderError
    from llm_assisted_pruning.data import DataError

    try:
        if args.command == "init":
            return C.cmd_init(args.study, args.model, args.calibration)
        if args.command == "analyze":
            return C.cmd_analyze(args.study, args.force)
        if args.command == "fit":
            return C.cmd_fit(args.study, args.region, args.replacement, args.full)
        if args.command == "apply":
            return C.cmd_apply(args.study, args.region, args.replacement, args.finding)
        if args.command == "evaluate":
            return C.cmd_evaluate(args.study, args.quick)
        if args.command == "undo":
            return C.cmd_undo(args.study, args.edit)
        if args.command == "finalize":
            return C.cmd_finalize(args.study)
    except (StudyError, TransformError, WorkspaceError, LoaderError, DataError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
