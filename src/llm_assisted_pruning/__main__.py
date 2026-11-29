"""Command-line tool `lap` (called through bin/lap)."""

import argparse

from llm_assisted_pruning import __version__


def main() -> None:
    parser = argparse.ArgumentParser(prog="lap", description="LLM-assisted pruning of ONNX models.")
    parser.add_argument("--version", action="version", version=f"lap {__version__}")
    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()
