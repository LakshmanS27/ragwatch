"""Command line interface for ragwatch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from ragwatch.debugger import RAGWatch


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""

    parser = argparse.ArgumentParser(prog="ragwatch", description="Analyze and debug RAG pipeline runs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze a serialized RAG run from JSON.")
    analyze_parser.add_argument("path", type=Path, help="Path to a JSON file describing a RAG run.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        payload = json.loads(args.path.read_text(encoding="utf-8"))
        report = RAGWatch().analyze_run(payload)
        report.show()
        return 0

    parser.error("Unsupported command.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
