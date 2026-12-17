"""Refresh local report figures after a successful training run."""

from __future__ import annotations

import sys
from pathlib import Path


def refresh_report_if_available() -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "report/generate_plots.py").is_file():
        return
    try:
        from report.generate_plots import refresh_report

        arguments = sys.argv[1:]
        output = None
        for index, value in enumerate(arguments):
            if value == "--output-dir" and index + 1 < len(arguments):
                output = arguments[index + 1]
            elif value.startswith("--output-dir="):
                output = value.split("=", 1)[1]
        extra = (Path(output).resolve(),) if output else ()
        refresh_report(extra_dirs=extra)
    except Exception as exc:
        # Figures must never turn a completed training run into a failed job.
        print(f"Report figures could not be refreshed: {exc}", flush=True)
