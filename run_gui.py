#!/usr/bin/env python3
# run_gui.py

"""
Launch the PGPTracker Stage 2 Data Explorer GUI (Streamlit + Plotly).

This is a development convenience wrapper around ``pgptracker.gui.run_app``,
equivalent to ``pgptracker gui``. It starts a Streamlit server serving
``src/pgptracker/gui/app.py``.

Usage:
    python run_gui.py [--port PORT] [-v|--verbose]

Example:
    python run_gui.py --port 8502 --verbose

Default port: 8501 (Streamlit default).
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pgptracker.gui import run_app

DEFAULT_PORT = 8501


def setup_logging(verbose: bool):
    """
    Configure logging based on verbosity level.

    Args:
        verbose: If True, set to INFO level; otherwise WARNING
    """
    level = logging.INFO if verbose else logging.WARNING

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the GUI launcher."""
    parser = argparse.ArgumentParser(
        description="Launch PGPTracker Stage 2 Data Explorer GUI (Streamlit)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port number for the Streamlit server (default: {DEFAULT_PORT})"
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        metavar="PATH",
        help="Optional Stage 2 directory (single run or parent folder) or stage2_final.tar.gz archive to auto-load",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging (INFO level)"
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    # Configure logging
    setup_logging(args.verbose)

    if args.verbose:
        print("=" * 60)
        print("PGPTracker Stage 2 Data Explorer (Streamlit)")
        print("=" * 60)
        print(f"Starting server on http://localhost:{args.port}")
        print("Verbose logging: enabled")
        print("Press Ctrl+C to stop the server")
        print("=" * 60)

    if args.results_dir:
        run_app(results_dir=args.results_dir, port=args.port)
    else:
        run_app(port=args.port)


if __name__ == "__main__":
    main()
