"""``python -m causalbase compile``: compile every kernel once, after installing."""

from __future__ import annotations

import argparse


def main() -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog="python -m causalbase", description="causalbase")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "compile", help="compile every kernel now, so that no first fit has to wait"
    )
    command.add_argument(
        "-j", "--jobs", type=int, default=-1, help="processes to use (-1, the default: all cores)"
    )
    jobs = parser.parse_args().jobs

    from causalbase import compile_kernels

    print("Compiling the kernels of causalbase, once per environment...", flush=True)
    print(f"Done in {compile_kernels(jobs):.0f} s.")


if __name__ == "__main__":
    main()
