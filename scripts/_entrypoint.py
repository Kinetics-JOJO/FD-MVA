"""Internal dispatcher for the frozen scripts/rebuild compatibility layout."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def dispatch(commands: dict[str, str]) -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("usage: python <group>/run.py <command> [arguments]\n")
        print("commands:")
        for name, module in commands.items():
            print(f"  {name:20s} {module}")
        raise SystemExit(0 if len(sys.argv) >= 2 else 2)
    command = sys.argv.pop(1)
    if command not in commands:
        raise SystemExit(f"unknown command {command!r}; choose from {', '.join(commands)}")
    root = Path(__file__).resolve().parents[1]
    for path in (root, root / "src", root / "scripts" / "rebuild"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    runpy.run_module(commands[command], run_name="__main__")
