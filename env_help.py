"""A `--help` for the tools driven by environment variables.

These tools take no command-line arguments; with this, `--help` prints the
module's description and the environment variables it reads, then exits.
Tools with argparse do not use it.

Usage, as the first line of main():

    from env_help import help_if_requested
    help_if_requested(__doc__, __file__)

The list of variables is read from the source itself.
"""
from __future__ import annotations

import ast
import os
import re
import sys

_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")


def variables_read(path: str) -> list[tuple[str, str]]:
    """The environment variables the file reads, with their default value.

    The source is parsed, so a default that is itself a call, such as
    str(os.cpu_count() or 8), is read whole.
    """
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return []
    calls = sorted((node for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get" and ast.unparse(node.func.value) == "os.environ"
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str) and _NAME.fullmatch(node.args[0].value)),
                   key=lambda node: (node.lineno, node.col_offset))
    seen, out = set(), []
    for call in calls:
        name = call.args[0].value
        if name in seen:
            continue
        seen.add(name)
        if len(call.args) < 2:
            default = ""
        elif isinstance(call.args[1], ast.Constant):
            default = str(call.args[1].value)
        else:
            default = ast.unparse(call.args[1])
        out.append((name, default))
    return sorted(out)


def _shown_path(path: str) -> str:
    """The script path as typed from the project root (tools/x.py, not x.py)."""
    try:
        rel = os.path.relpath(os.path.abspath(path),
                              os.path.dirname(os.path.abspath(__file__)))
    except ValueError:                      # different drive on Windows
        return os.path.basename(path)
    return rel.replace(os.sep, "/")


def help_if_requested(docstring: str | None, path: str) -> None:
    """If -h or --help is on the command line, prints the help and exits."""
    if not any(a in ("-h", "--help", "/?") for a in sys.argv[1:]):
        return

    name = _shown_path(path)
    print((docstring or "").strip() or f"{name}: no description.")

    variables = variables_read(path)
    if variables:
        print("\nConfigured through ENVIRONMENT VARIABLES (not arguments):\n")
        width = max(len(n) for n, _ in variables)
        for n, default in variables:
            print(f"  {n:<{width}}  {'= ' + default if default else '(no default)'}")
        first = variables[0][0]
        print("\nExample:")
        if os.name == "nt":
            print(f"  $env:{first}='...'; python {name}")
        else:
            print(f"  {first}=... python {name}")

    sys.exit(0)
