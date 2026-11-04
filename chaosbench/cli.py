"""The `chaosbench` command. A plain install only has what the fault proxy needs, so say what's missing."""

import sys


def main() -> None:
    try:
        from .run import main as run_main
    except ModuleNotFoundError as e:
        sys.exit(f"The benchmark needs {e.name}, which isn't installed. Install it with: pip install 'chaosbench[bench]'")
    run_main()
