"""Command-line interface for Rishe: the ``rishe`` console script.

It runs the Rust command line in ``src/cli.rs``, the same code as the binary
from ``cargo install rishe``, so commands, output and exit statuses match.
"""

from __future__ import annotations

import signal
import sys
from typing import List, Optional

from . import _core


def main(argv: Optional[List[str]] = None) -> int:
    """Run the CLI and return the process exit status (see ``docs/errors.md``)."""
    # Python's handler only sets a flag that the Rust loop never checks, so
    # Ctrl-C would not stop `rishe serve`; let the OS default end the process.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    # Anything Python printed must reach stdout before Rust writes past it.
    sys.stdout.flush()
    return _core._run_cli(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
