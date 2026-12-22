"""Running R, for the tests that compare with one of its packages."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from typing import Any


def _env() -> dict[str, str]:
    """The environment without this Python's folders on PATH, whose DLLs can crash R on Windows."""
    prefix = os.path.normcase(sys.prefix)
    path = [
        d
        for d in os.environ.get("PATH", "").split(os.pathsep)
        if not os.path.normcase(d).startswith(prefix)
    ]
    return {**os.environ, "PATH": os.pathsep.join(path)}


def rscript(*packages: str) -> str | None:
    """Return the Rscript that has `packages` and jsonlite, or None."""
    exe = shutil.which("Rscript")
    if exe is None:
        return None
    there = " && ".join(
        f'requireNamespace("{package}", quietly=TRUE)' for package in (*packages, "jsonlite")
    )
    probe = subprocess.run(  # noqa: S603
        [exe, "-e", f"q(status = if ({there}) 0 else 1)"],
        capture_output=True,
        check=False,
        env=_env(),
    )
    return exe if probe.returncode == 0 else None


def run_r(exe: str, code: str, payload: Any, folder: Any) -> Any:
    """Return what `code` prints as JSON, given `payload` in a list of that name."""
    infile, script = folder / "payload.json", folder / "script.R"
    infile.write_text(json.dumps(payload))
    read = f'payload <- jsonlite::fromJSON("{infile.as_posix()}", simplifyVector = FALSE)\n'
    script.write_text(read + code)
    run = subprocess.run(  # noqa: S603
        [exe, str(script)], capture_output=True, text=True, check=True, env=_env()
    )
    return json.loads(run.stdout)
