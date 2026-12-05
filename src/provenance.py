"""The code version an output was produced with, for result records, and the
provenance file the analysis scripts write next to their outputs."""

import json
import shlex
import subprocess
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def git_state() -> dict[str, object]:
    """The checkout's commit and whether tracked files have uncommitted
    changes (untracked outputs don't count); commit "unknown" and dirty None
    outside a git checkout."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except OSError, subprocess.CalledProcessError:
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def write_provenance(
    folder: Path,
    producer: str,
    inputs: Iterable[Path | str],
    outputs: Iterable[Path | str],
) -> Path:
    """Write `<producer>.provenance.json` in `folder`: the command that ran,
    its inputs and outputs, the code version, and the time (UTC)."""
    command = ["python", *sys.orig_argv[1:]]
    record = {
        "command": shlex.join(command),
        "inputs": sorted(str(p) for p in inputs),
        "outputs": sorted(str(p) for p in outputs),
        **git_state(),
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{producer}.provenance.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    return path
