"""Turns tracking on without a line in the app:

    INFERENCE_TRACKER_DSN="https://<key>@<host>" python -m inference_tracker run uvicorn app:app
    INFERENCE_TRACKER_DSN="https://<key>@<host>" python -m inference_tracker run python worker.py

The command runs as it would have, in this process's place, with every Python process it starts tracked from its
first line (gunicorn's and uvicorn's workers too): Python itself loads _start/sitecustomize.py, which calls init()
with what the environment says. Without INFERENCE_TRACKER_DSN the command runs untracked.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

USAGE = "Usage: python -m inference_tracker run <command> [arguments]"
HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.join(HERE, "_start")


def environment(env: dict[str, str]) -> dict[str, str]:
    """The command's environment: the start folder first on Python's path, once."""
    rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != START]
    return {**env, "PYTHONPATH": os.pathsep.join([START, *rest])}


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "run":
        print(USAGE, file=sys.stderr)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    command = argv[1:]
    env = environment(dict(os.environ))
    # "python" is this Python, so the command finds this package wherever its own path would lead.
    # The rest is found as a shell would, then next to this Python (".venv/bin/python -m ... run uvicorn").
    program = sys.executable if command[0] in ("python", "python3") else shutil.which(command[0])
    program = program or shutil.which(command[0], path=os.path.dirname(sys.executable))
    if program is None:
        print(f"{command[0]}: command not found", file=sys.stderr)
        return 127
    if sys.platform == "win32":  # Windows has no exec: the command runs below this process
        return subprocess.call([program, *command[1:]], env=env)
    sys.stdout.flush()
    os.execve(program, [program, *command[1:]], env)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
