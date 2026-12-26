"""Python loads a module of this name when it starts. `python -m inference_tracker run` puts this folder first on
the path, so tracking is on before the app's first line. Whatever goes wrong here, the app starts.

Another sitecustomize the environment has (a host's own, another tool's) runs too, as it would have."""

import os
import sys


def _start() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    shadowed = sys.modules.pop("sitecustomize", None)
    path = list(sys.path)
    sys.path[:] = [p for p in path if os.path.abspath(p or ".") != here]
    try:
        import sitecustomize  # noqa: F401  (the environment's own, now that this folder is off the path)
    except ImportError as e:
        if getattr(e, "name", None) != "sitecustomize":
            raise
    finally:
        sys.modules.setdefault("sitecustomize", shadowed)  # type: ignore[arg-type]

    if os.environ.get("INFERENCE_TRACKER_DSN", "").strip():
        import inference_tracker

        inference_tracker.init()


try:
    _start()
except Exception as e:
    print(f"inference_tracker: could not start; calls won't be recorded ({type(e).__name__}: {e})", file=sys.stderr)
