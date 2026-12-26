"""What a run made for the user, and whether it reached them.

    inference_tracker.output("photo_2", type="image", url=photo.url)
    inference_tracker.output("answer", text=answer)
    inference_tracker.output("photo_3", type="image", url=photo.url, delivered=False)   # made, but never shown

The first argument is the app's own id for the result, one that never changes: the same as output_id when a user
rates it. The run is the current one (context(run_id=...), or the request's), or run_id. Sent again for the same
run and id, it updates what's there: what's left out stays. Sent in the background with the key the records use;
never blocks, never raises, and does nothing without init().
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any

from . import _client, _content
from ._context import _clean, current

logger = logging.getLogger("inference_tracker")

TYPES = ("text", "image", "video", "audio", "file")
_MAX_URL = 4000


def output(
    output: Any = None,
    *,
    type: str | None = None,
    url: str | None = None,
    text: str | None = None,
    delivered: bool | None = None,
    run_id: Any = None,
    created_at: float | None = None,
) -> None:
    """Records one result of a run. Give its address (url) or its words (text). type is "text", "image", "video",
    "audio" or "file": "text" when left out and there's a text, "file" when there's a url. delivered: True when it
    reached the user, False when it never did; left out, nothing is said about it. created_at is in seconds since
    1970, now when left out."""
    try:
        if not _client.active():
            return
        ctx = current()
        run = (_clean(run_id) if run_id is not None else None) or ctx.run_id
        if run is None:
            logger.warning("inference_tracker: output() needs a run: call it inside context(run_id=...) or pass run_id")
            return
        address = _address(url)
        if type is not None and type not in TYPES:
            logger.warning("inference_tracker: output type %r isn't one of %s; sent as a file", type, ", ".join(TYPES))
            type = "file"
        # An output is a text or a file, never both; the server refuses one that says it's both.
        if address or (type is not None and type != "text"):
            if text:
                logger.warning("inference_tracker: an output is a file or a text, not both; its text isn't sent")
            text, type = None, "file" if type in (None, "text") else type
        elif text is not None:
            type = "text"
        if type is None and address is None and text is None and delivered is None:
            logger.warning("inference_tracker: output() needs a url, a text or delivered")
            return
        if not isinstance(created_at, (int, float)) or not math.isfinite(created_at) or created_at <= 0:
            created_at = round(time.time(), 3)
        body: dict[str, Any] = {
            "run_id": run,
            "output": _clean(output) if output is not None else None,
            "type": type,
            "url": address,
            "text": _content.keep(str(text)) if text else text,
            "delivered": bool(delivered) if delivered is not None else None,
            "created_at": created_at,
        }
        client = _client.client_of(ctx.project)
        if client is not None:
            client.output({k: v for k, v in body.items() if v is not None})
    except Exception:
        logger.exception("inference_tracker: could not record an output")


def _address(url: Any) -> str | None:
    if url is None:
        return None
    if str(url).strip() == "":
        return ""  # takes the address back
    if not isinstance(url, str) or not re.match(r"^https://", url.strip(), re.I) or len(url) > _MAX_URL:
        # A file's own bytes (data:...) aren't sent, only where it is.
        logger.warning("inference_tracker: an output's url is an https:// address of at most %s characters", _MAX_URL)
        return None
    return url.strip()
