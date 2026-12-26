"""What was sent and what came back, on each record: only when the app asks for it.

    inference_tracker.init(DSN, content=True)      # or INFERENCE_TRACKER_CONTENT=1

Off by default: then nothing here runs, and a record has no content. On, a record's `input` is the call's own
arguments (its messages, prompt, settings) and `output` the answer, as JSON, with:

- files left out: an image, a video, bytes or text in base64 becomes a note of what it was
  ("[file left out: image/png, 1200000 bytes]"). An address (https://...) is kept, without a key in its query.
- headers and keys left out: a header is never read, a field named like a key ("api_key", "password") is
  "[key left out]", and so is anything that looks like one inside the text.
- a limit of 64 KB each: the longest texts lose their middle first, with a note of how much was cut.

A record that couldn't be sent is written to the app's log without its content. The Node library's content.ts does the
same, rule for rule, and the notes are written the way the server writes and reads them.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import date, datetime
from enum import Enum
from typing import Any

LIMIT = 64 * 1024  # bytes of JSON kept of each side
_MAX_DEPTH = 24
_MAX_ITEMS = 2000  # of one list or object
_MAX_NUMBERS = 64  # a longer list of numbers is an embedding or audio samples: only its length is kept

# Its letters, over several lines when it was wrapped; the words after it stay.
_DATA_URL = re.compile(
    r"data:([\w.+-]+/[\w.+-]+)?(?:;[\w=.+-]+)*;base64,([A-Za-z0-9+/_=-]*(?:\r?\n[A-Za-z0-9+/_=-]{40,})*)"
)
_BASE64 = re.compile(r"^[A-Za-z0-9+/_\s-]+={0,2}\s*$")
_BASE64_FROM = 512  # characters without a space that are still text (a long address, an id) stay
# A field with a key or password in it, whatever its case and separators. Not "max_tokens" or "tokens".
_SECRET_NAME = re.compile(
    r"(?:^|[_-])(?:api[_-]?key|apikey|authorization|password|passwd|secret|secret[_-]?key|access[_-]?key(?:[_-]?id)?"
    r"|(?:access|refresh|auth|session|bearer|id)[_-]?token|private[_-]?key|credentials?|client[_-]?secret|cookie)$",
    re.I,
)
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_HEADERS = re.compile(r"^(?:extra_|default_|request_|http_)?headers$", re.I)
# Keys by their shape, wherever they are in a text: OpenAI's and Anthropic's, Google's, AWS's, GitHub's, Slack's,
# a bearer token, a private key.
_SECRET_TEXT = re.compile(
    r"\b(?:sk|rk|pk)[-_][A-Za-z0-9_-]{20,}|\bAIza[A-Za-z0-9_-]{35}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{36,}|\bgithub_pat_[A-Za-z0-9_]{40,}|\bxox[abeprs]-[A-Za-z0-9-]{10,}"
    r"|\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"
)
# A parameter of an address that's a key. A signature stays: it opens that one file, and without it nothing shows it.
_KEY_IN_ADDRESS = re.compile(
    r"([?&](?:api[-_]?key|key|(?:access|auth|bearer)[-_]?token|token|client[-_]?secret|secret|password)=)"
    r"[^&\s\"'<>]{6,}",
    re.I,
)
REMOVED = "[key left out]"


def keep(value: Any) -> Any:
    """`value` as JSON that fits the limit, without files, headers or keys. None for nothing, and when it can't be
    read: content never gets in the way of the record."""
    try:
        if value is None:
            return None
        plain = _plain(value, 0)
        return None if plain is None or plain in ("", [], {}) else _fit(plain)
    except Exception:
        return None


def size(value: Any) -> int:
    """Bytes of JSON."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8", "replace"))


def _plain(value: Any, depth: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return _plain(value.value, depth)
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, int):
        return int(value) if abs(value) < 2**53 else str(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return note(None, len(value))
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if depth > _MAX_DEPTH:
        return "[...]"
    if isinstance(value, Mapping):
        return _object(value, depth)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if len(items) > _MAX_NUMBERS and all(type(v) in (int, float) for v in items[:_MAX_NUMBERS]):
            return f"[{len(items)} numbers left out]"
        kept = [_plain(v, depth + 1) for v in items[:_MAX_ITEMS]]
        return kept + [f"[{len(items) - _MAX_ITEMS} items left out]"] if len(items) > _MAX_ITEMS else kept
    if isinstance(value, type):
        return value.__name__  # the class an answer is parsed into
    if hasattr(value, "read"):
        return note(None, None)
    fields = _fields(value)
    return _object(fields, depth) if fields is not None else f"[{type(value).__name__}]"


def _object(value: Mapping[Any, Any], depth: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, v in value.items():
        name = str(name)
        if v is None or _left_out(v) or _HEADERS.match(name):
            continue
        if len(out) == _MAX_ITEMS:
            break
        # base64 next to what it is: {"type": "base64", "media_type": "image/png", "data": "..."}, {"mime_type", "data"}
        if name in ("data", "b64_json", "image_bytes", "video_bytes", "blob") and isinstance(v, (str, bytes)):
            kind = value.get("media_type") or value.get("mime_type") or value.get("mimeType") or value.get("format")
            if isinstance(v, bytes) or (len(v) > 64 and _BASE64.match(v)):
                out[name] = note(kind, len(v) if isinstance(v, bytes) else len(v) * 3 // 4)
                continue
        out[name] = REMOVED if isinstance(v, (str, bytes)) and _is_secret(name) else _plain(v, depth + 1)
    return out


def _is_secret(name: str) -> bool:
    return _SECRET_NAME.search(_CAMEL.sub("_", name)) is not None  # openaiApiKey is openai_Api_Key


def _left_out(value: Any) -> bool:
    """An SDK's marker for an argument that wasn't given."""
    return type(value).__name__ in ("Omit", "NotGiven", "NotGivenOr")


def _fields(value: Any) -> Mapping[str, Any] | None:
    """The fields of an SDK's object (pydantic's, a dataclass, a plain class of the SDK's)."""
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="python", exclude_none=True, warnings=False)
        except TypeError:
            return dump()
        except Exception:
            pass
    for name in ("to_dict", "dict"):
        dump = getattr(value, name, None)
        if callable(dump):
            try:
                found = dump()
                if isinstance(found, Mapping):
                    return found
            except Exception:
                pass
    found = getattr(value, "__dict__", None)
    return {k: v for k, v in found.items() if not k.startswith("_")} if isinstance(found, dict) and found else None


def _text(value: str) -> str:
    # Wrapped base64 has long lines: a list of short words, one a line, is a text.
    start = value[:_BASE64_FROM]
    if len(value) >= _BASE64_FROM and " " not in start and "\n" not in start[:40] and _BASE64.match(value):
        return note(None, len(value) * 3 // 4)
    if "base64," in value:
        value = _DATA_URL.sub(lambda m: note(m[1], len(m[2]) * 3 // 4), value)
    if "://" in value:
        value = _KEY_IN_ADDRESS.sub(rf"\1{REMOVED}", value)
    return _SECRET_TEXT.sub(REMOVED, value)


def note(kind: Any, size: int | None) -> str:
    """What stands where a file was."""
    what = kind if isinstance(kind, str) and kind else "unknown type"
    return f"[file left out: {what}{'' if size is None else f', {size} bytes'}]"


def _fit(value: Any) -> Any:
    """Under the limit: the longest texts are cut first, then harder; a list of many small things loses its middle."""
    if size(value) <= LIMIT:
        return value
    for longest in (16_000, 4_000, 1_000, 250):
        shorter = _shorten(value, longest)
        if size(shorter) <= LIMIT:
            return shorter
    value = _shorten(value, 250)
    for most in (200, 50, 10):
        thinner = _thin(value, most)
        if size(thinner) <= LIMIT:
            return thinner
    text = json.dumps(_thin(value, 10), ensure_ascii=False, separators=(",", ":"), default=str)
    return cut(text, LIMIT // 4)  # at most 4 bytes a character


def cut(text: str, length: int) -> str:
    """The beginning and the end, with how much was between them."""
    half = length // 2
    if len(text) <= length:
        return text
    return f"{text[:half]}\n[{len(text) - 2 * half} characters left out]\n{text[-half:]}"


def _shorten(value: Any, longest: int) -> Any:
    if isinstance(value, str):
        return cut(value, longest)
    if isinstance(value, dict):
        return {k: _shorten(v, longest) for k, v in value.items()}
    if isinstance(value, list):
        return [_shorten(v, longest) for v in value]
    return value


def _thin(value: Any, most: int) -> Any:
    if isinstance(value, dict):
        kept = dict(list(value.items())[: most * 2])
        return {k: _thin(v, most) for k, v in kept.items()}
    if isinstance(value, list):
        if len(value) > most:  # the start says what was asked, the end what it came to
            first = most // 4
            value = [*value[:first], f"[{len(value) - most} items left out]", *value[-(most - first) :]]
        return [_thin(v, most) for v in value]
    return value
