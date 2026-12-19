"""The player spec `pxr[:<weights>][:KEY=VALUE...]`, as yamawake seats pxr (plugin) and arena.match reads it.

    parse("pxr:<weights>:device=cuda:sample=1")      # -> ("<weights>", {"device": "cuda", "sample": True})
    parse("pxr:sample=1")                            # -> (None, {"sample": True}): the published weights
"""
from __future__ import annotations

from typing import Any


def _flag(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"not a boolean: {v!r}")


OPTIONS = {"device": str, "fast": _flag, "sample": _flag, "seed": int, "threads": int, "amp": str}


def parse(spec: str, **options: Any) -> tuple[str | None, dict]:
    """The weights and load's settings of a spec `pxr[:<weights>][:KEY=VALUE...]`.

    Args:
        spec: The player spec.
        **options: The caller's options: those named in OPTIONS apply unless the spec sets them, others are ignored.

    Returns:
        (weights, settings): a registered name or a path (None: none given, the published weights), and load's keyword
        arguments.  A part with "=" is a setting, so a path with "=" in it is not taken for weights.

    Raises:
        ValueError: Not a pxr spec, a part without "=", a key not in OPTIONS, or a value that does not parse.
    """
    kind, _, rest = spec.partition(":")
    if kind != "pxr":
        raise ValueError(f"a pxr player is pxr[:<weights>][:KEY=VALUE...], got {spec!r}")
    parts = rest.split(":") if rest else []
    weights = parts.pop(0) if parts and "=" not in parts[0] else None
    got = {k: v for k, v in options.items() if k in OPTIONS and v is not None}
    for pair in parts:
        k, sep, v = pair.partition("=")
        if not sep or k not in OPTIONS:
            raise ValueError(f"{spec!r}: {pair!r} is not KEY=VALUE with KEY one of {', '.join(OPTIONS)}")
        got[k] = v
    return weights, {k: OPTIONS[k](v) for k, v in got.items()}
