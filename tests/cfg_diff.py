"""A recursive diff of two configs, as a dict of path -> (left, right), for the tests that prove a task differs from its parent by one change."""

from __future__ import annotations

import dataclasses
from enum import Enum


def flatten(obj, path: str = "") -> dict[str, object]:
    """Every leaf of a config under its dotted path. Dataclasses, dicts, lists and tuples are walked; a function or class is its qualified name."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
        out = {f"{path}.__class__": f"{type(obj).__module__}.{type(obj).__qualname__}"}
        for name, value in fields.items():
            out.update(flatten(value, f"{path}.{name}"))
        return out
    if isinstance(obj, dict):
        out = {f"{path}.__keys__": tuple(map(str, obj))}
        for key, value in obj.items():
            out.update(flatten(value, f"{path}[{key!r}]"))
        return out
    if isinstance(obj, (list, tuple)):
        out = {f"{path}.__len__": len(obj)}
        for i, value in enumerate(obj):
            out.update(flatten(value, f"{path}[{i}]"))
        return out
    if isinstance(obj, type) or callable(obj) and hasattr(obj, "__qualname__"):
        return {path: f"{getattr(obj, '__module__', '')}.{obj.__qualname__}"}
    if isinstance(obj, Enum):
        return {path: str(obj)}
    return {path: obj}


def diff(a, b) -> dict[str, tuple[object, object]]:
    """The paths at which two configs differ; a path present on one side only shows as <absent>."""
    left, right = flatten(a), flatten(b)
    absent = "<absent>"
    return {p: (left.get(p, absent), right.get(p, absent)) for p in sorted(set(left) | set(right)) if _differs(left.get(p, absent), right.get(p, absent))}


def _differs(x, y) -> bool:
    try:
        return bool(x != y)
    except Exception:
        return repr(x) != repr(y)
