"""Execute LLM-generated factor code in a restricted namespace.

The coder agent must produce a module exposing::

    def compute_factor(md) -> pandas.DataFrame  # date x ticker scores

We exec that source with a curated set of safe builtins and a small allow-list of
modules (numpy, pandas). Dangerous builtins (open, exec, eval, __import__, etc.)
are removed, and imports are intercepted so the code can only touch the allow-list.
This is a pragmatic guard for a research tool, not a hardened multi-tenant sandbox.
"""

from __future__ import annotations

import builtins as _builtins
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from afr.logging_utils import get_logger

log = get_logger(__name__)

_ALLOWED_MODULES = {"numpy", "np", "pandas", "pd", "math"}

_SAFE_BUILTINS = {
    name: getattr(_builtins, name)
    for name in (
        "abs", "min", "max", "sum", "len", "range", "enumerate", "zip", "map",
        "filter", "sorted", "list", "dict", "set", "tuple", "float", "int",
        "str", "bool", "round", "print", "isinstance", "getattr", "hasattr",
        "True", "False", "None",
    )
    if hasattr(_builtins, name)
}


class SandboxError(RuntimeError):
    pass


def _guarded_import(allowed: set[str]) -> Callable:
    real_import = _builtins.__import__

    def _imp(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in allowed and root not in {"math"}:
            raise SandboxError(f"Import of '{name}' is not allowed in generated factor code.")
        return real_import(name, globals, locals, fromlist, level)

    return _imp


@dataclass
class CompiledFactor:
    fn: Callable[[Any], pd.DataFrame]
    source: str
    namespace: dict


def compile_factor_code(source: str, *, func_name: str = "compute_factor") -> CompiledFactor:
    """Compile generated source and return a callable ``compute_factor``."""
    forbidden = ("__import__", "eval(", "exec(", "open(", "subprocess", "os.system", "socket")
    lowered = source
    for bad in forbidden:
        if bad in lowered:
            raise SandboxError(f"Generated code contains forbidden token: {bad!r}")

    safe_builtins = dict(_SAFE_BUILTINS)
    safe_builtins["__import__"] = _guarded_import(_ALLOWED_MODULES)

    ns: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "pd": pd,
        "pandas": pd,
    }
    try:
        code = compile(source, "<generated_factor>", "exec")
        exec(code, ns)  # noqa: S102 - intentional, sandboxed namespace
    except SandboxError:
        raise
    except Exception as e:
        raise SandboxError(f"Generated code failed to compile/exec: {e}") from e

    fn = ns.get(func_name)
    if not callable(fn):
        raise SandboxError(f"Generated code must define a callable '{func_name}(md)'.")
    return CompiledFactor(fn=fn, source=source, namespace=ns)


def safe_modules() -> dict[str, ModuleType]:  # pragma: no cover - convenience
    return {"np": np, "pd": pd}
