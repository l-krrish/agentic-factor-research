"""Validator agent: compile generated code and sanity-check its output.

Checks performed against a small slice of real data:
1. Code compiles in the sandbox and defines ``compute_factor``.
2. It runs without error and returns a DataFrame.
3. Output is aligned to the price panel (dates x tickers), numeric, not all-NaN.
4. No obvious look-ahead: the score on the last date must be computable from data
   up to that date (we verify the last row is finite for enough names).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from afr.agents.sandbox import SandboxError, compile_factor_code
from afr.data.schema import MarketData
from afr.logging_utils import get_logger

log = get_logger(__name__)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage: float = 0.0
    compiled: object | None = None

    @property
    def message(self) -> str:
        return "; ".join(self.errors) if self.errors else "ok"


def validate_factor_code(source: str, md: MarketData) -> ValidationResult:
    res = ValidationResult(ok=False)
    try:
        compiled = compile_factor_code(source)
    except SandboxError as e:
        res.errors.append(str(e))
        return res

    # Run on a recent slice for speed.
    sample = md.slice(start=str(md.dates[max(0, len(md.dates) - 400)].date()))
    try:
        out = compiled.fn(sample)
    except Exception as e:
        res.errors.append(f"Execution error: {e}")
        return res

    if not isinstance(out, pd.DataFrame):
        res.errors.append(f"compute_factor must return a DataFrame, got {type(out).__name__}.")
        return res

    out = out.reindex(index=sample.prices.index, columns=sample.prices.columns)
    if not np.issubdtype(out.values.dtype, np.number):
        try:
            out = out.astype(float)
        except Exception:
            res.errors.append("Factor output is not numeric.")
            return res

    finite = np.isfinite(out.values)
    coverage = float(finite.mean())
    res.coverage = coverage
    if coverage == 0.0:
        res.errors.append("Factor output is entirely NaN/inf.")
        return res

    last_row_cov = float(np.isfinite(out.iloc[-1].values).mean())
    if last_row_cov < 0.3:
        res.warnings.append(
            f"Only {last_row_cov:.0%} of names have a finite score on the last date."
        )
    if coverage < 0.2:
        res.warnings.append(f"Low overall coverage ({coverage:.0%}).")

    res.ok = True
    res.compiled = compiled
    log.info("Validation passed | coverage=%.0f%% warnings=%d", 100 * coverage, len(res.warnings))
    return res
