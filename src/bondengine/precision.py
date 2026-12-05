"""Deterministic Decimal arithmetic context and conversion utilities."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from typing import Iterator, Union

from bondengine.exceptions import BondEngineError

DECIMAL_PRECISION = 28
DECIMAL_ROUNDING = ROUND_HALF_EVEN

NumericLike = Union[Decimal, int, str]


@contextmanager
def decimal_context() -> Iterator[None]:
    """Run Decimal operations with fixed precision=28 and ROUND_HALF_EVEN."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        ctx.rounding = DECIMAL_ROUNDING
        yield


def to_decimal(value: Union[NumericLike, float], field_name: str = "value") -> Decimal:
    """Convert numeric input to a finite Decimal without binary float drift when passed int/str/Decimal."""
    if isinstance(value, bool):
        raise BondEngineError(f"{field_name} must be numeric, got bool")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        try:
            result = Decimal(value.strip())
        except InvalidOperation as exc:
            raise BondEngineError(f"Invalid decimal string for {field_name}: {value!r}") from exc
    elif isinstance(value, float):
        try:
            result = Decimal(str(value))
        except InvalidOperation as exc:
            raise BondEngineError(f"Invalid float for {field_name}: {value!r}") from exc
    else:
        raise BondEngineError(f"Unsupported type for {field_name}: {type(value).__name__}")

    if not result.is_finite():
        raise BondEngineError(f"{field_name} must be finite, got {value!r}")
    return result
