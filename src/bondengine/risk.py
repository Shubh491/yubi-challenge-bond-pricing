"""Analytical bond risk measures (Macaulay duration, modified duration, convexity, DV01)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bondengine.precision import decimal_context
from bondengine.pricing import (
    discounted_cash_flow_terms,
    validate_settlement,
    validate_yield,
)
from bondengine.schedule import BondTermSheet, generate_schedule

_DECIMAL_ZERO = Decimal("0")
_DECIMAL_ONE = Decimal("1")
_DECIMAL_BP = Decimal("0.0001")


@dataclass(frozen=True)
class RiskResult:
    """Analytical risk metrics evaluated on the bond's dirty price."""

    settlement: date
    yield_: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal


def risk_measures(
    bond: BondTermSheet,
    settlement: date,
    yield_: Decimal,
) -> RiskResult:
    """Compute Macaulay duration, modified duration, convexity, and DV01 on dirty price."""
    validate_settlement(bond, settlement)
    validate_yield(bond, yield_)
    sched = generate_schedule(bond)

    with decimal_context():
        f, terms = discounted_cash_flow_terms(bond, settlement, yield_, schedule=sched)
        f_dec = Decimal(f)
        one_plus_y_over_f = _DECIMAL_ONE + (yield_ / f_dec)

        dirty_price = sum((pv for _, _, pv in terms), _DECIMAL_ZERO)
        first_moment = sum((tau * pv for tau, _, pv in terms), _DECIMAL_ZERO)
        second_moment = sum((tau * (tau + _DECIMAL_ONE) * pv for tau, _, pv in terms), _DECIMAL_ZERO)

        macaulay = (first_moment / dirty_price) / f_dec
        modified = macaulay / one_plus_y_over_f
        convexity = (second_moment / (dirty_price * (one_plus_y_over_f ** 2))) / (f_dec ** 2)
        dv01 = modified * dirty_price * _DECIMAL_BP

        return RiskResult(
            settlement=settlement,
            yield_=yield_,
            macaulay_duration=macaulay,
            modified_duration=modified,
            convexity=convexity,
            dv01=dv01,
        )
