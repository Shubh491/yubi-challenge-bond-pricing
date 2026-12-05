"""Coupon schedule generation, business-day adjustments, and cash flow construction."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import NamedTuple

from bondengine.daycount import days_in_month, get_day_count_convention
from bondengine.exceptions import (
    InvalidBusinessDayConventionError,
    InvalidDateRangeError,
    InvalidFrequencyError,
    InvalidMaturityError,
    InvalidTermSheetError,
)
from bondengine.precision import NumericLike, decimal_context, to_decimal

VALID_FREQUENCIES: tuple[int, ...] = (0, 1, 2, 4, 12)
VALID_BUSINESS_DAY_CONVENTIONS: tuple[str, ...] = ("none", "following", "modified_following")


def _validate_plain_date(value: object, field_name: str) -> date:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise InvalidTermSheetError(f"{field_name} must be a datetime.date instance, got {type(value).__name__}")
    return value


def is_business_day(d: date, holidays: Collection[date] = ()) -> bool:
    """Return True if *d* is Monday–Friday and not in *holidays*."""
    if d.weekday() >= 5:
        return False
    return d not in holidays


def adjust_business_day(d: date, convention: str, holidays: Collection[date] = ()) -> date:
    """Adjust a payment date according to *convention* ('none', 'following', 'modified_following')."""
    if convention not in VALID_BUSINESS_DAY_CONVENTIONS:
        raise InvalidBusinessDayConventionError(
            f"Unsupported business day convention {convention!r}; expected one of {VALID_BUSINESS_DAY_CONVENTIONS}"
        )
    if convention == "none" or is_business_day(d, holidays):
        return d

    holiday_set = holidays if isinstance(holidays, (set, frozenset)) else frozenset(holidays)

    if convention == "following":
        current = d
        while not is_business_day(current, holiday_set):
            current += timedelta(days=1)
        return current

    # modified_following
    current = d
    while not is_business_day(current, holiday_set):
        current += timedelta(days=1)
    if current.month != d.month:
        current = d
        while not is_business_day(current, holiday_set):
            current -= timedelta(days=1)
    return current


def subtract_months(anchor: date, months: int) -> date:
    """Subtract *months* >= 0 from *anchor*, clamping day to the target month's length."""
    if months < 0:
        raise InvalidDateRangeError(f"months must be non-negative, got {months}")
    total_months = anchor.year * 12 + (anchor.month - 1) - months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    target_day = min(anchor.day, days_in_month(target_year, target_month))
    return date(target_year, target_month, target_day)


class CashFlow(NamedTuple):
    """Ordered bond cash flow entry (payment date, monetary amount)."""

    date: date
    amount: Decimal


@dataclass(frozen=True)
class BondTermSheet:
    """Validated fixed-rate or zero-coupon bond term sheet."""

    id: str
    face_value: NumericLike
    coupon_rate: NumericLike
    frequency: int
    issue_date: date
    maturity_date: date
    day_count: str
    business_day_convention: str = "none"
    holidays: Collection[date] = field(default_factory=frozenset)
    end_of_month: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise InvalidTermSheetError("Bond id must be a non-empty string")

        face = to_decimal(self.face_value, "face_value")
        if face <= Decimal(0):
            raise InvalidTermSheetError(f"face_value must be positive, got {face}")
        object.__setattr__(self, "face_value", face)

        coupon = to_decimal(self.coupon_rate, "coupon_rate")
        if coupon < Decimal(0):
            raise InvalidTermSheetError(f"coupon_rate must be non-negative, got {coupon}")
        object.__setattr__(self, "coupon_rate", coupon)

        if isinstance(self.frequency, bool) or not isinstance(self.frequency, int):
            raise InvalidFrequencyError(f"frequency must be an integer, got {type(self.frequency).__name__}")
        if self.frequency not in VALID_FREQUENCIES:
            raise InvalidFrequencyError(
                f"Unsupported frequency {self.frequency}; expected one of {VALID_FREQUENCIES}"
            )

        if self.frequency == 0 and coupon != Decimal(0):
            raise InvalidTermSheetError("Zero-coupon bond (frequency=0) must have coupon_rate == 0")

        issue = _validate_plain_date(self.issue_date, "issue_date")
        maturity = _validate_plain_date(self.maturity_date, "maturity_date")
        if maturity <= issue:
            raise InvalidMaturityError(f"maturity_date ({maturity}) must be strictly after issue_date ({issue})")

        get_day_count_convention(self.day_count)

        if self.business_day_convention not in VALID_BUSINESS_DAY_CONVENTIONS:
            raise InvalidBusinessDayConventionError(
                f"Unsupported business day convention {self.business_day_convention!r}; "
                f"expected one of {VALID_BUSINESS_DAY_CONVENTIONS}"
            )

        normalized_holidays = frozenset(_validate_plain_date(h, "holiday") for h in self.holidays)
        object.__setattr__(self, "holidays", normalized_holidays)

        if not isinstance(self.end_of_month, bool):
            raise InvalidTermSheetError(
                f"end_of_month must be a bool, got {type(self.end_of_month).__name__}"
            )


@dataclass(frozen=True)
class CouponPeriod:
    """Single accrual and payment period in a bond schedule."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool
    notional_start: date


@dataclass(frozen=True)
class Schedule:
    """Complete bond payment and accrual schedule."""

    bond_id: str
    issue_date: date
    maturity_date: date
    periods: tuple[CouponPeriod, ...]
    cash_flows: tuple[CashFlow, ...]
    unadjusted_dates: tuple[date, ...]
    payment_dates: tuple[date, ...]

    def current_period(self, settlement_date: date) -> CouponPeriod:
        """Return the accrual period containing *settlement_date* (accrual_start <= settlement < accrual_end)."""
        _validate_plain_date(settlement_date, "settlement_date")
        if settlement_date < self.issue_date:
            raise InvalidDateRangeError(
                f"settlement_date ({settlement_date}) cannot precede issue_date ({self.issue_date})"
            )
        if settlement_date >= self.maturity_date:
            raise InvalidMaturityError(
                f"maturity_date ({self.maturity_date}) must be strictly after settlement_date ({settlement_date})"
            )
        for period in self.periods:
            if period.accrual_start <= settlement_date < period.accrual_end:
                return period
        raise InvalidDateRangeError(f"No accrual period covers settlement_date {settlement_date}")

    def remaining_cash_flows(self, settlement_date: date) -> tuple[CashFlow, ...]:
        """Return future cash flows for periods ending strictly after *settlement_date*."""
        _validate_plain_date(settlement_date, "settlement_date")
        if settlement_date < self.issue_date:
            raise InvalidDateRangeError(
                f"settlement_date ({settlement_date}) cannot precede issue_date ({self.issue_date})"
            )
        if settlement_date >= self.maturity_date:
            raise InvalidMaturityError(
                f"maturity_date ({self.maturity_date}) must be strictly after settlement_date ({settlement_date})"
            )
        return tuple(
            CashFlow(period.payment_date, period.total_amount)
            for period in self.periods
            if period.accrual_end > settlement_date
        )


def _is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def _move_to_end_of_month(d: date) -> date:
    return date(d.year, d.month, days_in_month(d.year, d.month))


def generate_schedule(bond: BondTermSheet) -> Schedule:
    """Generate backward-rolled coupon schedule and cash flows from *bond* term sheet."""
    holidays = bond.holidays
    convention = bond.business_day_convention
    dc = get_day_count_convention(bond.day_count)

    if bond.frequency == 0:
        pay_date = adjust_business_day(bond.maturity_date, convention, holidays)
        zero = Decimal(0)
        period_yf = dc.year_fraction(bond.issue_date, bond.maturity_date)
        period = CouponPeriod(
            accrual_start=bond.issue_date,
            accrual_end=bond.maturity_date,
            payment_date=pay_date,
            year_fraction=period_yf,
            coupon_amount=zero,
            principal_amount=bond.face_value,
            total_amount=bond.face_value,
            is_stub=False,
            notional_start=bond.issue_date,
        )
        cf = CashFlow(pay_date, bond.face_value)
        return Schedule(
            bond_id=bond.id,
            issue_date=bond.issue_date,
            maturity_date=bond.maturity_date,
            periods=(period,),
            cash_flows=(cf,),
            unadjusted_dates=(bond.maturity_date,),
            payment_dates=(pay_date,),
        )

    step_months = 12 // bond.frequency
    apply_eom = bond.end_of_month and _is_end_of_month(bond.maturity_date)

    # Step backward from maturity_date to prevent month-end drift; apply EOM roll when enabled.
    backward_dates: list[date] = [bond.maturity_date]
    step = 1
    while True:
        candidate = subtract_months(bond.maturity_date, step * step_months)
        if apply_eom:
            candidate = _move_to_end_of_month(candidate)
        if candidate <= bond.issue_date:
            prev_regular = candidate
            break
        backward_dates.append(candidate)
        step += 1

    coupon_end_dates = list(reversed(backward_dates))
    is_first_stub = bond.issue_date > prev_regular
    is_thirty_360 = bond.day_count in ("30/360 US", "30E/360")

    with decimal_context():
        regular_coupon = bond.face_value * (bond.coupon_rate / Decimal(bond.frequency))
        periods: list[CouponPeriod] = []
        cash_flows: list[CashFlow] = []
        payment_dates: list[date] = []

        accrual_start = bond.issue_date
        last_idx = len(coupon_end_dates) - 1

        for idx, accrual_end in enumerate(coupon_end_dates):
            is_stub = idx == 0 and is_first_stub
            notional_start = prev_regular if is_stub else accrual_start
            period_yf = dc.year_fraction(accrual_start, accrual_end)

            if is_thirty_360 and not is_stub:
                coupon_amt = regular_coupon
            else:
                coupon_amt = bond.face_value * bond.coupon_rate * period_yf

            principal_amt = bond.face_value if idx == last_idx else Decimal(0)
            total_amt = principal_amt + coupon_amt
            pay_date = adjust_business_day(accrual_end, convention, holidays)

            periods.append(
                CouponPeriod(
                    accrual_start=accrual_start,
                    accrual_end=accrual_end,
                    payment_date=pay_date,
                    year_fraction=period_yf,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_amount=total_amt,
                    is_stub=is_stub,
                    notional_start=notional_start,
                )
            )
            cash_flows.append(CashFlow(pay_date, total_amt))
            payment_dates.append(pay_date)
            accrual_start = accrual_end

    return Schedule(
        bond_id=bond.id,
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        periods=tuple(periods),
        cash_flows=tuple(cash_flows),
        unadjusted_dates=tuple(coupon_end_dates),
        payment_dates=tuple(payment_dates),
    )


def generate_cash_flows(bond: BondTermSheet) -> list[CashFlow]:
    """Return ordered (date, amount) cash flows for *bond*."""
    return list(generate_schedule(bond).cash_flows)
