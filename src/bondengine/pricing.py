"""High-precision Decimal bond pricing, accrued interest, reusable cash-flow grid, and yield solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, Overflow

from bondengine.daycount import get_day_count_convention
from bondengine.exceptions import (
    InvalidSettlementError,
    InvalidYieldError,
    PriceOutOfRangeError,
    YieldSolverError,
)
from bondengine.precision import decimal_context
from bondengine.schedule import BondTermSheet, Schedule, generate_schedule

_DECIMAL_ZERO = Decimal("0")
_DECIMAL_ONE = Decimal("1")
_DECIMAL_TWO = Decimal("2")
_DECIMAL_HUNDRED = Decimal("100")
_SOLVER_TOL = Decimal("1e-16")
_SOLVER_MAX_ITER = 200
_UPPER_YIELD_CAP = Decimal("1e9")


@dataclass(frozen=True)
class PriceResult:
    """Bond valuation output in absolute monetary amount and per-100 face terms."""

    settlement: date
    yield_: Decimal
    clean: Decimal
    dirty: Decimal
    accrued: Decimal
    clean_per_100: Decimal
    dirty_per_100: Decimal
    accrued_per_100: Decimal


@dataclass(frozen=True)
class CashFlowGrid:
    """Yield-independent cash-flow grid for repeated valuation, risk, and solving."""

    bond_id: str
    settlement: date
    frequency_eff: int
    face_value: Decimal
    taus: tuple[Decimal, ...]
    amounts: tuple[Decimal, ...]
    accrued: Decimal


def validate_settlement(bond: BondTermSheet, settlement: date) -> date:
    """Ensure *settlement* is a plain date satisfying issue_date <= settlement < maturity_date."""
    if not isinstance(settlement, date) or isinstance(settlement, datetime):
        raise InvalidSettlementError(
            f"settlement must be a datetime.date instance, got {type(settlement).__name__}"
        )
    if settlement < bond.issue_date or settlement >= bond.maturity_date:
        raise InvalidSettlementError(
            f"settlement ({settlement}) must satisfy issue_date ({bond.issue_date}) "
            f"<= settlement < maturity_date ({bond.maturity_date})"
        )
    return settlement


def validate_yield_for_frequency(frequency_eff: int, yield_: Decimal) -> Decimal:
    """Ensure *yield_* is a finite Decimal strictly above -frequency_eff."""
    if not isinstance(yield_, Decimal) or not yield_.is_finite():
        raise InvalidYieldError(f"yield_ must be a finite Decimal, got {yield_!r}")
    domain_limit = Decimal(-frequency_eff)
    if yield_ <= domain_limit:
        raise InvalidYieldError(
            f"yield_ ({yield_}) must be strictly greater than {domain_limit}"
        )
    return yield_


def validate_yield(bond: BondTermSheet, yield_: Decimal) -> Decimal:
    """Ensure *yield_* is a finite Decimal strictly above the domain limit (-f or -1)."""
    freq_eff = 1 if bond.frequency == 0 else bond.frequency
    return validate_yield_for_frequency(freq_eff, yield_)


def _validate_clean_price_per_100(clean_price_per_100: Decimal) -> Decimal:
    if isinstance(clean_price_per_100, bool) or not isinstance(clean_price_per_100, (Decimal, int)):
        raise PriceOutOfRangeError(
            f"clean_price_per_100 must be a finite Decimal or int, got {clean_price_per_100!r}"
        )
    price = Decimal(clean_price_per_100) if isinstance(clean_price_per_100, int) else clean_price_per_100
    if not price.is_finite() or price <= _DECIMAL_ZERO:
        raise PriceOutOfRangeError(
            f"clean_price_per_100 must be finite and > 0, got {clean_price_per_100!r}"
        )
    return price


def compute_accrued_interest(
    bond: BondTermSheet,
    settlement: date,
    schedule: Schedule | None = None,
) -> Decimal:
    """Compute accrued interest from period start to *settlement* using the bond's day count."""
    validate_settlement(bond, settlement)
    if bond.frequency == 0:
        return _DECIMAL_ZERO

    sched = schedule if schedule is not None else generate_schedule(bond)
    p0 = sched.current_period(settlement)
    if settlement == p0.accrual_start:
        return _DECIMAL_ZERO

    dc = get_day_count_convention(bond.day_count)
    with decimal_context():
        full_yf = dc.year_fraction(p0.accrual_start, p0.accrual_end)
        if full_yf == _DECIMAL_ZERO:
            return _DECIMAL_ZERO
        accrued_yf = dc.year_fraction(p0.accrual_start, settlement)
        return p0.coupon_amount * (accrued_yf / full_yf)


def build_grid(
    bond: BondTermSheet,
    settlement: date,
    schedule: Schedule | None = None,
) -> CashFlowGrid:
    """Build the yield-independent CashFlowGrid once for *bond* at *settlement*."""
    validate_settlement(bond, settlement)
    dc = get_day_count_convention(bond.day_count)

    with decimal_context():
        if bond.frequency == 0:
            t = dc.year_fraction(settlement, bond.maturity_date)
            return CashFlowGrid(
                bond_id=bond.id,
                settlement=settlement,
                frequency_eff=1,
                face_value=bond.face_value,
                taus=(t,),
                amounts=(bond.face_value,),
                accrued=_DECIMAL_ZERO,
            )

        sched = schedule if schedule is not None else generate_schedule(bond)
        p0 = sched.current_period(settlement)
        a0 = p0.accrual_start
        b0 = p0.accrual_end
        n0 = p0.notional_start

        if settlement == a0:
            accrued = _DECIMAL_ZERO
        else:
            full_yf = dc.year_fraction(a0, b0)
            if full_yf == _DECIMAL_ZERO:
                accrued = _DECIMAL_ZERO
            else:
                accrued = p0.coupon_amount * (dc.year_fraction(a0, settlement) / full_yf)

        w = dc.year_fraction(settlement, b0) / dc.year_fraction(n0, b0)
        remaining_periods = [p for p in sched.periods if p.accrual_end > settlement]
        taus = tuple(w + Decimal(j) for j in range(len(remaining_periods)))
        amounts = tuple(p.total_amount for p in remaining_periods)

        return CashFlowGrid(
            bond_id=bond.id,
            settlement=settlement,
            frequency_eff=bond.frequency,
            face_value=bond.face_value,
            taus=taus,
            amounts=amounts,
            accrued=accrued,
        )


def discounted_terms_from_grid(
    grid: CashFlowGrid,
    yield_: Decimal,
) -> list[tuple[Decimal, Decimal, Decimal]]:
    """Evaluate (tau_j, total_amount_j, pv_j) for all remaining cash flows in *grid*."""
    validate_yield_for_frequency(grid.frequency_eff, yield_)
    with decimal_context():
        base = _DECIMAL_ONE + (yield_ / Decimal(grid.frequency_eff))
        return [
            (tau_j, amt_j, amt_j * (base ** (-tau_j)))
            for tau_j, amt_j in zip(grid.taus, grid.amounts)
        ]


def discounted_cash_flow_terms(
    bond: BondTermSheet,
    settlement: date,
    yield_: Decimal,
    schedule: Schedule | None = None,
) -> tuple[int, list[tuple[Decimal, Decimal, Decimal]]]:
    """Return (effective_frequency, list of (tau_j, total_amount_j, pv_j)) for remaining flows."""
    validate_yield(bond, yield_)
    grid = build_grid(bond, settlement, schedule=schedule)
    return grid.frequency_eff, discounted_terms_from_grid(grid, yield_)


def _dirty_price_and_derivative_grid(
    grid: CashFlowGrid,
    yield_: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute (dirty_price, d(dirty_price)/dy) from *grid* inside decimal_context."""
    with decimal_context():
        terms = discounted_terms_from_grid(grid, yield_)
        dirty = sum((pv for _, _, pv in terms), _DECIMAL_ZERO)
        weighted_sum = sum((tau * pv for tau, _, pv in terms), _DECIMAL_ZERO)
        f_dec = Decimal(grid.frequency_eff)
        base = _DECIMAL_ONE + (yield_ / f_dec)
        deriv = -weighted_sum / (f_dec * base)
        return dirty, deriv


def price_from_yield(
    bond: BondTermSheet,
    settlement: date,
    yield_: Decimal,
) -> PriceResult:
    """Compute clean, dirty, and accrued prices (total and per 100 face) from yield."""
    validate_yield(bond, yield_)
    grid = build_grid(bond, settlement)

    with decimal_context():
        terms = discounted_terms_from_grid(grid, yield_)
        dirty = sum((pv for _, _, pv in terms), _DECIMAL_ZERO)
        clean = dirty - grid.accrued
        scale = _DECIMAL_HUNDRED / grid.face_value
        return PriceResult(
            settlement=settlement,
            yield_=yield_,
            clean=clean,
            dirty=dirty,
            accrued=grid.accrued,
            clean_per_100=clean * scale,
            dirty_per_100=dirty * scale,
            accrued_per_100=grid.accrued * scale,
        )


def _bracket_yield_root_grid(
    grid: CashFlowGrid,
    dirty_target: Decimal,
) -> tuple[Decimal, Decimal, Decimal | None]:
    """Find [lo, hi] bracketing P_dirty(y) == dirty_target on *grid*, or an exact hit."""
    domain_limit = Decimal(-grid.frequency_eff)

    with decimal_context():
        p_zero, _ = _dirty_price_and_derivative_grid(grid, _DECIMAL_ZERO)
        if p_zero == dirty_target:
            return _DECIMAL_ZERO, _DECIMAL_ZERO, _DECIMAL_ZERO

        if p_zero > dirty_target:
            lo = _DECIMAL_ZERO
            hi = _DECIMAL_ONE
            while True:
                p_hi, _ = _dirty_price_and_derivative_grid(grid, hi)
                if p_hi == dirty_target:
                    return hi, hi, hi
                if p_hi < dirty_target:
                    return lo, hi, None
                hi *= _DECIMAL_TWO
                if hi > _UPPER_YIELD_CAP:
                    raise PriceOutOfRangeError(
                        f"Target dirty price {dirty_target} is below achievable minimum at yield {_UPPER_YIELD_CAP}"
                    )

        # p_zero < dirty_target: root lies in (domain_limit, 0)
        hi = _DECIMAL_ZERO
        prev_fail = _DECIMAL_ZERO
        span = abs(domain_limit)
        delta = span * Decimal("0.5")
        lo: Decimal | None = None

        for _ in range(80):
            candidate = domain_limit + delta
            if candidate <= domain_limit:
                break
            try:
                p_cand, _ = _dirty_price_and_derivative_grid(grid, candidate)
            except Overflow:
                a, b = candidate, prev_fail
                for _ in range(80):
                    mid = (a + b) / _DECIMAL_TWO
                    try:
                        p_mid, _ = _dirty_price_and_derivative_grid(grid, mid)
                    except Overflow:
                        a = mid
                        continue
                    if p_mid == dirty_target:
                        return mid, mid, mid
                    if p_mid > dirty_target:
                        lo = mid
                        break
                    b = mid
                break

            if p_cand == dirty_target:
                return candidate, candidate, candidate
            if p_cand > dirty_target:
                lo = candidate
                break
            prev_fail = candidate
            delta /= Decimal("10")

        if lo is None:
            raise PriceOutOfRangeError(
                f"Target dirty price {dirty_target} exceeds achievable maximum in domain > {domain_limit}"
            )
        return lo, hi, None


def solve_yield_from_grid(
    grid: CashFlowGrid,
    clean_price_per_100: Decimal,
    initial_guess: Decimal | None = None,
) -> Decimal:
    """Solve for yield-to-maturity on a prebuilt *grid* using safeguarded Newton-Raphson."""
    clean_100 = _validate_clean_price_per_100(clean_price_per_100)

    with decimal_context():
        dirty_target = (clean_100 / _DECIMAL_HUNDRED) * grid.face_value + grid.accrued
        if dirty_target <= _DECIMAL_ZERO:
            raise PriceOutOfRangeError(f"Computed dirty target {dirty_target} must be positive")

        lo, hi, exact = _bracket_yield_root_grid(grid, dirty_target)
        if exact is not None:
            return exact

        if initial_guess is not None and lo < initial_guess < hi:
            y = initial_guess
        else:
            y = (lo + hi) / _DECIMAL_TWO

        for _ in range(_SOLVER_MAX_ITER):
            try:
                val, deriv = _dirty_price_and_derivative_grid(grid, y)
            except Overflow:
                y = (lo + hi) / _DECIMAL_TWO
                continue

            diff = val - dirty_target
            if diff == _DECIMAL_ZERO:
                return y
            if diff > _DECIMAL_ZERO:
                lo = y
            else:
                hi = y

            if deriv != _DECIMAL_ZERO:
                y_newton = y - (diff / deriv)
            else:
                y_newton = lo

            if lo < y_newton < hi:
                step = y_newton - y
                y = y_newton
                if abs(step) < _SOLVER_TOL:
                    return y
            else:
                y_mid = (lo + hi) / _DECIMAL_TWO
                y = y_mid
                if abs(hi - lo) < _SOLVER_TOL or y_mid == lo or y_mid == hi:
                    return y

        raise YieldSolverError(
            f"Yield solver did not converge within {_SOLVER_MAX_ITER} iterations for clean price {clean_100}"
        )


def yield_from_price(
    bond: BondTermSheet,
    settlement: date,
    clean_price_per_100: Decimal,
) -> Decimal:
    """Solve for yield-to-maturity from clean price per 100 face using safeguarded Newton-Raphson."""
    clean_100 = _validate_clean_price_per_100(clean_price_per_100)
    grid = build_grid(bond, settlement)
    return solve_yield_from_grid(grid, clean_100, initial_guess=bond.coupon_rate)
