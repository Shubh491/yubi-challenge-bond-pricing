from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.daycount import year_fraction
from bondengine.exceptions import (
    BondEngineError,
    InvalidSettlementError,
    InvalidYieldError,
    PriceOutOfRangeError,
)
from bondengine.precision import decimal_context
from bondengine.pricing import PriceResult, price_from_yield, yield_from_price
from bondengine.schedule import BondTermSheet, generate_schedule


def _make_bond(**overrides) -> BondTermSheet:
    defaults = {
        "id": "PRICE-TEST",
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "day_count": "30/360 US",
        "business_day_convention": "none",
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestReferencePricing:
    def test_r1_zero_coupon_pricing(self) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
        )
        res = price_from_yield(bond, date(2024, 1, 15), Decimal("0.05"))
        assert isinstance(res, PriceResult)
        with decimal_context():
            expected = Decimal("100") / (Decimal("1.05") ** 2)
        assert res.accrued == Decimal("0")
        assert res.dirty == res.clean
        assert abs(res.clean - expected) <= Decimal("1e-9")
        assert res.clean_per_100 == res.clean

    def test_r2_annual_10pct_bond_vs_closed_form_annuity(self) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.10"),
            frequency=1,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
            day_count="30/360 US",
        )
        y = Decimal("0.08")
        res = price_from_yield(bond, date(2024, 1, 15), y)
        with decimal_context():
            # Closed-form annuity + face PV: C*(1 - (1+y)^-n)/y + F*(1+y)^-n
            c = Decimal("10")
            f = Decimal("100")
            n = 3
            df_n = (Decimal("1") + y) ** (-n)
            closed_form = c * (Decimal("1") - df_n) / y + f * df_n
        assert res.accrued == Decimal("0")
        assert abs(res.clean - Decimal("105.154194")) <= Decimal("1e-5")
        assert abs(res.clean - closed_form) <= Decimal("1e-24")

    def test_r3_par_bond_semiannual_30_360_us_on_issue_and_coupon_date(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count="30/360 US",
        )
        for settlement in (date(2024, 1, 15), date(2025, 7, 15)):
            res = price_from_yield(bond, settlement, Decimal("0.06"))
            assert res.accrued == Decimal("0")
            assert abs(res.clean_per_100 - Decimal("100")) <= Decimal("1e-12")

    def test_r4_accrued_interest_semiannual_6pct_2_months(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count="30/360 US",
        )
        res = price_from_yield(bond, date(2024, 3, 15), Decimal("0.06"))
        assert abs(res.accrued_per_100 - Decimal("1")) <= Decimal("1e-20")
        assert abs(res.accrued - Decimal("10")) <= Decimal("1e-20")

    def test_r5_act_365f_par_coupon_near_100_due_to_period_length_variation(self) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count="ACT/365F",
        )
        res = price_from_yield(bond, date(2024, 1, 15), Decimal("0.06"))
        assert abs(res.clean - Decimal("100")) < Decimal("0.1")

    def test_short_first_stub_pricing_and_yield_roundtrip(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2028, 1, 15),
            maturity_date=date(2030, 8, 31),
            day_count="30/360 US",
        )
        settlement = date(2028, 2, 1)
        y = Decimal("0.055")
        res = price_from_yield(bond, settlement, y)
        y_solved = yield_from_price(bond, settlement, res.clean_per_100)
        assert abs(y_solved - y) <= Decimal("1e-12")

    def test_zero_coupon_yield_roundtrip(self) -> None:
        bond = _make_bond(
            face_value=Decimal("500"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            day_count="ACT/365F",
        )
        settlement = date(2025, 4, 10)
        y = Decimal("0.0725")
        res = price_from_yield(bond, settlement, y)
        y_solved = yield_from_price(bond, settlement, res.clean_per_100)
        assert abs(y_solved - y) <= Decimal("1e-12")

    @pytest.mark.parametrize(
        "freq,coupon,y_target",
        [
            (2, Decimal("0.06"), Decimal("-0.50")),
            (2, Decimal("0.06"), Decimal("-1.50")),
            (2, Decimal("0.06"), Decimal("5.00")),
            (0, Decimal("0"), Decimal("-0.50")),
        ],
    )
    def test_extreme_negative_and_high_yield_roundtrip(
        self,
        freq: int,
        coupon: Decimal,
        y_target: Decimal,
    ) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=coupon,
            frequency=freq,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="ACT/365F",
        )
        settlement = date(2024, 6, 1)
        res = price_from_yield(bond, settlement, y_target)
        y_solved = yield_from_price(bond, settlement, res.clean_per_100)
        assert abs(y_solved - y_target) <= Decimal("1e-12")

    def test_datetime_settlement_rejected(self) -> None:
        from datetime import datetime

        bond = _make_bond()
        with pytest.raises(InvalidSettlementError):
            price_from_yield(bond, datetime(2024, 6, 1), Decimal("0.05"))


class TestInvalidInputsR8:
    def test_r8_invalid_settlement_dates(self) -> None:
        bond = _make_bond(issue_date=date(2024, 1, 15), maturity_date=date(2026, 1, 15))
        with pytest.raises(InvalidSettlementError) as exc1:
            price_from_yield(bond, date(2026, 1, 15), Decimal("0.05"))
        assert isinstance(exc1.value, BondEngineError)

        with pytest.raises(InvalidSettlementError):
            price_from_yield(bond, date(2026, 2, 1), Decimal("0.05"))

        with pytest.raises(InvalidSettlementError):
            price_from_yield(bond, date(2024, 1, 14), Decimal("0.05"))

        with pytest.raises(InvalidSettlementError):
            yield_from_price(bond, date(2026, 1, 15), Decimal("100"))

        with pytest.raises(InvalidSettlementError):
            yield_from_price(bond, date(2024, 1, 14), Decimal("100"))

    def test_r8_invalid_yield_domain_and_non_decimal_or_nan(self) -> None:
        coupon_bond = _make_bond(frequency=2)
        zero_bond = _make_bond(frequency=0, coupon_rate=Decimal("0"))
        s = date(2024, 1, 15)

        with pytest.raises(InvalidYieldError):
            price_from_yield(coupon_bond, s, Decimal("-2"))
        with pytest.raises(InvalidYieldError):
            price_from_yield(coupon_bond, s, Decimal("-2.5"))
        with pytest.raises(InvalidYieldError):
            price_from_yield(zero_bond, s, Decimal("-1"))
        with pytest.raises(InvalidYieldError):
            price_from_yield(zero_bond, s, Decimal("-1.1"))

        for bad_y in (0.05, "0.05", Decimal("NaN"), Decimal("Infinity"), None, True):
            with pytest.raises(InvalidYieldError):
                price_from_yield(coupon_bond, s, bad_y)  # type: ignore[arg-type]

    def test_r8_invalid_clean_price(self) -> None:
        bond = _make_bond(frequency=2)
        s = date(2024, 1, 15)

        for bad_p in (Decimal("0"), Decimal("-10"), Decimal("NaN"), Decimal("Infinity")):
            with pytest.raises(PriceOutOfRangeError):
                yield_from_price(bond, s, bad_p)

        # Target unachievable on the 30th of a 31-day month under 30/360 US where w == 0
        # so P(y) -> CF_0 > 0 as y -> +inf.
        bond_eom = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 1, 31),
            maturity_date=date(2024, 7, 31),
            day_count="30/360 US",
        )
        with pytest.raises(PriceOutOfRangeError):
            yield_from_price(bond_eom, date(2024, 7, 30), Decimal("50"))


class TestPricingInvariants:
    @given(
        issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 12, 31)),
        term_days=st.integers(min_value=60, max_value=3650),
        frequency=st.sampled_from([1, 2, 4, 12]),
        day_count_name=st.sampled_from(
            ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"]
        ),
        settle_frac=st.floats(min_value=0.0, max_value=0.99, allow_nan=False),
        yield_val=st.decimals(min_value=Decimal("-0.02"), max_value=Decimal("0.50"), places=4),
        coupon_rate=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("0.12"), places=4),
    )
    @settings(max_examples=200, deadline=None, derandomize=True)
    def test_invariants_i1_i4_i6_random_bonds(
        self,
        issue: date,
        term_days: int,
        frequency: int,
        day_count_name: str,
        settle_frac: float,
        yield_val: Decimal,
        coupon_rate: Decimal,
    ) -> None:
        maturity = issue + timedelta(days=term_days)
        offset = int(term_days * settle_frac)
        if offset >= term_days:
            offset = term_days - 1
        settlement = issue + timedelta(days=offset)

        bond = BondTermSheet(
            id="INV",
            face_value=Decimal("1000"),
            coupon_rate=coupon_rate,
            frequency=frequency,
            issue_date=issue,
            maturity_date=maturity,
            day_count=day_count_name,
        )
        sched = generate_schedule(bond)
        p0 = sched.current_period(settlement)

        res = price_from_yield(bond, settlement, yield_val)

        # I6: Determinism — identical input gives identical Decimal outputs
        res2 = price_from_yield(bond, settlement, yield_val)
        assert res == res2

        # I4: dirty == clean + accrued (within 28-digit arithmetic) and accrued bounds
        assert abs(res.dirty - (res.clean + res.accrued)) <= Decimal("1e-24")
        if settlement == p0.accrual_start:
            assert res.accrued == Decimal("0")
        is_30_360_day30_before_31 = (
            day_count_name in ("30/360 US", "30E/360")
            and settlement.day == 30
            and p0.accrual_end.day == 31
            and (settlement.year, settlement.month) == (p0.accrual_end.year, p0.accrual_end.month)
            and year_fraction(p0.accrual_start, settlement, day_count_name)
            == year_fraction(p0.accrual_start, p0.accrual_end, day_count_name)
        )
        if is_30_360_day30_before_31:
            assert Decimal("0") <= res.accrued <= p0.coupon_amount
        else:
            assert Decimal("0") <= res.accrued < p0.coupon_amount

        # I1: yield_from_price(price_from_yield(y)) == y within 1e-12 and price within 1e-10 per 100
        solved_y = yield_from_price(bond, settlement, res.clean_per_100)
        assert abs(solved_y - yield_val) <= Decimal("1e-12")
        roundtrip = price_from_yield(bond, settlement, solved_y)
        assert abs(roundtrip.clean_per_100 - res.clean_per_100) <= Decimal("1e-10")

    @given(
        issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2030, 12, 31)),
        term_days=st.integers(min_value=60, max_value=3650),
        frequency=st.sampled_from([1, 2, 4, 12]),
        day_count_name=st.sampled_from(
            ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"]
        ),
        settle_frac=st.floats(min_value=0.0, max_value=0.95, allow_nan=False),
        y_low=st.decimals(min_value=Decimal("-0.02"), max_value=Decimal("0.40"), places=4),
        dy=st.decimals(min_value=Decimal("0.0001"), max_value=Decimal("0.10"), places=4),
    )
    @settings(max_examples=200, deadline=None, derandomize=True)
    def test_invariant_i2_price_strictly_decreasing_in_yield(
        self,
        issue: date,
        term_days: int,
        frequency: int,
        day_count_name: str,
        settle_frac: float,
        y_low: Decimal,
        dy: Decimal,
    ) -> None:
        maturity = issue + timedelta(days=term_days)
        settlement = issue + timedelta(days=min(int(term_days * settle_frac), term_days - 1))

        bond = BondTermSheet(
            id="INV-I2",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=frequency,
            issue_date=issue,
            maturity_date=maturity,
            day_count=day_count_name,
        )
        p0 = generate_schedule(bond).current_period(settlement)
        # Exclude the degenerate 0-remaining-time case on 30/360 when m == 1 and w == 0
        if (
            len(generate_schedule(bond).remaining_cash_flows(settlement)) == 1
            and year_fraction(settlement, p0.accrual_end, day_count_name) == Decimal("0")
        ):
            return

        y_high = y_low + dy
        p_low = price_from_yield(bond, settlement, y_low)
        p_high = price_from_yield(bond, settlement, y_high)
        assert p_low.dirty > p_high.dirty
        assert p_low.clean > p_high.clean
