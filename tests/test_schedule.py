from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.daycount import day_count, year_fraction
from bondengine.exceptions import (
    BondEngineError,
    InvalidBusinessDayConventionError,
    InvalidDateRangeError,
    InvalidFrequencyError,
    InvalidMaturityError,
    InvalidTermSheetError,
)
from bondengine.precision import decimal_context
from bondengine.schedule import (
    BondTermSheet,
    CashFlow,
    adjust_business_day,
    generate_cash_flows,
    generate_schedule,
    is_business_day,
    subtract_months,
)


def _make_bond(**overrides) -> BondTermSheet:
    defaults = {
        "id": "BOND-001",
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.05"),
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2026, 1, 15),
        "day_count": "30/360 US",
        "business_day_convention": "none",
        "holidays": (),
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestTermSheetValidation:
    def test_maturity_before_or_equal_issue_raises(self) -> None:
        with pytest.raises(InvalidMaturityError) as exc1:
            _make_bond(issue_date=date(2025, 1, 15), maturity_date=date(2025, 1, 15))
        assert isinstance(exc1.value, BondEngineError)

        with pytest.raises(InvalidMaturityError):
            _make_bond(issue_date=date(2025, 1, 16), maturity_date=date(2025, 1, 15))

    @pytest.mark.parametrize("bad_freq", [-1, 3, 5, 6, 8, 24])
    def test_invalid_frequency_raises(self, bad_freq: int) -> None:
        with pytest.raises(InvalidFrequencyError):
            _make_bond(frequency=bad_freq)

    def test_invalid_business_day_convention_raises(self) -> None:
        with pytest.raises(InvalidBusinessDayConventionError):
            _make_bond(business_day_convention="preceding")

    def test_zero_coupon_with_nonzero_rate_raises(self) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_bond(frequency=0, coupon_rate=Decimal("0.05"))

    def test_non_positive_face_or_negative_coupon_raises(self) -> None:
        with pytest.raises(InvalidTermSheetError):
            _make_bond(face_value=Decimal("0"))
        with pytest.raises(InvalidTermSheetError):
            _make_bond(face_value=Decimal("-100"))
        with pytest.raises(InvalidTermSheetError):
            _make_bond(coupon_rate=Decimal("-0.01"))
        with pytest.raises(InvalidTermSheetError):
            _make_bond(id="   ")


class TestMonthEndRolls:
    def test_subtract_months_preserves_anchor_across_short_months(self) -> None:
        anchor = date(2025, 3, 31)
        assert subtract_months(anchor, 1) == date(2025, 2, 28)
        assert subtract_months(anchor, 2) == date(2025, 1, 31)
        assert subtract_months(anchor, 13) == date(2024, 2, 29)  # 2024 leap
        assert subtract_months(anchor, 14) == date(2024, 1, 31)

    def test_monthly_schedule_from_31st_recovers_31_and_handles_feb_28_29(self) -> None:
        bond = _make_bond(
            frequency=12,
            issue_date=date(2023, 12, 31),
            maturity_date=date(2025, 3, 31),
        )
        sched = generate_schedule(bond)
        expected_dates = (
            date(2024, 1, 31),
            date(2024, 2, 29),
            date(2024, 3, 31),
            date(2024, 4, 30),
            date(2024, 5, 31),
            date(2024, 6, 30),
            date(2024, 7, 31),
            date(2024, 8, 31),
            date(2024, 9, 30),
            date(2024, 10, 31),
            date(2024, 11, 30),
            date(2024, 12, 31),
            date(2025, 1, 31),
            date(2025, 2, 28),
            date(2025, 3, 31),
        )
        assert sched.unadjusted_dates == expected_dates
        assert all(not p.is_stub for p in sched.periods)

    def test_annual_schedule_from_feb_29_leap_to_leap(self) -> None:
        bond = _make_bond(
            frequency=1,
            issue_date=date(2020, 2, 29),
            maturity_date=date(2024, 2, 29),
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2021, 2, 28),
            date(2022, 2, 28),
            date(2023, 2, 28),
            date(2024, 2, 29),
        )
        assert all(not p.is_stub for p in sched.periods)

    def test_century_2100_non_leap_feb_28(self) -> None:
        bond = _make_bond(
            frequency=12,
            issue_date=date(2099, 12, 31),
            maturity_date=date(2100, 3, 31),
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2100, 1, 31),
            date(2100, 2, 28),
            date(2100, 3, 31),
        )


class TestBusinessDayAdjustments:
    def test_weekend_and_holiday_detection(self) -> None:
        holidays = {date(2025, 3, 17)}
        assert is_business_day(date(2025, 3, 14), holidays) is True   # Friday
        assert is_business_day(date(2025, 3, 15), holidays) is False  # Saturday
        assert is_business_day(date(2025, 3, 16), holidays) is False  # Sunday
        assert is_business_day(date(2025, 3, 17), holidays) is False  # Holiday Monday
        assert is_business_day(date(2025, 3, 18), holidays) is True   # Tuesday

    def test_following_and_modified_following_across_month_end(self) -> None:
        # 2025-05-31 is Saturday
        d = date(2025, 5, 31)
        assert adjust_business_day(d, "none") == date(2025, 5, 31)
        assert adjust_business_day(d, "following") == date(2025, 6, 2)
        assert adjust_business_day(d, "modified_following") == date(2025, 5, 30)
        # If Friday 2025-05-30 is also a holiday, modified_following steps back to Thursday 2025-05-29
        assert adjust_business_day(d, "modified_following", {date(2025, 5, 30)}) == date(2025, 5, 29)

    def test_adjustment_applies_to_payment_dates_only(self) -> None:
        # 2024-09-15 is Sunday; 2025-03-15 is Saturday; 2025-03-17 is holiday
        bond = _make_bond(
            frequency=2,
            issue_date=date(2024, 3, 15),
            maturity_date=date(2025, 3, 15),
            business_day_convention="following",
            holidays=(date(2025, 3, 17),),
        )
        sched = generate_schedule(bond)
        # Unadjusted accrual dates remain exact 15th
        assert sched.unadjusted_dates == (date(2024, 9, 15), date(2025, 3, 15))
        assert sched.periods[0].accrual_start == date(2024, 3, 15)
        assert sched.periods[0].accrual_end == date(2024, 9, 15)
        assert sched.periods[1].accrual_start == date(2024, 9, 15)
        assert sched.periods[1].accrual_end == date(2025, 3, 15)
        # Payment dates are adjusted
        assert sched.payment_dates == (date(2024, 9, 16), date(2025, 3, 18))
        assert [cf.date for cf in sched.cash_flows] == [date(2024, 9, 16), date(2025, 3, 18)]


class TestStubAndZeroCouponAndCashFlows:
    def test_short_first_stub_prorated_coupon(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 3, 1),
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
            date(2026, 1, 15),
        )
        assert sched.periods[0].is_stub is True
        assert sched.periods[0].accrual_start == date(2024, 3, 1)
        assert sched.periods[0].notional_start == date(2024, 1, 15)
        assert all(not p.is_stub for p in sched.periods[1:])

        # 30/360 US: 2024-03-01..2024-07-15 = 134 days; 2024-01-15..2024-07-15 = 180 days
        expected_stub = Decimal("30") * (Decimal(134) / Decimal(360)) / (Decimal(180) / Decimal(360))
        assert abs(sched.periods[0].coupon_amount - expected_stub) <= Decimal("1e-25")
        assert sched.periods[1].coupon_amount == Decimal("30")
        assert sched.periods[2].coupon_amount == Decimal("30")
        assert sched.periods[3].coupon_amount == Decimal("30")
        assert sched.cash_flows[-1] == CashFlow(date(2026, 1, 15), Decimal("1030"))

    def test_single_period_short_stub_pays_face_plus_stub_coupon(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.08"),
            frequency=2,
            issue_date=date(2024, 10, 15),
            maturity_date=date(2025, 1, 15),
            day_count="30/360 US",
        )
        cfs = generate_cash_flows(bond)
        assert len(cfs) == 1
        # 90 / 180 of 40 = 20
        assert cfs[0] == CashFlow(date(2025, 1, 15), Decimal("1020"))

    def test_zero_coupon_bond(self) -> None:
        # 2025-06-01 is Sunday -> following adjusts to 2025-06-02
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2023, 6, 1),
            maturity_date=date(2025, 6, 1),
            business_day_convention="following",
        )
        sched = generate_schedule(bond)
        assert len(sched.periods) == 1
        assert sched.unadjusted_dates == (date(2025, 6, 1),)
        assert sched.payment_dates == (date(2025, 6, 2),)
        assert sched.cash_flows == (CashFlow(date(2025, 6, 2), Decimal("1000")),)

    def test_regular_bond_total_cash_flows_invariant_i5(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=4,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
        )
        sched = generate_schedule(bond)
        n = len(sched.periods)
        assert n == 8
        regular_coupon = Decimal("1000") * Decimal("0.05") / Decimal(4)
        total = sum((cf.amount for cf in sched.cash_flows), Decimal(0))
        assert total == Decimal("1000") + n * regular_coupon
        assert sched.cash_flows[-1].amount == Decimal("1000") + regular_coupon


class TestSettlementOnCouponDate:
    def test_settlement_on_coupon_date_has_zero_accrued_and_excludes_settled_coupon(self) -> None:
        bond = _make_bond(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="ACT/365F",
        )
        sched = generate_schedule(bond)
        settlement = date(2025, 1, 15)

        period = sched.current_period(settlement)
        assert period.accrual_start == date(2025, 1, 15)
        assert period.accrual_end == date(2025, 7, 15)
        assert day_count(period.accrual_start, settlement, bond.day_count) == 0

        remaining = sched.remaining_cash_flows(settlement)
        with decimal_context():
            c1 = Decimal("1000") * Decimal("0.06") * (Decimal(181) / Decimal(365))
            c2 = Decimal("1000") + Decimal("1000") * Decimal("0.06") * (Decimal(184) / Decimal(365))
        assert remaining == (
            CashFlow(date(2025, 7, 15), c1),
            CashFlow(date(2026, 1, 15), c2),
        )

    def test_settlement_on_issue_date_includes_all_cash_flows(self) -> None:
        bond = _make_bond(
            issue_date=date(2024, 1, 15),
            maturity_date=date(2025, 1, 15),
            frequency=2,
        )
        sched = generate_schedule(bond)
        assert sched.remaining_cash_flows(date(2024, 1, 15)) == sched.cash_flows

    def test_invalid_settlement_dates_raise(self) -> None:
        bond = _make_bond(issue_date=date(2024, 1, 15), maturity_date=date(2025, 1, 15))
        sched = generate_schedule(bond)
        with pytest.raises(InvalidMaturityError):
            sched.remaining_cash_flows(date(2025, 1, 15))
        with pytest.raises(InvalidMaturityError):
            sched.remaining_cash_flows(date(2025, 1, 16))
        with pytest.raises(InvalidDateRangeError):
            sched.remaining_cash_flows(date(2024, 1, 14))


class TestScheduleProperties:
    @given(
        issue=st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31)),
        term_days=st.integers(min_value=1, max_value=3650),
        frequency=st.sampled_from([0, 1, 2, 4, 12]),
        day_count_name=st.sampled_from(
            ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"]
        ),
        convention=st.sampled_from(["none", "following", "modified_following"]),
    )
    @settings(max_examples=200, derandomize=True)
    def test_schedule_dates_strictly_increasing_and_end_at_maturity(
        self,
        issue: date,
        term_days: int,
        frequency: int,
        day_count_name: str,
        convention: str,
    ) -> None:
        from datetime import timedelta

        maturity = issue + timedelta(days=term_days)
        coupon_rate = Decimal("0") if frequency == 0 else Decimal("0.05")
        bond = BondTermSheet(
            id="PROP",
            face_value=Decimal("1000"),
            coupon_rate=coupon_rate,
            frequency=frequency,
            issue_date=issue,
            maturity_date=maturity,
            day_count=day_count_name,
            business_day_convention=convention,
        )
        sched = generate_schedule(bond)

        # Unadjusted schedule dates strictly increasing and last date equals maturity
        dates = sched.unadjusted_dates
        assert len(dates) >= 1
        assert dates[0] > issue
        assert dates[-1] == maturity
        for i in range(len(dates) - 1):
            assert dates[i] < dates[i + 1]

        # Payment dates strictly increasing (for standard weekend calendar)
        pay_dates = sched.payment_dates
        assert len(pay_dates) == len(dates)
        for i in range(len(pay_dates) - 1):
            assert pay_dates[i] < pay_dates[i + 1]

        # Final cash flow equals face + last coupon
        last_period = sched.periods[-1]
        assert sched.cash_flows[-1].amount == bond.face_value + last_period.coupon_amount
        assert sched.cash_flows[-1].date == pay_dates[-1]


class TestEndOfMonthRoll:
    def test_eom_true_maturity_feb_28_rolls_to_month_ends(self) -> None:
        bond = _make_bond(
            frequency=2,
            issue_date=date(2028, 1, 15),
            maturity_date=date(2030, 2, 28),
            end_of_month=True,
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2028, 2, 29),
            date(2028, 8, 31),
            date(2029, 2, 28),
            date(2029, 8, 31),
            date(2030, 2, 28),
        )

    def test_eom_true_maturity_apr_30_with_stub(self) -> None:
        bond = _make_bond(
            frequency=2,
            issue_date=date(2029, 1, 15),
            maturity_date=date(2030, 4, 30),
            end_of_month=True,
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2029, 4, 30),
            date(2029, 10, 31),
            date(2030, 4, 30),
        )
        assert sched.periods[0].is_stub is True

    def test_eom_false_maturity_apr_30_clamps_day_30(self) -> None:
        bond = _make_bond(
            frequency=2,
            issue_date=date(2029, 1, 15),
            maturity_date=date(2030, 4, 30),
            end_of_month=False,
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2029, 4, 30),
            date(2029, 10, 30),
            date(2030, 4, 30),
        )

    def test_non_month_end_maturity_unaffected_by_eom_flag(self) -> None:
        bond_true = _make_bond(
            frequency=2,
            issue_date=date(2028, 1, 15),
            maturity_date=date(2030, 4, 15),
            end_of_month=True,
        )
        bond_false = _make_bond(
            frequency=2,
            issue_date=date(2028, 1, 15),
            maturity_date=date(2030, 4, 15),
            end_of_month=False,
        )
        assert generate_schedule(bond_true) == generate_schedule(bond_false)


class TestDayCountConsistentCoupons:
    def test_act_365f_semiannual_181_day_coupon(self) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2029, 2, 28),
            maturity_date=date(2030, 2, 28),
            day_count="ACT/365F",
            end_of_month=True,
        )
        sched = generate_schedule(bond)
        target_period = sched.periods[-1]
        assert target_period.accrual_start == date(2029, 8, 31)
        assert target_period.accrual_end == date(2030, 2, 28)
        assert day_count(target_period.accrual_start, target_period.accrual_end, "ACT/365F") == 181
        with decimal_context():
            expected = Decimal(100) * Decimal("0.06") * Decimal(181) / Decimal(365)
        assert target_period.coupon_amount == expected

    def test_thirty_360_us_semiannual_regular_coupon_exact_3(self) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2028, 2, 29),
            maturity_date=date(2030, 2, 28),
            day_count="30/360 US",
            end_of_month=True,
        )
        sched = generate_schedule(bond)
        assert all(not p.is_stub for p in sched.periods)
        assert all(p.coupon_amount == Decimal("3") for p in sched.periods)

    @given(
        issue=st.dates(min_value=date(2010, 1, 1), max_value=date(2035, 12, 31)),
        term_days=st.integers(min_value=1, max_value=1825),
        frequency=st.sampled_from([1, 2, 4, 12]),
        day_count_name=st.sampled_from(["ACT/360", "ACT/365F", "ACT/ACT ISDA"]),
        end_of_month=st.booleans(),
    )
    @settings(max_examples=150, derandomize=True)
    def test_act_conventions_coupon_equals_face_rate_year_fraction(
        self,
        issue: date,
        term_days: int,
        frequency: int,
        day_count_name: str,
        end_of_month: bool,
    ) -> None:
        from datetime import timedelta

        maturity = issue + timedelta(days=term_days)
        bond = BondTermSheet(
            id="ACT-COUPON-PROP",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.055"),
            frequency=frequency,
            issue_date=issue,
            maturity_date=maturity,
            day_count=day_count_name,
            end_of_month=end_of_month,
        )
        sched = generate_schedule(bond)
        with decimal_context():
            for period in sched.periods:
                yf = year_fraction(period.accrual_start, period.accrual_end, day_count_name)
                expected = bond.face_value * bond.coupon_rate * yf
                assert period.coupon_amount == expected
