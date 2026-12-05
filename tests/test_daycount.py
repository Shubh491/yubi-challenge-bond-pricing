from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.daycount import (
    ACT_360,
    ACT_365F,
    ACT_ACT_ISDA,
    THIRTY_360_US,
    THIRTY_E_360,
    day_count,
    days_in_month,
    get_day_count_convention,
    is_leap_year,
    year_fraction,
)
from bondengine.exceptions import (
    BondEngineError,
    InvalidDateRangeError,
    InvalidDayCountError,
)


def _d_ctx():
    return localcontext()


def _expected_div(num: int, den: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_EVEN
        return Decimal(num) / Decimal(den)


class TestLeapYearAndCalendarHelpers:
    def test_leap_years_gregorian_rules(self) -> None:
        assert is_leap_year(2024) is True
        assert is_leap_year(2100) is False
        assert is_leap_year(2000) is True
        assert is_leap_year(2023) is False
        assert is_leap_year(1900) is False

    def test_days_in_month_february(self) -> None:
        assert days_in_month(2024, 2) == 29
        assert days_in_month(2100, 2) == 28
        assert days_in_month(2000, 2) == 29
        assert days_in_month(2023, 2) == 28
        assert days_in_month(2025, 4) == 30
        assert days_in_month(2025, 3) == 31


class TestDayCountRegistryAndErrors:
    @pytest.mark.parametrize(
        "name",
        ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"],
    )
    def test_same_date_is_zero(self, name: str) -> None:
        d = date(2024, 2, 29)
        conv = get_day_count_convention(name)
        assert conv.day_count(d, d) == 0
        assert conv.year_fraction(d, d) == Decimal("0")
        assert day_count(d, d, name) == 0
        assert year_fraction(d, d, name) == Decimal("0")

    @pytest.mark.parametrize(
        "name",
        ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"],
    )
    def test_reversed_dates_raise_typed_error(self, name: str) -> None:
        with pytest.raises(InvalidDateRangeError) as exc_info:
            day_count(date(2024, 5, 1), date(2024, 4, 30), name)
        assert isinstance(exc_info.value, BondEngineError)

        with pytest.raises(InvalidDateRangeError):
            year_fraction(date(2024, 5, 1), date(2024, 4, 30), name)

    def test_unknown_convention_raises(self) -> None:
        with pytest.raises(InvalidDayCountError) as exc_info:
            get_day_count_convention("UNKNOWN/360")
        assert isinstance(exc_info.value, BondEngineError)

    def test_datetime_input_rejected(self) -> None:
        from datetime import datetime

        with pytest.raises(InvalidDateRangeError):
            day_count(datetime(2024, 1, 1), date(2024, 2, 1), "ACT/365F")
        with pytest.raises(InvalidDateRangeError):
            year_fraction(date(2024, 1, 1), datetime(2024, 2, 1), "ACT/ACT ISDA")


class TestThirty360US:
    def test_feb_eom_both_dates_leap_to_nonleap(self) -> None:
        d1, d2 = date(2024, 2, 29), date(2025, 2, 28)
        assert THIRTY_360_US.day_count(d1, d2) == 360
        assert THIRTY_360_US.year_fraction(d1, d2) == Decimal("1")

    def test_feb_eom_both_dates_nonleap_to_leap(self) -> None:
        d1, d2 = date(2023, 2, 28), date(2024, 2, 29)
        assert THIRTY_360_US.day_count(d1, d2) == 360
        assert THIRTY_360_US.year_fraction(d1, d2) == Decimal("1")

    def test_feb_eom_d1_only_with_mar_31(self) -> None:
        # 2024-02-29 -> d1'=30; 2024-03-31 -> d2'=30 => 30 days
        d1, d2 = date(2024, 2, 29), date(2024, 3, 31)
        assert THIRTY_360_US.day_count(d1, d2) == 30
        assert THIRTY_360_US.year_fraction(d1, d2) == _expected_div(30, 360)

        # Non-leap Feb 28 -> d1'=30; Mar 31 -> d2'=30 => 30 days
        d3, d4 = date(2023, 2, 28), date(2023, 3, 31)
        assert THIRTY_360_US.day_count(d3, d4) == 30

    def test_feb_eom_d1_only_with_mar_15(self) -> None:
        # 2023-02-28 -> d1'=30; 2023-03-15 -> d2'=15 => 30 + (15 - 30) = 15 days
        d1, d2 = date(2023, 2, 28), date(2023, 3, 15)
        assert THIRTY_360_US.day_count(d1, d2) == 15
        assert THIRTY_360_US.year_fraction(d1, d2) == _expected_div(15, 360)

    def test_jan_31_to_feb_28_non_feb_d1(self) -> None:
        # 2023-01-31 -> d1'=30; 2023-02-28 -> d2'=28 (d1 not Feb) => 28 days
        d1, d2 = date(2023, 1, 31), date(2023, 2, 28)
        assert THIRTY_360_US.day_count(d1, d2) == 28

    def test_day_31_adjustment_rules(self) -> None:
        # d1=30, d2=31 -> d2'=30 => 60 days
        assert THIRTY_360_US.day_count(date(2023, 1, 30), date(2023, 3, 31)) == 60
        # d1=31, d2=31 -> d1'=30, d2'=30 => 60 days
        assert THIRTY_360_US.day_count(date(2023, 1, 31), date(2023, 3, 31)) == 60
        # d1=29, d2=31 -> d2 stays 31 => 62 days
        assert THIRTY_360_US.day_count(date(2023, 1, 29), date(2023, 3, 31)) == 62


class TestThirtyE360:
    def test_caps_day_31_independently(self) -> None:
        assert THIRTY_E_360.day_count(date(2023, 1, 31), date(2023, 3, 31)) == 60
        assert THIRTY_E_360.day_count(date(2023, 1, 29), date(2023, 3, 31)) == 61
        assert THIRTY_E_360.year_fraction(date(2023, 1, 29), date(2023, 3, 31)) == _expected_div(61, 360)

    def test_february_is_not_adjusted_to_30(self) -> None:
        assert THIRTY_E_360.day_count(date(2024, 2, 29), date(2024, 3, 31)) == 31
        assert THIRTY_E_360.day_count(date(2024, 2, 29), date(2025, 2, 28)) == 359


class TestActualConventions:
    def test_act_360(self) -> None:
        d1, d2 = date(2024, 2, 1), date(2024, 3, 1)
        assert ACT_360.day_count(d1, d2) == 29
        assert ACT_360.year_fraction(d1, d2) == _expected_div(29, 360)

        d3, d4 = date(2023, 2, 1), date(2023, 3, 1)
        assert ACT_360.day_count(d3, d4) == 28
        assert ACT_360.year_fraction(d3, d4) == _expected_div(28, 360)

    def test_act_365f(self) -> None:
        d1, d2 = date(2024, 1, 1), date(2025, 1, 1)
        assert ACT_365F.day_count(d1, d2) == 366
        assert ACT_365F.year_fraction(d1, d2) == _expected_div(366, 365)

        d3, d4 = date(2100, 1, 1), date(2101, 1, 1)
        assert ACT_365F.day_count(d3, d4) == 365
        assert ACT_365F.year_fraction(d3, d4) == Decimal("1")

    def test_act_act_isda_single_years_leap_and_non_leap(self) -> None:
        assert ACT_ACT_ISDA.day_count(date(2024, 1, 1), date(2025, 1, 1)) == 366
        assert ACT_ACT_ISDA.year_fraction(date(2024, 1, 1), date(2025, 1, 1)) == Decimal("1")

        assert ACT_ACT_ISDA.day_count(date(2100, 1, 1), date(2101, 1, 1)) == 365
        assert ACT_ACT_ISDA.year_fraction(date(2100, 1, 1), date(2101, 1, 1)) == Decimal("1")

        assert ACT_ACT_ISDA.day_count(date(2000, 1, 1), date(2001, 1, 1)) == 366
        assert ACT_ACT_ISDA.year_fraction(date(2000, 1, 1), date(2001, 1, 1)) == Decimal("1")

    def test_act_act_isda_across_year_boundary(self) -> None:
        # 2023 (non-leap, 31 days in Dec) -> 2024 (leap, 31 days in Jan)
        d1, d2 = date(2023, 12, 1), date(2024, 2, 1)
        assert ACT_ACT_ISDA.day_count(d1, d2) == 62
        with localcontext() as ctx:
            ctx.prec = 28
            ctx.rounding = ROUND_HALF_EVEN
            expected = Decimal(31) / Decimal(365) + Decimal(31) / Decimal(366)
        assert ACT_ACT_ISDA.year_fraction(d1, d2) == expected

    def test_act_act_isda_multi_year_spanning_leap_and_non_leap(self) -> None:
        # 2023-07-01 (184d / 365) + 2024 (366d / 366) + 2025-01-01..2025-07-01 (181d / 365)
        d1, d2 = date(2023, 7, 1), date(2025, 7, 1)
        assert ACT_ACT_ISDA.day_count(d1, d2) == 731
        yf = ACT_ACT_ISDA.year_fraction(d1, d2)
        assert abs(yf - Decimal("2")) <= Decimal("1e-26")

    def test_decimal_context_isolation(self) -> None:
        d1, d2 = date(2023, 12, 1), date(2024, 2, 1)
        baseline = ACT_ACT_ISDA.year_fraction(d1, d2)
        with localcontext() as ctx:
            ctx.prec = 4
            degraded = ACT_ACT_ISDA.year_fraction(d1, d2)
        assert degraded == baseline
        assert len(degraded.as_tuple().digits) >= 27


class TestDayCountProperties:
    @given(
        d1=st.dates(min_value=date(1990, 1, 1), max_value=date(2120, 12, 31)),
        delta1=st.integers(min_value=0, max_value=2000),
        delta2=st.integers(min_value=0, max_value=2000),
        conv_name=st.sampled_from(["ACT/360", "ACT/365F", "ACT/ACT ISDA"]),
    )
    @settings(max_examples=200, derandomize=True)
    def test_act_day_count_additive_over_subperiods(
        self,
        d1: date,
        delta1: int,
        delta2: int,
        conv_name: str,
    ) -> None:
        from datetime import timedelta

        d2 = d1 + timedelta(days=delta1)
        d3 = d2 + timedelta(days=delta2)
        conv = get_day_count_convention(conv_name)

        assert conv.day_count(d1, d2) + conv.day_count(d2, d3) == conv.day_count(d1, d3)
        yf_sum = conv.year_fraction(d1, d2) + conv.year_fraction(d2, d3)
        yf_whole = conv.year_fraction(d1, d3)
        assert abs(yf_sum - yf_whole) <= Decimal("1e-25")

    @given(
        d1=st.dates(min_value=date(1990, 1, 1), max_value=date(2120, 12, 31)),
        delta=st.integers(min_value=0, max_value=3650),
        conv_name=st.sampled_from(
            ["30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"]
        ),
    )
    @settings(max_examples=200, derandomize=True)
    def test_non_negative_for_ordered_dates(
        self,
        d1: date,
        delta: int,
        conv_name: str,
    ) -> None:
        from datetime import timedelta

        d2 = d1 + timedelta(days=delta)
        conv = get_day_count_convention(conv_name)
        assert conv.day_count(d1, d2) >= 0
        assert conv.year_fraction(d1, d2) >= Decimal("0")
