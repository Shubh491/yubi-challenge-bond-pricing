from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.daycount import day_count, year_fraction
from bondengine.precision import decimal_context
from bondengine.schedule import BondTermSheet, adjust_business_day, generate_schedule


class TestReferenceDayCounts:
    def test_1_thirty_360_us_jan_31_to_mar_31_2024(self) -> None:
        assert day_count(date(2024, 1, 31), date(2024, 3, 31), "30/360 US") == 60

    def test_2_thirty_360_us_jan_29_to_mar_31_2024(self) -> None:
        assert day_count(date(2024, 1, 29), date(2024, 3, 31), "30/360 US") == 62

    def test_3_thirty_e_360_jan_29_to_mar_31_2024(self) -> None:
        assert day_count(date(2024, 1, 29), date(2024, 3, 31), "30E/360") == 61

    def test_4_thirty_e_360_jan_31_to_mar_31_2024(self) -> None:
        assert day_count(date(2024, 1, 31), date(2024, 3, 31), "30E/360") == 60

    @pytest.mark.parametrize("conv", ["ACT/360", "ACT/365F", "ACT/ACT ISDA"])
    def test_5_act_feb_28_to_mar_1_leap_and_nonleap(self, conv: str) -> None:
        assert day_count(date(2024, 2, 28), date(2024, 3, 1), conv) == 2
        assert day_count(date(2023, 2, 28), date(2023, 3, 1), conv) == 1

    def test_6_act_360_year_fraction_2024(self) -> None:
        with decimal_context():
            expected = Decimal(366) / Decimal(360)
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/360") == expected

    def test_7_act_365f_year_fraction_2024(self) -> None:
        with decimal_context():
            expected = Decimal(366) / Decimal(365)
        assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365F") == expected

    def test_8_act_act_isda_2023_07_01_to_2024_07_01(self) -> None:
        with decimal_context():
            expected = Decimal(184) / Decimal(365) + Decimal(182) / Decimal(366)
        actual = year_fraction(date(2023, 7, 1), date(2024, 7, 1), "ACT/ACT ISDA")
        assert abs(actual - expected) <= Decimal("1e-12")


class TestReferenceScheduleAndBusinessDay:
    def test_semiannual_schedule_short_first_stub_2028_to_2030(self) -> None:
        bond = BondTermSheet(
            id="REF-SCHED-1",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            issue_date=date(2028, 1, 15),
            maturity_date=date(2030, 8, 31),
            day_count="30/360 US",
            business_day_convention="none",
        )
        sched = generate_schedule(bond)
        assert sched.unadjusted_dates == (
            date(2028, 2, 29),
            date(2028, 8, 31),
            date(2029, 2, 28),
            date(2029, 8, 31),
            date(2030, 2, 28),
            date(2030, 8, 31),
        )
        assert sched.periods[0].is_stub is True
        assert sched.periods[0].accrual_start == date(2028, 1, 15)
        assert sched.periods[0].accrual_end == date(2028, 2, 29)
        assert all(not p.is_stub for p in sched.periods[1:])

    def test_9_business_day_following_sunday_2024_06_30(self) -> None:
        assert adjust_business_day(date(2024, 6, 30), "following") == date(2024, 7, 1)

    def test_10_business_day_modified_following_sunday_2024_06_30(self) -> None:
        assert adjust_business_day(date(2024, 6, 30), "modified_following") == date(2024, 6, 28)
