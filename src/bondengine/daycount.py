"""First-principles day-count conventions using exact Decimal arithmetic."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime
from decimal import Decimal

from bondengine.exceptions import InvalidDateRangeError, InvalidDayCountError
from bondengine.precision import decimal_context

_MONTH_LENGTHS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_DECIMAL_360 = Decimal(360)
_DECIMAL_365 = Decimal(365)


def is_leap_year(year: int) -> bool:
    """Return True if *year* is a Gregorian leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    """Return the number of calendar days in (*year*, *month*)."""
    if month == 2 and is_leap_year(year):
        return 29
    return _MONTH_LENGTHS[month - 1]


def _is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def _validate_date_order(d1: date, d2: date) -> None:
    if (
        not isinstance(d1, date)
        or isinstance(d1, datetime)
        or not isinstance(d2, date)
        or isinstance(d2, datetime)
    ):
        raise InvalidDateRangeError("d1 and d2 must be datetime.date instances")
    if d1 > d2:
        raise InvalidDateRangeError(f"Start date {d1} must not be after end date {d2}")


class DayCountConvention(ABC):
    """Abstract base class for day-count conventions."""

    name: str

    @abstractmethod
    def day_count(self, d1: date, d2: date) -> int:
        """Return convention-adjusted day count between d1 and d2 (d1 <= d2)."""

    @abstractmethod
    def year_fraction(self, d1: date, d2: date) -> Decimal:
        """Return year fraction between d1 and d2 (d1 <= d2) as Decimal."""


class _Thirty360Base(DayCountConvention, ABC):
    """Shared 30/360 day-count calculation parameterized by day adjustment."""

    @abstractmethod
    def _adjust_days(self, d1: date, d2: date) -> tuple[int, int]:
        """Return adjusted (d1_day, d2_day) pair."""

    def day_count(self, d1: date, d2: date) -> int:
        _validate_date_order(d1, d2)
        if d1 == d2:
            return 0
        day1, day2 = self._adjust_days(d1, d2)
        return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)

    def year_fraction(self, d1: date, d2: date) -> Decimal:
        days = self.day_count(d1, d2)
        if days == 0:
            return Decimal(0)
        with decimal_context():
            return Decimal(days) / _DECIMAL_360


class Thirty360US(_Thirty360Base):
    """30/360 US (NASD / SIA Bond Basis) with February end-of-month rules."""

    name = "30/360 US"

    def _adjust_days(self, d1: date, d2: date) -> tuple[int, int]:
        day1 = d1.day
        day2 = d2.day
        d1_feb_eom = _is_last_day_of_february(d1)
        d2_feb_eom = _is_last_day_of_february(d2)

        if d1_feb_eom and d2_feb_eom:
            day2 = 30
        if d1_feb_eom:
            day1 = 30
        if day2 == 31 and day1 in (30, 31):
            day2 = 30
        if day1 == 31:
            day1 = 30
        return day1, day2


class ThirtyE360(_Thirty360Base):
    """30E/360 (Eurobond Basis): days equal to 31 are capped to 30."""

    name = "30E/360"

    def _adjust_days(self, d1: date, d2: date) -> tuple[int, int]:
        day1 = 30 if d1.day == 31 else d1.day
        day2 = 30 if d2.day == 31 else d2.day
        return day1, day2


class _ActualFixedBase(DayCountConvention):
    """Shared implementation for ACT/360 and ACT/365F."""

    def __init__(self, name: str, denominator: Decimal) -> None:
        self.name = name
        self._denominator = denominator

    def day_count(self, d1: date, d2: date) -> int:
        _validate_date_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(self, d1: date, d2: date) -> Decimal:
        days = self.day_count(d1, d2)
        if days == 0:
            return Decimal(0)
        with decimal_context():
            return Decimal(days) / self._denominator


class Actual360(_ActualFixedBase):
    """ACT/360 convention."""

    def __init__(self) -> None:
        super().__init__("ACT/360", _DECIMAL_360)


class Actual365F(_ActualFixedBase):
    """ACT/365 Fixed convention."""

    def __init__(self) -> None:
        super().__init__("ACT/365F", _DECIMAL_365)


class ActualActualISDA(DayCountConvention):
    """ACT/ACT ISDA convention splitting intervals across calendar years."""

    name = "ACT/ACT ISDA"

    def day_count(self, d1: date, d2: date) -> int:
        _validate_date_order(d1, d2)
        return (d2 - d1).days

    def year_fraction(self, d1: date, d2: date) -> Decimal:
        _validate_date_order(d1, d2)
        if d1 == d2:
            return Decimal(0)
        with decimal_context():
            total = Decimal(0)
            for year in range(d1.year, d2.year + 1):
                year_start = max(d1, date(year, 1, 1))
                year_end = min(d2, date(year + 1, 1, 1))
                days_in_slice = (year_end - year_start).days
                if days_in_slice > 0:
                    basis = 366 if is_leap_year(year) else 365
                    total += Decimal(days_in_slice) / Decimal(basis)
            return total


THIRTY_360_US = Thirty360US()
THIRTY_E_360 = ThirtyE360()
ACT_360 = Actual360()
ACT_365F = Actual365F()
ACT_ACT_ISDA = ActualActualISDA()

_CONVENTIONS: dict[str, DayCountConvention] = {
    "30/360 US": THIRTY_360_US,
    "30E/360": THIRTY_E_360,
    "ACT/360": ACT_360,
    "ACT/365F": ACT_365F,
    "ACT/ACT ISDA": ACT_ACT_ISDA,
}


def get_day_count_convention(name: str) -> DayCountConvention:
    """Resolve a canonical day-count convention name to its implementation."""
    if not isinstance(name, str) or name not in _CONVENTIONS:
        supported = ", ".join(sorted(_CONVENTIONS))
        raise InvalidDayCountError(f"Unsupported day count convention {name!r}; expected one of: {supported}")
    return _CONVENTIONS[name]


def day_count(d1: date, d2: date, convention: str) -> int:
    """Compute day count between *d1* and *d2* under *convention*."""
    return get_day_count_convention(convention).day_count(d1, d2)


def year_fraction(d1: date, d2: date, convention: str) -> Decimal:
    """Compute year fraction between *d1* and *d2* under *convention*."""
    return get_day_count_convention(convention).year_fraction(d1, d2)
