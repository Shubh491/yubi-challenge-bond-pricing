"""Typed domain exceptions for the bond pricing engine."""

from __future__ import annotations


class BondEngineError(ValueError):
    """Base exception for all invalid inputs and domain errors in bondengine."""


class InvalidDateRangeError(BondEngineError):
    """Raised when a date interval is inverted or out of valid bounds."""


class InvalidDayCountError(BondEngineError):
    """Raised when an unsupported day-count convention is requested."""


class InvalidTermSheetError(BondEngineError):
    """Raised when a bond term sheet has invalid or inconsistent fields."""


class InvalidFrequencyError(InvalidTermSheetError):
    """Raised when coupon frequency is not in {0, 1, 2, 4, 12}."""


class InvalidBusinessDayConventionError(InvalidTermSheetError):
    """Raised when business-day convention is unsupported."""


class InvalidMaturityError(InvalidTermSheetError):
    """Raised when maturity date is not strictly after issue or settlement date."""


class InvalidYieldError(BondEngineError):
    """Raised when yield is at or below -100% * frequency."""
