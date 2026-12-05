from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.exceptions import InvalidSettlementError, InvalidYieldError
from bondengine.precision import decimal_context
from bondengine.pricing import price_from_yield
from bondengine.risk import RiskResult, risk_measures
from bondengine.schedule import BondTermSheet


def _make_bond(**overrides) -> BondTermSheet:
    defaults = {
        "id": "RISK-TEST",
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.06"),
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "day_count": "30/360 US",
    }
    defaults.update(overrides)
    return BondTermSheet(**defaults)


class TestReferenceRisk:
    def test_r6_zero_coupon_risk_measures(self) -> None:
        bond = _make_bond(
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
        )
        res = risk_measures(bond, date(2024, 1, 15), Decimal("0.05"))
        assert isinstance(res, RiskResult)

        with decimal_context():
            expected_mac = Decimal("2")
            expected_mod = Decimal("2") / Decimal("1.05")
            expected_conv = Decimal("6") / Decimal("1.1025")

        assert abs(res.macaulay_duration - expected_mac) <= Decimal("1e-12")
        assert abs(res.modified_duration - expected_mod) <= Decimal("1e-12")
        assert abs(res.convexity - expected_conv) <= Decimal("1e-12")
        assert abs(res.dv01 - Decimal("0.017276752")) <= Decimal("1e-8")

    @pytest.mark.parametrize(
        "bond,settlement,y",
        [
            # Annual 30/360
            (
                BondTermSheet(
                    id="R7-ANNUAL",
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal("0.07"),
                    frequency=1,
                    issue_date=date(2024, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    day_count="30/360 US",
                ),
                date(2025, 4, 20),
                Decimal("0.055"),
            ),
            # Semiannual ACT/365F
            (
                BondTermSheet(
                    id="R7-SEMI-ACT",
                    face_value=Decimal("100"),
                    coupon_rate=Decimal("0.05"),
                    frequency=2,
                    issue_date=date(2024, 1, 15),
                    maturity_date=date(2028, 1, 15),
                    day_count="ACT/365F",
                ),
                date(2025, 3, 10),
                Decimal("0.062"),
            ),
            # Short first stub (issue 2028-01-15, maturity 2030-08-31, semiannual, 6%)
            (
                BondTermSheet(
                    id="R7-STUB",
                    face_value=Decimal("100"),
                    coupon_rate=Decimal("0.06"),
                    frequency=2,
                    issue_date=date(2028, 1, 15),
                    maturity_date=date(2030, 8, 31),
                    day_count="30/360 US",
                ),
                date(2028, 2, 1),
                Decimal("0.048"),
            ),
        ],
    )
    def test_r7_finite_difference_modified_duration_and_convexity(
        self,
        bond: BondTermSheet,
        settlement: date,
        y: Decimal,
    ) -> None:
        res = risk_measures(bond, settlement, y)
        p0 = price_from_yield(bond, settlement, y).dirty

        with decimal_context():
            h_dur = Decimal("1e-6")
            p_minus_d = price_from_yield(bond, settlement, y - h_dur).dirty
            p_plus_d = price_from_yield(bond, settlement, y + h_dur).dirty
            fd_mod = (p_minus_d - p_plus_d) / (Decimal("2") * h_dur * p0)

            h_conv = Decimal("1e-4")
            p_minus_c = price_from_yield(bond, settlement, y - h_conv).dirty
            p_plus_c = price_from_yield(bond, settlement, y + h_conv).dirty
            fd_conv = (p_plus_c + p_minus_c - Decimal("2") * p0) / ((h_conv ** 2) * p0)

        rel_err_mod = abs(res.modified_duration - fd_mod) / abs(fd_mod)
        rel_err_conv = abs(res.convexity - fd_conv) / abs(fd_conv)

        assert rel_err_mod <= Decimal("1e-6")
        assert rel_err_conv <= Decimal("1e-5")

    def test_risk_invalid_inputs_raise_typed_errors(self) -> None:
        bond = _make_bond(frequency=2)
        with pytest.raises(InvalidSettlementError):
            risk_measures(bond, date(2029, 1, 15), Decimal("0.05"))
        with pytest.raises(InvalidSettlementError):
            risk_measures(bond, date(2024, 1, 14), Decimal("0.05"))
        with pytest.raises(InvalidYieldError):
            risk_measures(bond, date(2024, 1, 15), Decimal("-2"))
        with pytest.raises(InvalidYieldError):
            risk_measures(bond, date(2024, 1, 15), Decimal("NaN"))
        with pytest.raises(InvalidYieldError):
            risk_measures(bond, date(2024, 1, 15), 0.05)  # type: ignore[arg-type]
