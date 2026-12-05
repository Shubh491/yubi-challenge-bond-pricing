from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bondengine.exceptions import (
    BondEngineError,
    InvalidYieldError,
    PriceOutOfRangeError,
)
from bondengine.fast import BatchGrid, price_batch, risk_batch, yield_batch
from bondengine.pricing import CashFlowGrid, build_grid, price_from_yield, yield_from_price
from bondengine.risk import risk_measures
from bondengine.schedule import BondTermSheet

_DAY_COUNTS = ("30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA")
_FREQUENCIES = (0, 1, 2, 4, 12)


def _generate_random_portfolio(
    n_bonds: int,
    seed: int = 20261205,
) -> tuple[list[BondTermSheet], list[date], list[Decimal], list[CashFlowGrid]]:
    rng = np.random.default_rng(seed)
    base_date = date(2018, 1, 1)

    bonds: list[BondTermSheet] = []
    settlements: list[date] = []
    yields_dec: list[Decimal] = []
    grids: list[CashFlowGrid] = []

    for i in range(n_bonds):
        issue_offset = int(rng.integers(0, 3650))
        term_days = int(rng.integers(90, 3650))
        issue = base_date + timedelta(days=issue_offset)
        maturity = issue + timedelta(days=term_days)

        settle_offset = int(rng.integers(0, term_days))
        settlement = issue + timedelta(days=settle_offset)

        freq = int(_FREQUENCIES[int(rng.integers(0, len(_FREQUENCIES)))])
        dc_name = _DAY_COUNTS[int(rng.integers(0, len(_DAY_COUNTS)))]
        face = Decimal(str(int(rng.choice([100, 500, 1000, 5000]))))
        coupon_rate = Decimal("0") if freq == 0 else Decimal(f"{rng.uniform(0.01, 0.12):.4f}")
        y_dec = Decimal(f"{rng.uniform(-0.01, 0.40):.6f}")

        bond = BondTermSheet(
            id=f"RAND-{i:04d}",
            face_value=face,
            coupon_rate=coupon_rate,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            day_count=dc_name,
        )
        bonds.append(bond)
        settlements.append(settlement)
        yields_dec.append(y_dec)
        grids.append(build_grid(bond, settlement))

    return bonds, settlements, yields_dec, grids


class TestFastPathParityAndRoundTrip:
    def test_p1_parity_300_random_bonds_within_tolerance(self) -> None:
        bonds, settlements, yields_dec, grids = _generate_random_portfolio(300, seed=20261205)
        batch = BatchGrid.from_grids(grids)
        y_arr = np.array([float(y) for y in yields_dec], dtype=np.float64)

        clean_100, dirty_100, accrued_100 = price_batch(batch, y_arr)
        mac, mod, conv, dv01 = risk_batch(batch, y_arr)

        for i, (bond, s, y_dec) in enumerate(zip(bonds, settlements, yields_dec)):
            p_ref = price_from_yield(bond, s, y_dec)
            r_ref = risk_measures(bond, s, y_dec)

            assert abs(clean_100[i] - float(p_ref.clean_per_100)) <= 1e-8
            assert abs(dirty_100[i] - float(p_ref.dirty_per_100)) <= 1e-8
            assert abs(accrued_100[i] - float(p_ref.accrued_per_100)) <= 1e-8

            for f_val, d_val in (
                (mac[i], float(r_ref.macaulay_duration)),
                (mod[i], float(r_ref.modified_duration)),
                (conv[i], float(r_ref.convexity)),
                (dv01[i], float(r_ref.dv01)),
            ):
                if d_val == 0.0:
                    assert abs(f_val - d_val) <= 1e-12
                else:
                    assert abs(f_val - d_val) / abs(d_val) <= 1e-9

    def test_p2_round_trip_yield_batch_price_batch(self) -> None:
        _, _, yields_dec, grids = _generate_random_portfolio(100, seed=20261205)
        batch = BatchGrid.from_grids(grids)
        y_arr = np.array([float(y) for y in yields_dec], dtype=np.float64)

        clean_100, _, _ = price_batch(batch, y_arr)
        solved_y, converged_mask, n_fallback = yield_batch(batch, clean_100)

        assert converged_mask.shape == (batch.n_bonds,)
        assert n_fallback == int(np.sum(~converged_mask))
        assert np.all(np.abs(solved_y - y_arr) <= 1e-9)

    def test_p3_fallback_with_max_iter_1_uses_exact_decimal_solver(self) -> None:
        bonds, settlements, _, grids = _generate_random_portfolio(20, seed=12345)
        batch = BatchGrid.from_grids(grids)
        y_arr = np.linspace(0.02, 0.25, 20, dtype=np.float64)

        clean_100, _, _ = price_batch(batch, y_arr)
        solved_y, converged_mask, n_fallback = yield_batch(batch, clean_100, max_iter=1)

        assert n_fallback == int(np.sum(~converged_mask))
        assert n_fallback > 0

        for i, (bond, s) in enumerate(zip(bonds, settlements)):
            exact_y = yield_from_price(bond, s, Decimal.from_float(float(clean_100[i])))
            assert abs(Decimal.from_float(float(solved_y[i])) - exact_y) <= Decimal("1e-12")

    def test_p4_determinism_bit_identical_arrays(self) -> None:
        _, _, yields_dec, grids = _generate_random_portfolio(50, seed=99)
        batch = BatchGrid.from_grids(grids)
        y_arr = np.array([float(y) for y in yields_dec], dtype=np.float64)

        p1 = price_batch(batch, y_arr)
        p2 = price_batch(batch, y_arr)
        for a, b in zip(p1, p2):
            assert np.array_equal(a, b)

        r1 = risk_batch(batch, y_arr)
        r2 = risk_batch(batch, y_arr)
        for a, b in zip(r1, r2):
            assert np.array_equal(a, b)

        yb1 = yield_batch(batch, p1[0])
        yb2 = yield_batch(batch, p1[0])
        assert np.array_equal(yb1[0], yb2[0])
        assert np.array_equal(yb1[1], yb2[1])
        assert yb1[2] == yb2[2]


class TestFastPathEdgeCasesAndValidation:
    def test_p5_edge_cases_single_mixed_zero_coupon_date_and_zero_yield(self) -> None:
        # Batch of size 1
        b_single = BondTermSheet(
            id="SINGLE",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
        )
        g_single = build_grid(b_single, date(2024, 1, 15))
        batch_1 = BatchGrid.from_grids([g_single])
        c1, d1, a1 = price_batch(batch_1, np.array([0.0], dtype=np.float64))
        ref_single = price_from_yield(b_single, date(2024, 1, 15), Decimal("0"))
        assert abs(c1[0] - float(ref_single.clean_per_100)) <= 1e-8
        assert abs(d1[0] - float(ref_single.dirty_per_100)) <= 1e-8
        assert a1[0] == 0.0

        # Mixed batch: zero-coupon, 1-period, monthly (many flows), settlement on coupon date, yield == 0
        b_zero = BondTermSheet(
            id="ZERO",
            face_value=Decimal("500"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
            day_count="ACT/365F",
        )
        b_monthly = BondTermSheet(
            id="MONTHLY",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=12,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="ACT/ACT ISDA",
        )
        b_coupon_settle = BondTermSheet(
            id="COUPON-DATE",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.04"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028, 1, 15),
            day_count="30/360 US",
        )
        pairs = [
            (b_zero, date(2025, 3, 1), Decimal("0.0")),
            (b_monthly, date(2024, 6, 10), Decimal("0.045")),
            (b_coupon_settle, date(2025, 7, 15), Decimal("0.04")),
        ]
        mixed_batch = BatchGrid.from_grids([build_grid(b, s) for b, s, _ in pairs])
        y_vec = np.array([float(y) for _, _, y in pairs], dtype=np.float64)

        c_mix, d_mix, a_mix = price_batch(mixed_batch, y_vec)
        mac, mod, conv, dv01 = risk_batch(mixed_batch, y_vec)
        y_back, _, _ = yield_batch(mixed_batch, c_mix)

        assert a_mix[0] == 0.0
        assert a_mix[2] == 0.0
        assert np.all(np.abs(y_back - y_vec) <= 1e-9)

        for i, (b, s, y_dec) in enumerate(pairs):
            p_ref = price_from_yield(b, s, y_dec)
            r_ref = risk_measures(b, s, y_dec)
            assert abs(c_mix[i] - float(p_ref.clean_per_100)) <= 1e-8
            assert abs(d_mix[i] - float(p_ref.dirty_per_100)) <= 1e-8
            assert abs(a_mix[i] - float(p_ref.accrued_per_100)) <= 1e-8
            assert abs(mac[i] - float(r_ref.macaulay_duration)) / float(r_ref.macaulay_duration) <= 1e-9
            assert abs(mod[i] - float(r_ref.modified_duration)) / float(r_ref.modified_duration) <= 1e-9
            assert abs(conv[i] - float(r_ref.convexity)) / float(r_ref.convexity) <= 1e-9
            assert abs(dv01[i] - float(r_ref.dv01)) / float(r_ref.dv01) <= 1e-9

    def test_p6_input_validation_errors(self) -> None:
        with pytest.raises(BondEngineError):
            BatchGrid.from_grids([])

        b_semi = BondTermSheet(
            id="VAL-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="30/360 US",
        )
        batch = BatchGrid.from_grids([build_grid(b_semi, date(2024, 1, 15))])

        for bad_y in (np.nan, np.inf, -np.inf, -2.0, -2.5):
            arr = np.array([bad_y], dtype=np.float64)
            with pytest.raises(InvalidYieldError):
                price_batch(batch, arr)
            with pytest.raises(InvalidYieldError):
                risk_batch(batch, arr)

        with pytest.raises(InvalidYieldError):
            price_batch(batch, np.array([0.05, 0.05], dtype=np.float64))

        for bad_p in (0.0, -10.0, np.nan, np.inf):
            with pytest.raises(PriceOutOfRangeError):
                yield_batch(batch, np.array([bad_p], dtype=np.float64))

    def test_extreme_negative_and_high_yield_batch_roundtrip(self) -> None:
        b_semi = BondTermSheet(
            id="EXTREME-SEMI",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count="ACT/365F",
        )
        s = date(2024, 6, 1)
        batch = BatchGrid.from_grids([build_grid(b_semi, s)] * 3)
        y_arr = np.array([-0.50, -1.50, 3.00], dtype=np.float64)
        clean_100, _, _ = price_batch(batch, y_arr)
        y_back, _, _ = yield_batch(batch, clean_100)
        assert np.all(np.abs(y_back - y_arr) <= 1e-9)
