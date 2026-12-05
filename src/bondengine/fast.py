"""Vectorized NumPy float64 fast path for batch bond pricing, risk, and yield solving."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from bondengine.exceptions import (
    InvalidTermSheetError,
    InvalidYieldError,
    PriceOutOfRangeError,
    YieldSolverError,
)
from bondengine.pricing import CashFlowGrid, solve_yield_from_grid

_FLOAT_TOL = 1e-13
_BP = 0.0001


@dataclass(frozen=True)
class BatchGrid:
    """Flattened float64 batch representation constructed from CashFlowGrid objects."""

    n_bonds: int
    tau: np.ndarray
    amount: np.ndarray
    bond_index: np.ndarray
    f_eff: np.ndarray
    face: np.ndarray
    accrued: np.ndarray
    grids: tuple[CashFlowGrid, ...]

    @classmethod
    def from_grids(cls, grids: Sequence[CashFlowGrid]) -> BatchGrid:
        """Build a BatchGrid from a non-empty sequence of exact Decimal CashFlowGrid objects."""
        grid_tuple = tuple(grids)
        n_bonds = len(grid_tuple)
        if n_bonds == 0:
            raise InvalidTermSheetError("BatchGrid requires at least one CashFlowGrid")

        tau_parts: list[np.ndarray] = []
        amount_parts: list[np.ndarray] = []
        index_parts: list[np.ndarray] = []
        f_eff = np.empty(n_bonds, dtype=np.float64)
        face = np.empty(n_bonds, dtype=np.float64)
        accrued = np.empty(n_bonds, dtype=np.float64)

        for idx, grid in enumerate(grid_tuple):
            n_flows = len(grid.taus)
            tau_parts.append(np.array([float(t) for t in grid.taus], dtype=np.float64))
            amount_parts.append(np.array([float(a) for a in grid.amounts], dtype=np.float64))
            index_parts.append(np.full(n_flows, idx, dtype=np.int64))
            f_eff[idx] = float(grid.frequency_eff)
            face[idx] = float(grid.face_value)
            accrued[idx] = float(grid.accrued)

        return cls(
            n_bonds=n_bonds,
            tau=np.concatenate(tau_parts),
            amount=np.concatenate(amount_parts),
            bond_index=np.concatenate(index_parts),
            f_eff=f_eff,
            face=face,
            accrued=accrued,
            grids=grid_tuple,
        )


def _validate_batch(batch: BatchGrid) -> None:
    if batch.n_bonds <= 0:
        raise InvalidTermSheetError("BatchGrid must contain at least one bond")


def _validate_yield_array(batch: BatchGrid, yields: np.ndarray) -> np.ndarray:
    _validate_batch(batch)
    y = np.asarray(yields, dtype=np.float64)
    if y.shape != (batch.n_bonds,):
        raise InvalidYieldError(
            f"yields must have shape ({batch.n_bonds},), got {y.shape}"
        )
    if not np.all(np.isfinite(y)):
        raise InvalidYieldError("yields must be finite (no NaN or inf)")
    if np.any(y <= -batch.f_eff):
        raise InvalidYieldError("All yields must be strictly greater than -frequency_eff")
    return y


def _validate_clean_array(batch: BatchGrid, clean_per_100: np.ndarray) -> np.ndarray:
    _validate_batch(batch)
    clean = np.asarray(clean_per_100, dtype=np.float64)
    if clean.shape != (batch.n_bonds,):
        raise PriceOutOfRangeError(
            f"clean_per_100 must have shape ({batch.n_bonds},), got {clean.shape}"
        )
    if not np.all(np.isfinite(clean)) or np.any(clean <= 0.0):
        raise PriceOutOfRangeError("clean_per_100 must be finite and strictly positive")
    return clean


def _batch_pv_and_dirty(
    batch: BatchGrid,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = batch.bond_index
    one_plus_y_over_f = 1.0 + y / batch.f_eff
    pv = batch.amount * (one_plus_y_over_f[idx] ** (-batch.tau))
    dirty = np.bincount(idx, weights=pv, minlength=batch.n_bonds)
    return pv, dirty, one_plus_y_over_f


def _batch_dirty_and_deriv(
    batch: BatchGrid,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        pv, dirty, one_plus_y_over_f = _batch_pv_and_dirty(batch, y)
        weighted = np.bincount(
            batch.bond_index,
            weights=batch.tau * pv,
            minlength=batch.n_bonds,
        )
        deriv = -weighted / (batch.f_eff * one_plus_y_over_f)
    return dirty, deriv


def price_batch(
    batch: BatchGrid,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (clean_per_100, dirty_per_100, accrued_per_100) as float64 arrays."""
    y = _validate_yield_array(batch, yields)
    _, dirty, _ = _batch_pv_and_dirty(batch, y)
    scale = 100.0 / batch.face
    dirty_per_100 = dirty * scale
    accrued_per_100 = batch.accrued * scale
    clean_per_100 = (dirty - batch.accrued) * scale
    return clean_per_100, dirty_per_100, accrued_per_100


def risk_batch(
    batch: BatchGrid,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (macaulay, modified, convexity, dv01) as float64 arrays matching risk.py."""
    y = _validate_yield_array(batch, yields)
    idx = batch.bond_index
    pv, dirty, one_plus_y_over_f = _batch_pv_and_dirty(batch, y)

    first_moment = np.bincount(idx, weights=batch.tau * pv, minlength=batch.n_bonds)
    second_moment = np.bincount(
        idx,
        weights=batch.tau * (batch.tau + 1.0) * pv,
        minlength=batch.n_bonds,
    )

    macaulay = (first_moment / dirty) / batch.f_eff
    modified = macaulay / one_plus_y_over_f
    convexity = (second_moment / (dirty * (one_plus_y_over_f ** 2))) / (batch.f_eff ** 2)
    dv01 = modified * dirty * _BP
    return macaulay, modified, convexity, dv01


def _bracket_batch(
    batch: BatchGrid,
    dirty_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bracket per-bond yield roots; returns (lo, hi, bracketed, exact_hit, exact_y)."""
    n = batch.n_bonds
    zeros = np.zeros(n, dtype=np.float64)
    p0, _ = _batch_dirty_and_deriv(batch, zeros)

    exact_hit = p0 == dirty_target
    exact_y = np.zeros(n, dtype=np.float64)
    bracketed = exact_hit.copy()

    need_upper = p0 > dirty_target
    need_lower = p0 < dirty_target

    lo = np.zeros(n, dtype=np.float64)
    hi = np.zeros(n, dtype=np.float64)

    # Upper bracket for yields > 0
    if np.any(need_upper):
        hi[need_upper] = 1.0
        active = need_upper & ~bracketed
        for _ in range(35):
            if not np.any(active):
                break
            p_hi, _ = _batch_dirty_and_deriv(batch, hi)
            hit_u = active & (p_hi == dirty_target)
            if np.any(hit_u):
                exact_hit |= hit_u
                exact_y = np.where(hit_u, hi, exact_y)
                bracketed |= hit_u
            found_u = active & (p_hi < dirty_target)
            bracketed |= found_u
            active = need_upper & ~bracketed
            if np.any(active):
                hi = np.where(active, hi * 2.0, hi)

    # Lower bracket for yields in (-f_eff, 0)
    if np.any(need_lower):
        delta = 0.5 * batch.f_eff
        active = need_lower & ~bracketed
        for _ in range(55):
            if not np.any(active):
                break
            cand = np.where(active, -batch.f_eff + delta, 0.0)
            valid_cand = active & (cand > -batch.f_eff)
            if not np.any(valid_cand):
                break
            p_cand, _ = _batch_dirty_and_deriv(batch, cand)
            finite_cand = valid_cand & np.isfinite(p_cand)
            hit_l = finite_cand & (p_cand == dirty_target)
            if np.any(hit_l):
                exact_hit |= hit_l
                exact_y = np.where(hit_l, cand, exact_y)
                bracketed |= hit_l
            found_l = finite_cand & (p_cand > dirty_target)
            lo = np.where(found_l, cand, lo)
            bracketed |= found_l
            active = need_lower & ~bracketed
            delta = np.where(active, delta * 0.5, delta)

    return lo, hi, bracketed, exact_hit, exact_y


def yield_batch(
    batch: BatchGrid,
    clean_per_100: np.ndarray,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Solve yields via vectorized safeguarded Newton with exact Decimal fallback."""
    if max_iter < 0:
        raise YieldSolverError(f"max_iter must be non-negative, got {max_iter}")

    clean = _validate_clean_array(batch, clean_per_100)
    dirty_target = (clean / 100.0) * batch.face + batch.accrued
    if np.any(dirty_target <= 0.0):
        raise PriceOutOfRangeError("Computed dirty target must be strictly positive")

    lo, hi, bracketed, exact_hit, exact_y = _bracket_batch(batch, dirty_target)
    converged = exact_hit.copy()

    # Keep inactive entries at 0.0 so vectorized evaluation stays finite everywhere.
    y = np.where(exact_hit, exact_y, np.where(bracketed, 0.5 * (lo + hi), 0.0))

    for _ in range(max_iter):
        active = bracketed & ~converged
        if not np.any(active):
            break

        val, deriv = _batch_dirty_and_deriv(batch, y)
        diff = val - dirty_target

        hit = active & np.isfinite(diff) & (diff == 0.0)
        converged |= hit

        still = active & ~hit & np.isfinite(diff)
        if not np.any(still):
            # Any non-finite diff drops out to Decimal fallback.
            break

        lo = np.where(still & (diff > 0.0), y, lo)
        hi = np.where(still & (diff < 0.0), y, hi)

        with np.errstate(divide="ignore", invalid="ignore"):
            y_newton = np.where(deriv != 0.0, y - diff / deriv, lo)

        in_bracket = still & np.isfinite(y_newton) & (y_newton > lo) & (y_newton < hi)
        y_mid = 0.5 * (lo + hi)
        y_next = np.where(in_bracket, y_newton, y_mid)

        step = np.abs(y_next - y)
        scale_tol = _FLOAT_TOL * np.maximum(1.0, np.abs(y_next))
        y = np.where(still, y_next, y)

        newton_done = in_bracket & (step < scale_tol)
        bisect_done = (~in_bracket) & still & (
            (np.abs(hi - lo) < scale_tol) | (y_mid == lo) | (y_mid == hi)
        )
        converged |= newton_done | bisect_done

    fallback_indices = np.flatnonzero(~converged)
    n_fallback = int(fallback_indices.size)
    for idx in fallback_indices:
        exact_dec = solve_yield_from_grid(
            batch.grids[int(idx)],
            Decimal.from_float(float(clean[int(idx)])),
        )
        y[int(idx)] = float(exact_dec)

    return y, converged, n_fallback
