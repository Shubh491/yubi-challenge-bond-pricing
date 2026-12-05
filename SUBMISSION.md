# Yubi Engineering Campus Challenge — Submission

**Problem 1:** High-Precision Bond Pricing Engine  
**Target Runtime:** Python 3.13 (`python:3.13-slim` for containerized evaluation)

## Phase 1 Status

- Repository scaffolded with strict dependency pinning (`requirements.txt`).
- Domain specification and invariants (`I1`–`I9`) documented in `SPEC.md`.
- Implemented from first principles using `decimal.Decimal` (`prec=28`, `ROUND_HALF_EVEN`):
  - `src/bondengine/daycount.py` (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`)
  - `src/bondengine/schedule.py` (backward schedule generation, month-end roll handling, short first stub, business-day adjustments on payment dates, zero-coupon support)
- Verified with deterministic unit tests and `hypothesis` property-based tests.
