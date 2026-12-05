# High-Precision Bond Pricing Engine

**Problem 1: High-Precision Bond Pricing Engine** — a deterministic fixed-income valuation, yield-solving, and risk library with an exact `decimal.Decimal` (`prec=28`, `ROUND_HALF_EVEN`) source-of-truth engine and a validated `numpy.float64` vectorized fast path.

---

## Quick Start

Run the containerized end-to-end demo (build + sample portfolio pricing + quick benchmark) with a single command:

```bash
make run
```

Equivalent Docker commands:

```bash
docker build -t yubi-bond-engine .
docker run --rm yubi-bond-engine
```

`make run` builds the `python:3.13.14-slim-bookworm` image, prices all bonds in `data/sample_bonds.json` via the exact `Decimal` engine, and executes `benchmarks/run_benchmark.py --quick` (`N=300, S=50`), typically finishing in well under 1 minute (CI enforces a 180-second ceiling including build).

---

## Architecture Flow

```text
term sheet JSON
  -> validation (BondTermSheet, typed errors)
  -> schedule (backward roll, EOM rule, short first stub, payment-date adjustment)
  -> cash-flow grid (build_grid -> yield-independent CashFlowGrid)
  -> exact Decimal engine (source of truth: price_from_yield, yield_from_price, risk_measures)
  -> vectorized float64 fast path (BatchGrid, price_batch, risk_batch, yield_batch w/ Decimal fallback; validated <= 1e-8/100)
  -> JSON / CLI output (deterministic, byte-identical across runs)
```

---

## Local Development

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"

# Run full test suite
.venv\Scripts\python -m pytest

# Price a portfolio
.venv\Scripts\python -m bondengine price --input data/sample_bonds.json --output output/results.json

# Run end-to-end demo (sample portfolio + quick benchmark)
.venv\Scripts\python -m bondengine demo

# Run full benchmark (N=2000, S=200)
.venv\Scripts\python benchmarks/run_benchmark.py
```

### Linux / macOS

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH=src

# Run full test suite
.venv/bin/python -m pytest

# Price a portfolio
.venv/bin/python -m bondengine price --input data/sample_bonds.json --output output/results.json

# Run end-to-end demo (sample portfolio + quick benchmark)
.venv/bin/python -m bondengine demo

# Run full benchmark (N=2000, S=200)
.venv/bin/python benchmarks/run_benchmark.py
```

---

## Input Format Summary

Input files are UTF-8 JSON objects of the form `{"bonds": [ ... ]}` where numeric strings/numbers are converted directly to `Decimal` without binary float drift, and each bond provides **either** `"yield"` **or** `"clean_price"` (per 100 face). Invalid bond entries record `{"id": ..., "error": "<TypedError>: <message>"}` without aborting valid bonds.

```json
{
  "bonds": [
    {
      "id": "US-30360-PAR",
      "face_value": "1000",
      "coupon_rate": "0.06",
      "frequency": 2,
      "issue_date": "2024-01-15",
      "maturity_date": "2029-01-15",
      "day_count": "30/360 US",
      "business_day_convention": "none",
      "holidays": [],
      "end_of_month": true,
      "settlement_date": "2025-07-15",
      "yield": "0.06"
    }
  ]
}
```

---

## Repository Layout

- `Dockerfile`, `.dockerignore`, `Makefile` — Reproducible container build and `run` / `test` / `bench` / `clean` targets.
- `.github/workflows/ci.yml` — Automated Docker build-time check (<= 180s), test run, determinism `cmp` check, and demo output.
- `SPEC.md` — Domain specification, precision policy, CLI JSON schema, and invariants (`I1`–`I9`).
- `SUBMISSION.md` — Challenge submission notes.
- `AI_LOG.md` — Log of mistakes, detections, and fixes during development.
- `requirements.txt` — Exact `==` pinned dependencies (`numpy`, `pytest`, `hypothesis`, and transitive deps).
- `src/bondengine/` — Core library (`daycount.py`, `schedule.py`, `pricing.py`, `risk.py`, `fast.py`, `precision.py`, `exceptions.py`, `cli.py`, `__main__.py`).
- `tests/` — Unit, reference, property-based (`hypothesis`), parity, and CLI tests.
- `data/sample_bonds.json` — 14-bond sample portfolio covering all conventions and error isolation.
- `benchmarks/run_benchmark.py` — Deterministic performance and parity benchmark (`benchmarks/results.json`).

---

## Key Invariants

| ID | Invariant | Verified In |
|---|---|---|
| `I1` | `price(yield(price))` round-trips within `1e-10` per 100 face | `tests/test_pricing.py`, `tests/test_fast.py`, `tests/test_cli.py` |
| `I2` | Dirty and clean prices are strictly decreasing in yield | `tests/test_pricing.py` |
| `I3` | Par bond (`yield == coupon_rate` on a coupon date) gives `clean == face` (`30/360 US`) | `tests/test_pricing.py` |
| `I4` | `dirty == clean + accrued` and `0 <= accrued < coupon_amount` | `tests/test_pricing.py` |
| `I5` | Total undiscounted cash flows equal `face + n * coupon` (regular schedule) | `tests/test_schedule.py` |
| `I6` | Identical inputs produce bit-identical outputs across runs | `tests/test_daycount.py`, `tests/test_pricing.py`, `tests/test_fast.py`, `tests/test_cli.py` |
| `I7` | Analytical modified duration and convexity match finite differences | `tests/test_risk.py` |
| `I8` | `Decimal` path and `float64` fast path agree within `1e-8` per 100 face | `tests/test_fast.py` |
| `I9` | Invalid inputs raise clear typed errors (`BondEngineError` subclasses) | `tests/test_daycount.py`, `tests/test_schedule.py`, `tests/test_pricing.py`, `tests/test_risk.py`, `tests/test_fast.py`, `tests/test_cli.py` |

---

## Known Limitations

- **No `ACT/ACT ICMA` yet:** Supports `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA`.
- **Compound formula on the final period:** Discounting applies `(1 + y / f)^(-tau)` uniformly to all remaining periods including the final period (no simple-interest final-period special case).
- **Coupons and day counts as documented in [SPEC.md](SPEC.md):** Under `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA`, coupon payments scale by `year_fraction` (so a par-coupon bond on a coupon date prices close to `100` rather than identically `100.0`); `30/360` Feb-end accrual uses period-proportional `year_fraction(a0, s) / year_fraction(a0, b0)`.
