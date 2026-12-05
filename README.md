# High-Precision Bond Pricing Engine

Submission for the **Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine**.

## Overview

A deterministic, first-principles fixed-income pricing library targeting Python 3.13 with dual numeric precision support (`decimal.Decimal` at 28 significant digits with `ROUND_HALF_EVEN`, plus a planned `numpy.float64` fast path).

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Running Tests

```powershell
.venv\Scripts\python -m pytest
```

## Project Layout

- `SPEC.md` — Domain specification, precision rules, and mathematical invariants (`I1`–`I9`).
- `SUBMISSION.md` — Challenge submission notes and architecture summary.
- `AI_LOG.md` — Log of mistakes, detections, and fixes during development.
- `src/bondengine/` — Core pricing engine modules.
- `tests/` — Unit and property-based (`hypothesis`) test suites.
- `data/` — Sample term sheets and reference datasets.
