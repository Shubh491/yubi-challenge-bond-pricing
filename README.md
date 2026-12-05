# High-Precision Bond Pricing Engine

Submission for the **Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine**.

## Overview

A deterministic, first-principles fixed-income pricing library targeting Python 3.13 with dual numeric precision support (`decimal.Decimal` at 28 significant digits with `ROUND_HALF_EVEN` as the source of truth, plus a validated `numpy.float64` vectorized fast path).

## Setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
```

### Linux / macOS

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH=src
```

## Running Tests

**Windows (PowerShell):**

```powershell
.venv\Scripts\python -m pytest
```

**Linux / macOS:**

```bash
.venv/bin/python -m pytest
```

## CLI Usage (`price` and `demo`)

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python -m bondengine price --input data/sample_bonds.json --output output/results.json
.venv\Scripts\python -m bondengine demo
```

**Linux / macOS:**

```bash
PYTHONPATH=src .venv/bin/python -m bondengine price --input data/sample_bonds.json --output output/results.json
PYTHONPATH=src .venv/bin/python -m bondengine demo
```

## Running Benchmarks

**Windows (PowerShell):**

```powershell
.venv\Scripts\python benchmarks/run_benchmark.py --quick
.venv\Scripts\python benchmarks/run_benchmark.py
```

**Linux / macOS:**

```bash
.venv/bin/python benchmarks/run_benchmark.py --quick
.venv/bin/python benchmarks/run_benchmark.py
```

Results are printed to stdout and saved to `benchmarks/results.json`.

## Project Layout

- `SPEC.md` — Domain specification, CLI input format, precision rules, and mathematical invariants (`I1`–`I9`).
- `SUBMISSION.md` — Challenge submission notes and architecture summary.
- `AI_LOG.md` — Log of mistakes, detections, and fixes during development.
- `src/bondengine/` — Core pricing engine modules and CLI.
- `tests/` — Unit, reference, parity, CLI, and property-based (`hypothesis`) test suites.
- `data/` — Sample term sheets (`sample_bonds.json`).
- `benchmarks/` — Deterministic performance and parity benchmark script (`run_benchmark.py`).
