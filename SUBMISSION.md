**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Shubh Yadav  
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10701  
**GitHub Repository Link:** https://github.com/Shubh491/yubi-challenge-bond-pricing  
**Target Commit Hash:** 55d9c9a2144b9e44eac483c840a04640e98e6675 *(verified code & CI freeze; final write-up at `HEAD`)*

---

### 1. Problem Definition
Institutional bond pricing demands deterministic valuation, yield inversion, and analytical risk across heterogeneous term-sheet conventions (day-count bases, coupon frequencies, stubs, month-end rolls, and holiday calendars). The challenge requires exact monetary precision without float drift alongside high-throughput scenario repricing, proven via mathematical invariants.

### 2. Solution Approach with Use Case
Users submit a JSON portfolio (`{"bonds": [...]}`) specifying either `yield` or `clean_price` per 100 face. The engine validates term sheets, generates backward-rolled schedules, builds yield-independent `CashFlowGrid`s once, evaluates price/yield/risk with the `Decimal` engine (`prec=28`, `ROUND_HALF_EVEN`), and emits deterministic JSON and tables.
- **Trade-Off:** `decimal.Decimal` serves as the single source of truth for schedule prep, CLI pricing, and fallback solving, while `BatchGrid` flattens `CashFlowGrid`s into `numpy.float64` arrays for vectorized scenario repricing.

### 3. User Interface Design
- **CLI (`python -m bondengine`):** `price --input ... --output ...` writes deterministic LF JSON (`clean`, `dirty`, `accrued`, per-100 variants, `yield`, `macaulay_duration`, `modified_duration`, `convexity`, `dv01`, `dv01_per_100`) and prints a summary table (`DV01(abs)`, `DV01/100`). Invalid bond entries isolate as `{"id": ..., "error": ...}` (exit `0`); malformed files exit `2`. `demo` runs sample pricing plus the quick benchmark.
- **Docker:** `make run` builds and executes end-to-end within 3 minutes.

### 4. System Architecture & Technical Approach
- **Calendar & Schedule (`daycount.py`, `schedule.py`):** First-principles `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA`. Schedules roll backward from `maturity_date` in `12/frequency` month steps (supporting `end_of_month` snapping and short first stubs), adjusting **payment dates only** (`none`, `following`, `modified_following`) while preserving unadjusted accrual dates for discounting.
- **Pricing, Grid & Risk (`pricing.py`, `risk.py`):** `build_grid` computes accrued interest, $w = \text{yf}(s,b_0)/\text{yf}(n_0,b_0)$, $\tau_j = w+j$, and cash-flow amounts once per bond. Compound discounting $DF_j=(1+y/f)^{-\tau_j}$ applies to all periods (`f=1` for zero-coupon). `yield_from_price` uses domain bracketing and safeguarded Newton-Raphson with analytical $dP/dy$ and bisection fallback (`|step| < 1e-16`, max 200 iterations). `risk_measures` computes Macaulay/modified duration (price elasticity $-(1/P)(dP/dy)$), convexity, and DV01 on dirty price.
- **Fast Path (`fast.py`):** `BatchGrid.from_grids` packs variable-length schedules into flat `float64` arrays (`tau`, `amount`, `bond_index`) aggregated via `np.bincount`; `yield_batch` delegates unconverged items to `Decimal` `solve_yield_from_grid`.

### 5. Invariants, Concurrency & Edge Conditions
Verified across 111 tests (unit, hand-calculated reference, CLI, and `hypothesis` property suites):
- `I1`–`I4`: `price(yield(price))` round-trips within `1e-10/100` (`yield` `<= 1e-12`); strict yield monotonicity; exact `30/360` par pricing on coupon dates; `dirty == clean + accrued` (`0 <= accrued < coupon`).
- `I5`–`I9`: Undiscounted regular cash flows equal `face + n * coupon`; bit-identical determinism; finite-difference duration/convexity parity (`1e-6`/`1e-5` rel. tol.); `float64`/`Decimal` parity `<= 1e-8/100`; typed `BondEngineError` hierarchy on invalid inputs.
- **Concurrency & Isolation:** All domain structures are frozen/immutable and Decimal math runs in isolated `decimal.localcontext()`, enabling race-free concurrent pricing.
- **Edge Cases:** Leap years `2000`/`2024`/`2100`, Feb-end `30/360`, `ACT/ACT ISDA` year splits, short first stubs, zero-coupon, `-150%`/`+500%` yields, `datetime` rejection, and `max_iter=1` fallback.

### 6. Empirical Benchmarks & Performance Metrics
Full run (`benchmarks/run_benchmark.py`, `N=2000` mixed bonds, `S=200` scenarios, seed `20261205`, median of 5 after warmup; Python `3.13.14`, NumPy `2.5.5`, Windows 11, 8 CPUs):
- **Prep (`2000` bonds):** `0.4610 s` (`0.4174 s` grids + `0.0436 s` pack).
- **Exact `Decimal` (`300` bonds):** `1,081.1` pricings/s (`p50=508.8 us`, `p95=2,993.6 us`, `p99=5,273.8 us`); prebuilt-grid: `1,483.0` pricings/s (`p50=333.6 us`).
- **Fast Path (`400,000` pricings):** `0.09896 s` | `4,041,964` pricings/s (`0.247 us/pricing`) | **`2,993.5x`** same-sample speedup (`3,738.8x` throughput; `2,182.2x` vs. prebuilt grid).
- **Fast End-to-End (1 scenario, `2000` bonds):** `0.4615 s` (`4,334` pricings/s, `4.0x` vs. exact).
- **`yield_batch` (`2000` bonds):** `0.03326 s` (`60,133` solves/s, `fallback=0`).
- **Parity (`300` bonds):** max `|float64 - Decimal|/100 = 4.832e-13`.
- **CI:** `111 passed` locally; GitHub Actions Ubuntu Docker CI (`make run`, `make test`, `cmp`, `demo`) passed green.

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** No `ACT/ACT ICMA` yet; compound final-period discounting; `BatchGrid` fails whole-batch on infeasible targets (CLI isolates per bond).
- **10x Bottleneck (`N=20,000, S=2,000`):** Scenario math scales linearly (`~1 s`), while serial `Decimal` `build_grid` prep (`~0.2 ms/bond`, `~4.2 s` at `10x`) dominates one-off runs. **Remediation:** cache immutable `CashFlowGrid`s, parallelize `build_grid` across processes, and persist pre-packed `BatchGrid` arrays.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Gemini 4 Hydrogen via Google Antigravity (code generation); Claude by Anthropic (architecture and review).
- **Defects Fixed (`AI_LOG.md`):** (1) Backward roll clamped day-of-month without snapping month-end maturities (`28`/`29`/`30`) to month-ends—added `end_of_month` flag; (2) regular coupons ignored `ACT` day counts—updated to `year_fraction`-consistent coupons; (3) omitted standalone `dv01_per_100` test—added multi-face test (`111` total tests passing).
