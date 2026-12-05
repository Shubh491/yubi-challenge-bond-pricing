# High-Precision Bond Pricing Engine — Specification

## 1. Numeric & Determinism Policy

- **Reference Monetary Arithmetic:** All money, coupon, year-fraction, and pricing math in the reference path uses Python's `decimal.Decimal` inside a local context configured with:
  - `prec = 28`
  - `rounding = decimal.ROUND_HALF_EVEN`
- **Fast Path:** A vectorized `numpy.float64` path (`bondengine.fast`) is implemented and validated against the `Decimal` path within `1e-8` per `100` face (`I8`).
- **Determinism:** No wall-clock calls (`datetime.now`, `date.today`, `time.time`) in engine logic; no unseeded randomness.
- **No Hard-Coding / Lookup Tables:** All day-count rules, leap-year logic, schedule generation, and numerical solvers are implemented from first principles.

---

## 2. Domain Model & Term Sheet Fields

A bond term sheet contains:

| Field | Type | Description / Constraints |
|---|---|---|
| `id` | `str` | Non-empty bond identifier |
| `face_value` | `Decimal` | Redemption par amount (`> 0`) |
| `coupon_rate` | `Decimal` | Annual coupon rate in decimal form (e.g. `Decimal("0.05")` for 5%; `>= 0`) |
| `frequency` | `int` | Coupon payments per year: `0` (zero coupon), `1` (annual), `2` (semi-annual), `4` (quarterly), `12` (monthly) |
| `issue_date` | `datetime.date` | Bond issue / dated date (`< maturity_date`) |
| `maturity_date` | `datetime.date` | Bond redemption date (`> issue_date`) |
| `day_count` | `str` | One of `"30/360 US"`, `"30E/360"`, `"ACT/360"`, `"ACT/365F"`, `"ACT/ACT ISDA"` |
| `business_day_convention` | `str` | One of `"none"`, `"following"`, `"modified_following"` |
| `holidays` | `Collection[datetime.date]` | Non-business calendar holidays (weekends Saturday/Sunday are always non-business days) |
| `end_of_month` | `bool` | Default `True`. When `True` and `maturity_date` is the last day of its month, backward-rolled coupon dates snap to the last day of their month |

Invalid inputs raise clear, typed exceptions inheriting from `BondEngineError` (and `ValueError` where appropriate for domain validation).

---

## 3. Day Count Conventions

Every convention exposes:
- `day_count(d1: date, d2: date) -> int`
- `year_fraction(d1: date, d2: date) -> Decimal`

For `d1 == d2`, `day_count == 0` and `year_fraction == Decimal("0")`. For `d1 > d2`, a typed `InvalidDateRangeError` is raised.

Let $d_1 = (y_1, m_1, D_1)$ and $d_2 = (y_2, m_2, D_2)$ with $d_1 \le d_2$.  
Leap year rule: `y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)` (e.g. `2024` and `2000` are leap years; `2100` is not).

### 3.1 `30/360 US` (NASD / SIA Bond Basis)
1. Initialize $d_1' = D_1$, $d_2' = D_2$.
2. If both `d1` and `d2` are the last day of February (28th in non-leap year, 29th in leap year), set $d_2' = 30$.
3. If `d1` is the last day of February, set $d_1' = 30$.
4. If $d_2' = 31$ and $d_1' \in \{30, 31\}$, set $d_2' = 30$.
5. If $d_1' = 31$, set $d_1' = 30$.
6. $\text{day\_count} = 360(y_2 - y_1) + 30(m_2 - m_1) + (d_2' - d_1')$.
7. $\text{year\_fraction} = \text{Decimal}(\text{day\_count}) / \text{Decimal}(360)$.

### 3.2 `30E/360` (Eurobond Basis)
1. Initialize $d_1' = 30$ if $D_1 = 31$ else $D_1$; $d_2' = 30$ if $D_2 = 31$ else $D_2$.
2. $\text{day\_count} = 360(y_2 - y_1) + 30(m_2 - m_1) + (d_2' - d_1')$.
3. $\text{year\_fraction} = \text{Decimal}(\text{day\_count}) / \text{Decimal}(360)$.

### 3.3 `ACT/360`
- $\text{day\_count} = (d_2 - d_1).\text{days}$
- $\text{year\_fraction} = \text{Decimal}(\text{day\_count}) / \text{Decimal}(360)$

### 3.4 `ACT/365F`
- $\text{day\_count} = (d_2 - d_1).\text{days}$
- $\text{year\_fraction} = \text{Decimal}(\text{day\_count}) / \text{Decimal}(365)$

### 3.5 `ACT/ACT ISDA`
- $\text{day\_count} = (d_2 - d_1).\text{days}$
- Split $[d_1, d_2)$ across calendar years $y \in [y_1, y_2]$:
  - $\text{start}_y = \max(d_1, \text{date}(y, 1, 1))$
  - $\text{end}_y = \min(d_2, \text{date}(y + 1, 1, 1))$
  - $\Delta_y = (\text{end}_y - \text{start}_y).\text{days}$
  - $B_y = 366$ if leap year else $365$
  - $\text{year\_fraction} = \sum_{y=y_1}^{y_2} \frac{\text{Decimal}(\Delta_y)}{\text{Decimal}(B_y)}$

---

## 4. Coupon Schedule & Cash Flows

### 4.1 Business Day Adjustment
A date $d$ is a business day iff `d.weekday() < 5` (Monday–Friday) and `d not in holidays`.
- `none`: return `d` unchanged.
- `following`: advance forward 1 calendar day at a time until a business day is reached.
- `modified_following`: apply `following`; if the resulting date is in a different calendar month than `d`, step backward from `d` 1 calendar day at a time until a business day is reached.

Business-day conventions are applied to **payment dates only**. Unadjusted accrual dates do not shift.

### 4.2 Backward Generation, End-of-Month Roll, Stubs, and Day-Count-Consistent Coupons
- **Zero Coupon (`frequency == 0`):** Requires `coupon_rate == 0`. Emits a single cash flow `(adjust(maturity_date), face_value)`.
- **Coupon-Bearing (`frequency in {1, 2, 4, 12}`):**
  1. Let `step_months = 12 // frequency`.
  2. Anchor at `maturity_date` and step backward by `k * step_months` months (`k = 0, 1, 2, ...`), clamping the day of month to the last day of the target month (`min(maturity_date.day, days_in_month)`). Anchoring every step to `maturity_date` prevents month-end drift.
  3. **End-of-Month (EOM) Roll:** If `end_of_month` is `True` and `maturity_date` is the last day of its month, move each backward-rolled coupon date to the last day of its target month immediately after stepping backward (e.g., `2030-02-28` rolls back to `2029-08-31`, `2029-02-28`, `2028-08-31`, `2028-02-29`). When `end_of_month` is `False` (or `maturity_date` is not month-end), keep simple day clamping.
  4. Stop when the stepped date `d_k <= issue_date`.
  5. Let `prev_regular = d_k` (the stepped date at or immediately before `issue_date`). The unadjusted coupon boundaries are `[issue_date, d_{k-1}, ..., d_1, maturity_date]`. If `issue_date > prev_regular`, the first period `[issue_date, d_{k-1}]` is a short first stub.
  6. **Coupon Amounts Consistent with Day Count:**
     - **`30/360 US` and `30E/360`:**
       - Regular period: `coupon = face_value * (coupon_rate / Decimal(frequency))`
       - Stub period: `coupon = face_value * coupon_rate * year_fraction(accrual_start, accrual_end)`
     - **`ACT/360`, `ACT/365F`, `ACT/ACT ISDA`:**
       - Every period (regular and stub): `coupon = face_value * coupon_rate * year_fraction(accrual_start, accrual_end)`, where for a regular period `accrual_start` is the previous unadjusted accrual end date.
  7. Each cash flow is `(adjust(u_i), coupon_i)` for $i = 1, \dots, n-1$, and the final cash flow at maturity is `(adjust(maturity_date), face_value + coupon_n)`.

---

## 5. Accrued Interest, Pricing, Yield Solver, and Risk Measures

### 5.1 Settlement & Yield Domains
- **Settlement:** Must be a plain `datetime.date` satisfying `issue_date <= s < maturity_date`; otherwise `InvalidSettlementError` is raised.
- **Yield:** Must be a finite `Decimal` strictly greater than `-frequency` for coupon bonds (`y > -f`) or strictly greater than `-1` for zero-coupon bonds (`y > -1`); otherwise `InvalidYieldError` is raised.

### 5.2 Discounting & Accrued Interest Convention
Let $P_0$ be the current accrual period containing settlement $s$ (`a0 = P0.accrual_start`, `b0 = P0.accrual_end`, `n0 = P0.notional_start`), and let remaining periods $j = 0, \dots, m - 1$ be those with `accrual_end > s`.

- **Unadjusted Accrual Dates Convention:** Discount exponents $\tau_j$ and accrued interest fractions use the **unadjusted accrual dates** (`accrual_start`, `accrual_end`, `notional_start`). Business-day convention adjustment affects **payment dates only**.
- **Coupon Bonds ($f \ge 1$):**
  - Fractional first-period exponent:
    $$w = \frac{\text{year\_fraction}(s, b_0)}{\text{year\_fraction}(n_0, b_0)}$$
  - Period exponent: $\tau_j = w + j$ (in coupon periods).
  - Discount factor: $DF_j = (1 + y / f)^{-\tau_j}$, applied uniformly to **all** remaining periods including the final period (compound formula throughout; no simple-interest final-period special case).
  - Dirty price: $P_{\text{dirty}} = \sum_{j=0}^{m-1} \text{total\_amount}_j \cdot DF_j$.
- **Zero-Coupon Bonds ($f = 0$):**
  - Annual compounding with $t = \text{year\_fraction}(s, \text{maturity\_date})$:
    $$P_{\text{dirty}} = \text{face\_value} \cdot (1 + y)^{-t}$$
- **Accrued Interest:**
  - `0` for zero-coupon bonds and when $s == a_0$.
  - Otherwise: $\text{accrued} = \text{coupon\_amount}(P_0) \cdot \frac{\text{year\_fraction}(a_0, s)}{\text{year\_fraction}(a_0, b_0)}$.
- **Clean Price & Per-100 Scaling:**
  - $\text{clean} = \text{dirty} - \text{accrued}$.
  - Per-100 values: $\text{amount} / \text{face\_value} \times 100$.
- **ACT Day-Count Par Pricing Note:** Under `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA`, coupon payments scale with period day count (`face * rate * year_fraction`), so a par-coupon bond (`y == coupon_rate`) on a coupon date prices close to `100` (e.g., within `0.1` per `100` face for `ACT/365F`) rather than identically `100.0`, because semi-annual periods differ slightly in calendar length (e.g., 181 vs. 184 days).

### 5.3 Yield Solver (`yield_from_price`)
- Target dirty price: $\text{dirty\_target} = (\text{clean\_per\_100} / 100) \cdot \text{face\_value} + \text{accrued}$ (requires finite positive `clean_price_per_100`, else `PriceOutOfRangeError`).
- Brackets the root $(lo, hi)$ with lower bound just above the domain limit (`-f` or `-1`) and upper bound found by doubling from `1.0` up to a cap (`1e9`). Raises `PriceOutOfRangeError` if the target is not achievable inside the domain.
- Solves $P_{\text{dirty}}(y) - \text{dirty\_target} = 0$ via safeguarded Newton-Raphson using the analytical derivative $dP_{\text{dirty}}/dy$, falling back to bisection whenever a Newton step leaves `(lo, hi)`.
- Terminates when `|step| < 1e-16`; raises `YieldSolverError` if not converged within `200` iterations.

### 5.4 Risk Measures (`risk_measures`)
Evaluated on dirty price $P$ using $f = \text{frequency}$ (or $f = 1$, $\tau = t$ for zero-coupon):
- $\text{Macaulay Duration} = \frac{1}{f} \frac{\sum_j \tau_j \cdot PV_j}{P}$
- $\text{Modified Duration} = \frac{\text{Macaulay Duration}}{1 + y / f}$
- $\text{Convexity} = \frac{1}{f^2 (1 + y / f)^2} \frac{\sum_j \tau_j (\tau_j + 1) \cdot PV_j}{P}$
- $\text{DV01} = \text{Modified Duration} \cdot P \cdot 0.0001$ (price change per 1 bp, in absolute amount terms)

---

## 6. Reusable Cash-Flow Grid & Vectorized Fast Path

- **Source-of-Truth Policy:** The `Decimal` engine (`prec=28`, `ROUND_HALF_EVEN`) is the single source of truth for all schedule, day-count, accrued, pricing, yield-solving, and risk calculations. The NumPy `float64` module (`bondengine.fast`) is a validated fast path that must agree with the `Decimal` path within `1e-8` per `100` face value (`I8`).
- **Yield-Independent `CashFlowGrid` (`pricing.py`):**
  - `build_grid(bond, settlement, schedule=None) -> CashFlowGrid` performs settlement validation, schedule generation, day-count year fractions, `w`, $\tau_j$, cash-flow amounts, and accrued interest **once** per valuation/solve/risk call, rather than repeating calendar work inside solver iterations.
  - `price_from_yield`, `yield_from_price` (`solve_yield_from_grid`), `discounted_cash_flow_terms`, and `risk_measures` all operate directly on `CashFlowGrid`.
- **Vectorized `float64` Batch Engine (`fast.py`):**
  - `BatchGrid.from_grids(grids)` flattens a sequence of exact `Decimal`-prepared `CashFlowGrid` objects into contiguous `float64` arrays (`tau`, `amount`, `f_eff`, `face`, `accrued`) and an `int64` `bond_index` map, retaining references to the source `CashFlowGrid` objects for fallback.
  - `price_batch(batch, yields)` computes `pv = amount * (1 + y[idx] / f[idx]) ** (-tau)` and aggregates per-bond dirty prices via `np.bincount(idx, weights=pv, minlength=n_bonds)`, returning `(clean_per_100, dirty_per_100, accrued_per_100)`.
  - `risk_batch(batch, yields)` evaluates `(macaulay, modified, convexity, dv01)` using the exact formulas of `risk.py` aggregated via `np.bincount`.
  - `yield_batch(batch, clean_per_100, max_iter=100)` runs per-bond bracketing and vectorized safeguarded Newton-Raphson with bisection fallback. Any item that fails to converge within `max_iter` is resolved by the exact `Decimal` solver (`solve_yield_from_grid`), returning `(yields, converged_mask, n_fallback)`.

---

## 7. CLI JSON Input & Output Format

### 7.1 Input Format
The CLI accepts a UTF-8 JSON object `{"bonds": [ ... ]}` where each bond object contains:
- Required fields: `id` (`str`), `face_value` (str/number), `coupon_rate` (str/number), `frequency` (`int` in `{0, 1, 2, 4, 12}`), `issue_date` (`YYYY-MM-DD`), `maturity_date` (`YYYY-MM-DD`), `day_count`, `settlement_date` (`YYYY-MM-DD`), and **exactly one** of `"yield"` or `"clean_price"` (per 100 face).
- Optional fields: `business_day_convention` (default `"none"`), `holidays` (default `[]`), `end_of_month` (default `true`).
- Numeric inputs are parsed into `Decimal` via `str()` / string parsing so no binary float rounding enters.

### 7.2 Output & Error Semantics
- Evaluates each bond using the exact `Decimal` engine (`price_from_yield` / `yield_from_price` and `risk_measures`), writes deterministic JSON (`{"results": [...]}` with LF line endings), and prints a summary table.
- If `"yield"` is supplied, prices and risk are computed and `"yield"` is echoed; if `"clean_price"` is supplied, the yield is solved and `"clean_per_100"` is echoed.
- Per-bond errors are isolated: invalid entries emit `{"id": ..., "error": "<TypedError>: <message>"}` without aborting remaining bonds (exit code `0`).
- Unreadable files, invalid JSON syntax, or missing top-level `"bonds"` list return exit code `2` with a clear message on `stderr`.

---

## 8. System Invariants (`I1`–`I9`)

The full pricing engine must satisfy all of the following invariants:

- **I1:** `price(yield(price))` round-trips within `1e-10`.
- **I2:** `price` is strictly decreasing in `yield`.
- **I3:** Par bond under `30/360 US` or `30E/360`: `yield == coupon_rate` on a coupon date implies `clean_price == face_value` exactly. Under ACT conventions the result is close to, but not identically, the face value (see section 5.2).
- **I4:** `dirty_price == clean_price + accrued`, and `0 <= accrued < one_coupon_payment`.
- **I5:** Total undiscounted cash flows `== face_value + n * coupon` (for regular schedules without stubs; adjusted appropriately for stubs).
- **I6:** Identical input produces bit-identical output.
- **I7:** Modified duration and convexity match finite-difference bumps within tolerance.
- **I8:** `Decimal` path and `float64` path agree within `1e-8` per `100` face value.
- **I9:** Invalid input (`maturity <= settlement`, bad `frequency`, `yield <= -100% * frequency`, etc.) raises a clear typed error.

---

## 9. Known Limitations

- **No `ACT/ACT ICMA` yet:** Only `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA` are currently implemented.
- **Feb-end `30/360` handling:** Handled by period-proportional accrual (`year_fraction(a0, s) / year_fraction(a0, b0)`), and note that under `30/360 US` / `30E/360`, settling on the 30th of a 31-day month when `accrual_end` is the 31st yields `year_fraction(a0, s) == year_fraction(a0, b0)` (`accrued == coupon_amount`, `w == 0`).
- **No per-item error isolation in batch fast path:** The batch fast path has no per-item error isolation: if one bond's target price is infeasible, the exact fallback raises and the whole batch call raises. The CLI is unaffected because it prices each bond individually with the exact engine.
- **Grid preparation dominates one-off pricing:** Schedule and grid preparation in the exact `Decimal` engine (about 0.2 ms per bond, measured) dominates the cost of one-off pricing; repricing a prepared portfolio is about three orders of magnitude faster.
