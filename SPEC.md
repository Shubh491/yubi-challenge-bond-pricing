# High-Precision Bond Pricing Engine — Specification

## 1. Numeric & Determinism Policy

- **Reference Monetary Arithmetic:** All money, coupon, year-fraction, and pricing math in the reference path uses Python's `decimal.Decimal` inside a local context configured with:
  - `prec = 28`
  - `rounding = decimal.ROUND_HALF_EVEN`
- **Fast Path (Planned Phase):** A vectorized `numpy.float64` path will be added in a subsequent phase and cross-validated against the `Decimal` path within `1e-8` per `100` face value (`I8`).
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

### 4.2 Backward Generation & Stubs
- **Zero Coupon (`frequency == 0`):** Requires `coupon_rate == 0`. Emits a single cash flow `(adjust(maturity_date), face_value)`.
- **Coupon-Bearing (`frequency in {1, 2, 4, 12}`):**
  1. Let `step_months = 12 // frequency`.
  2. Anchor at `maturity_date` and step backward by `k * step_months` months (`k = 0, 1, 2, ...`), clamping the day of month to the last day of the target month (`min(maturity_date.day, days_in_month)`). Anchoring every step to `maturity_date` prevents month-end drift (e.g. `Mar 31 -> Feb 28/29 -> Jan 31`, `Feb 29 -> Feb 28 -> Feb 29`).
  3. Stop when the stepped date `d_k <= issue_date`.
  4. Let `prev_regular = d_k` (the stepped date at or immediately before `issue_date`). The unadjusted coupon boundaries are `[issue_date, d_{k-1}, ..., d_1, maturity_date]`.
  5. Regular coupon amount: `regular_coupon = face_value * (coupon_rate / Decimal(frequency))`.
  6. If `issue_date > prev_regular` (short first stub), the first period coupon is pro-rated using the bond's day-count convention:
     $$\text{first\_coupon} = \text{regular\_coupon} \times \frac{\text{year\_fraction}(\text{issue\_date}, u_1)}{\text{year\_fraction}(\text{prev\_regular}, u_1)}$$
     where $u_1$ is the first unadjusted coupon date after `issue_date`.
  7. Each cash flow is `(adjust(u_i), coupon_i)` for $i = 1, \dots, n-1$, and the final cash flow at maturity is `(adjust(maturity_date), face_value + coupon_n)`.

---

## 5. System Invariants (`I1`–`I9`)

The full pricing engine must satisfy all of the following invariants:

- **I1:** `price(yield(price))` round-trips within `1e-10`.
- **I2:** `price` is strictly decreasing in `yield`.
- **I3:** Par bond: `yield == coupon_rate` on a coupon date $\implies$ `clean_price == face_value`.
- **I4:** `dirty_price == clean_price + accrued`, and `0 <= accrued < one_coupon_payment`.
- **I5:** Total undiscounted cash flows `== face_value + n * coupon` (for regular schedules without stubs; adjusted appropriately for stubs).
- **I6:** Identical input produces bit-identical output.
- **I7:** Modified duration and convexity match finite-difference bumps within tolerance.
- **I8:** `Decimal` path and `float64` path agree within `1e-8` per `100` face value.
- **I9:** Invalid input (`maturity <= settlement`, bad `frequency`, `yield <= -100% * frequency`, etc.) raises a clear typed error.
