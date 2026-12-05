Tools used: Gemini 4 Hydrogen via Google Antigravity (code generation); Claude by Anthropic (architecture and code review).

# AI Engineering Log

Every mistake or user correction during development is appended below with:
1. **What was wrong**
2. **How it was detected**
3. **The fix**

---

### Entry 1 — End-of-Month (EOM) Roll for 28th/29th/30th Month-End Maturities
- **What was wrong:** Schedule generation clamped the day-of-month but did not implement the end-of-month roll for maturities on the 28th/29th/30th that are month-ends.
- **How it was detected:** Independent code review by Claude against the written spec.
- **The fix:** Added `end_of_month: bool = True` to `BondTermSheet`, moved backward-rolled coupon dates to month-end when `end_of_month=True` and `maturity_date` is month-end, documented the rule in `SPEC.md`, and added EOM tests (Fix 1).

### Entry 2 — Day-Count-Consistent Coupon Amounts
- **What was wrong:** Regular coupons were computed as `face * rate / frequency` for every day-count, which is inconsistent with ACT conventions and with accrued interest.
- **How it was detected:** Independent review by Claude.
- **The fix:** Updated `CouponPeriod` and `generate_schedule` so `30/360 US` and `30E/360` use `face * rate / frequency` for regular periods and `face * rate * year_fraction` for stubs, while `ACT/360`, `ACT/365F`, and `ACT/ACT ISDA` use `face * rate * year_fraction(accrual_start, accrual_end)` for all periods; documented in `SPEC.md` and added tests (Fix 2).

### Entry 3 — Missing Dedicated `dv01_per_100` Test
- **What was wrong:** The requested `dv01_per_100` test was not added as a standalone test in Phase 3c although the field was implemented (only an assertion inside an existing test was added).
- **How it was detected:** The pytest test count stayed at 103 after Phase 3c.
- **The fix:** Dedicated `test_c7_dv01_per_100_equals_dv01_scaled_for_distinct_face_values` test added in `tests/test_cli.py` covering four bonds with distinct face values (`100`, `1000`, `2000`, `5000`).
