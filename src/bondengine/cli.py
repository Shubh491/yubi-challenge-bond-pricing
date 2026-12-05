"""Command-line interface for the High-Precision Bond Pricing Engine."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from bondengine.exceptions import BondEngineError, InvalidTermSheetError
from bondengine.precision import decimal_context, to_decimal
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.risk import risk_measures
from bondengine.schedule import BondTermSheet

_REQUIRED_BOND_FIELDS = (
    "id",
    "face_value",
    "coupon_rate",
    "frequency",
    "issue_date",
    "maturity_date",
    "day_count",
    "settlement_date",
)


def _parse_iso_date(value: Any, field_name: str) -> date:
    if not isinstance(value, str):
        raise InvalidTermSheetError(
            f"{field_name} must be a YYYY-MM-DD string, got {type(value).__name__}"
        )
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise InvalidTermSheetError(
            f"Invalid ISO date for {field_name}: {value!r}"
        ) from exc


def _parse_holidays(raw_holidays: Any) -> list[date]:
    if raw_holidays is None:
        return []
    if not isinstance(raw_holidays, list):
        raise InvalidTermSheetError("holidays must be a list of YYYY-MM-DD strings")
    return [_parse_iso_date(item, "holidays[]") for item in raw_holidays]


def _price_single_entry(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise InvalidTermSheetError("Bond entry must be a JSON object")

    for field in _REQUIRED_BOND_FIELDS:
        if field not in raw:
            raise InvalidTermSheetError(f"Missing required field: {field}")

    has_yield = "yield" in raw and raw["yield"] is not None
    has_clean = "clean_price" in raw and raw["clean_price"] is not None
    if has_yield == has_clean:
        raise InvalidTermSheetError(
            "Bond entry must specify exactly one of 'yield' or 'clean_price'"
        )

    bond = BondTermSheet(
        id=raw["id"],
        face_value=to_decimal(raw["face_value"], "face_value"),
        coupon_rate=to_decimal(raw["coupon_rate"], "coupon_rate"),
        frequency=raw["frequency"],
        issue_date=_parse_iso_date(raw["issue_date"], "issue_date"),
        maturity_date=_parse_iso_date(raw["maturity_date"], "maturity_date"),
        day_count=raw["day_count"],
        business_day_convention=raw.get("business_day_convention", "none"),
        holidays=_parse_holidays(raw.get("holidays", [])),
        end_of_month=raw.get("end_of_month", True),
    )
    settlement = _parse_iso_date(raw["settlement_date"], "settlement_date")

    if has_yield:
        y_dec = to_decimal(raw["yield"], "yield")
        p_res = price_from_yield(bond, settlement, y_dec)
        r_res = risk_measures(bond, settlement, y_dec)
        yield_out = str(y_dec)
        clean_per_100_out = str(p_res.clean_per_100)
    else:
        clean_in = to_decimal(raw["clean_price"], "clean_price")
        y_solved = yield_from_price(bond, settlement, clean_in)
        p_res = price_from_yield(bond, settlement, y_solved)
        r_res = risk_measures(bond, settlement, y_solved)
        yield_out = str(y_solved)
        clean_per_100_out = str(clean_in)

    with decimal_context():
        dv01_per_100 = r_res.dv01 * (Decimal("100") / bond.face_value)

    return {
        "id": bond.id,
        "settlement_date": settlement.isoformat(),
        "yield": yield_out,
        "clean": str(p_res.clean),
        "dirty": str(p_res.dirty),
        "accrued": str(p_res.accrued),
        "clean_per_100": clean_per_100_out,
        "dirty_per_100": str(p_res.dirty_per_100),
        "accrued_per_100": str(p_res.accrued_per_100),
        "macaulay_duration": str(r_res.macaulay_duration),
        "modified_duration": str(r_res.modified_duration),
        "convexity": str(r_res.convexity),
        "dv01": str(r_res.dv01),
        "dv01_per_100": str(dv01_per_100),
    }


def _format_decimal(value: str, places: int = 6) -> str:
    return f"{Decimal(value):.{places}f}"


def _print_results_table(results: list[dict[str, Any]]) -> None:
    header = (
        f"{'ID':<18} {'Settle':<10} {'Yield':>10} {'Clean/100':>11} "
        f"{'Dirty/100':>11} {'Accr/100':>10} {'ModDur':>9} {'Conv':>9} "
        f"{'DV01(abs)':>11} {'DV01/100':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        if "error" in row:
            print(f"{row['id']:<18} ERROR: {row['error']}")
            continue
        print(
            f"{row['id']:<18} "
            f"{row['settlement_date']:<10} "
            f"{_format_decimal(row['yield'], 6):>10} "
            f"{_format_decimal(row['clean_per_100'], 6):>11} "
            f"{_format_decimal(row['dirty_per_100'], 6):>11} "
            f"{_format_decimal(row['accrued_per_100'], 6):>10} "
            f"{_format_decimal(row['modified_duration'], 4):>9} "
            f"{_format_decimal(row['convexity'], 4):>9} "
            f"{_format_decimal(row['dv01'], 6):>11} "
            f"{_format_decimal(row['dv01_per_100'], 6):>10}"
        )


def run_price_command(input_path: Path, output_path: Path) -> int:
    """Process *input_path* JSON portfolio with the exact Decimal engine and write *output_path*."""
    try:
        raw_text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Error reading input file {input_path}: {exc}", file=sys.stderr)
        return 2

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        print(f"Malformed JSON in {input_path}: {exc}", file=sys.stderr)
        return 2

    if not isinstance(payload, dict) or not isinstance(payload.get("bonds"), list):
        print(
            f"Malformed input schema in {input_path}: expected JSON object with 'bonds' list",
            file=sys.stderr,
        )
        return 2

    results: list[dict[str, Any]] = []
    for entry in payload["bonds"]:
        bond_id = entry.get("id", "<missing>") if isinstance(entry, dict) else "<invalid>"
        if not isinstance(bond_id, str):
            bond_id = str(bond_id)
        try:
            results.append(_price_single_entry(entry))
        except BondEngineError as exc:
            results.append({"id": bond_id, "error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:
            results.append({"id": bond_id, "error": f"{type(exc).__name__}: {exc}"})

    output_payload = {"results": results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(output_payload, indent=2) + "\n")

    _print_results_table(results)
    return 0


def run_demo_command() -> int:
    """Run pricing on data/sample_bonds.json followed by the quick benchmark."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    sample_path = repo_root / "data" / "sample_bonds.json"
    output_path = repo_root / "output" / "results.json"
    bench_script = repo_root / "benchmarks" / "run_benchmark.py"

    print("=== Bond Pricing Engine Demo: Exact Decimal Portfolio Pricing ===")
    code = run_price_command(sample_path, output_path)
    if code != 0:
        return code

    print(f"\nSaved portfolio results to {output_path}")
    print("\n=== Running Quick Benchmark (N=300, S=50) ===")
    proc = subprocess.run(
        [sys.executable, str(bench_script), "--quick"],
        cwd=str(repo_root),
        check=False,
    )
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bondengine",
        description="High-Precision Bond Pricing Engine CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    price_parser = subparsers.add_parser("price", help="Price a JSON bond portfolio")
    price_parser.add_argument("--input", required=True, type=Path, help="Input JSON path")
    price_parser.add_argument("--output", required=True, type=Path, help="Output JSON path")

    subparsers.add_parser("demo", help="Run sample portfolio pricing and quick benchmark")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "price":
        return run_price_command(args.input, args.output)
    if args.command == "demo":
        return run_demo_command()
    return 2
