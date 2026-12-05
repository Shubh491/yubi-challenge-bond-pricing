from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.cli import main as cli_main
from bondengine.precision import decimal_context

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_BONDS_PATH = REPO_ROOT / "data" / "sample_bonds.json"


class TestCLI:
    def test_c1_sample_file_runs_with_per_bond_error_isolation(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        out_path = tmp_path / "results.json"
        exit_code = cli_main(["price", "--input", str(SAMPLE_BONDS_PATH), "--output", str(out_path)])
        assert exit_code == 0
        assert out_path.exists()

        payload = json.loads(out_path.read_text(encoding="utf-8"))
        results = payload["results"]
        assert len(results) >= 13

        errors = [r for r in results if "error" in r]
        valids = [r for r in results if "error" not in r]
        assert len(errors) == 1
        assert len(valids) >= 12
        assert "InvalidMaturityError" in errors[0]["error"]

        required_fields = {
            "id",
            "settlement_date",
            "yield",
            "clean",
            "dirty",
            "accrued",
            "clean_per_100",
            "dirty_per_100",
            "accrued_per_100",
            "macaulay_duration",
            "modified_duration",
            "convexity",
            "dv01",
            "dv01_per_100",
        }
        for row in valids:
            assert required_fields.issubset(row.keys())

        captured = capsys.readouterr()
        assert "ERROR" in captured.out or "InvalidMaturityError" in captured.out
        assert "DV01(abs)" in captured.out
        assert "DV01/100" in captured.out

    def test_c2_yield_to_clean_price_to_yield_roundtrip_via_cli(self, tmp_path: Path) -> None:
        base_bond = {
            "id": "RT-YIELD",
            "face_value": "1000",
            "coupon_rate": "0.06",
            "frequency": 2,
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "day_count": "30/360 US",
            "business_day_convention": "none",
            "settlement_date": "2025-03-20",
            "yield": "0.0525",
        }
        in1 = tmp_path / "in1.json"
        out1 = tmp_path / "out1.json"
        in1.write_text(json.dumps({"bonds": [base_bond]}), encoding="utf-8")

        assert cli_main(["price", "--input", str(in1), "--output", str(out1)]) == 0
        r1 = json.loads(out1.read_text(encoding="utf-8"))["results"][0]

        price_bond = dict(base_bond)
        price_bond["id"] = "RT-PRICE"
        del price_bond["yield"]
        price_bond["clean_price"] = r1["clean_per_100"]

        in2 = tmp_path / "in2.json"
        out2 = tmp_path / "out2.json"
        in2.write_text(json.dumps({"bonds": [price_bond]}), encoding="utf-8")

        assert cli_main(["price", "--input", str(in2), "--output", str(out2)]) == 0
        r2 = json.loads(out2.read_text(encoding="utf-8"))["results"][0]

        assert abs(Decimal(r2["yield"]) - Decimal("0.0525")) <= Decimal("1e-12")

    def test_c3_two_runs_produce_byte_identical_output_files(self, tmp_path: Path) -> None:
        out1 = tmp_path / "run1.json"
        out2 = tmp_path / "run2.json"

        assert cli_main(["price", "--input", str(SAMPLE_BONDS_PATH), "--output", str(out1)]) == 0
        assert cli_main(["price", "--input", str(SAMPLE_BONDS_PATH), "--output", str(out2)]) == 0

        assert out1.read_bytes() == out2.read_bytes()

    def test_c4_malformed_json_returns_exit_code_2(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        out = tmp_path / "out.json"

        code = cli_main(["price", "--input", str(bad_json), "--output", str(out)])
        assert code == 2
        captured = capsys.readouterr()
        assert captured.err.strip() != ""

        missing = tmp_path / "does_not_exist.json"
        code2 = cli_main(["price", "--input", str(missing), "--output", str(out)])
        assert code2 == 2

        bad_schema = tmp_path / "bad_schema.json"
        bad_schema.write_text(json.dumps({"wrong_key": []}), encoding="utf-8")
        code3 = cli_main(["price", "--input", str(bad_schema), "--output", str(out)])
        assert code3 == 2

    def test_c5_missing_required_field_yields_per_bond_error_not_crash(self, tmp_path: Path) -> None:
        bonds_payload = {
            "bonds": [
                {
                    "id": "GOOD-1",
                    "face_value": "100",
                    "coupon_rate": "0.05",
                    "frequency": 2,
                    "issue_date": "2024-01-15",
                    "maturity_date": "2026-01-15",
                    "day_count": "30/360 US",
                    "settlement_date": "2024-01-15",
                    "yield": "0.05",
                },
                {
                    "id": "MISSING-FIELD",
                    "face_value": "100",
                    # missing coupon_rate
                    "frequency": 2,
                    "issue_date": "2024-01-15",
                    "maturity_date": "2026-01-15",
                    "day_count": "30/360 US",
                    "settlement_date": "2024-01-15",
                    "yield": "0.05",
                },
            ]
        }
        in_path = tmp_path / "missing_field.json"
        out_path = tmp_path / "out.json"
        in_path.write_text(json.dumps(bonds_payload), encoding="utf-8")

        code = cli_main(["price", "--input", str(in_path), "--output", str(out_path)])
        assert code == 0

        results = json.loads(out_path.read_text(encoding="utf-8"))["results"]
        assert len(results) == 2
        assert "error" not in results[0]
        assert results[1]["id"] == "MISSING-FIELD"
        assert "error" in results[1]

    def test_c6_per_100_prices_equal_absolute_divided_by_face_times_100(self, tmp_path: Path) -> None:
        out_path = tmp_path / "results.json"
        assert cli_main(["price", "--input", str(SAMPLE_BONDS_PATH), "--output", str(out_path)]) == 0

        inputs_by_id = {
            b["id"]: b for b in json.loads(SAMPLE_BONDS_PATH.read_text(encoding="utf-8"))["bonds"]
        }
        results = json.loads(out_path.read_text(encoding="utf-8"))["results"]

        with decimal_context():
            for row in results:
                if "error" in row:
                    continue
                face = Decimal(str(inputs_by_id[row["id"]]["face_value"]))
                scale = Decimal("100") / face
                assert abs(Decimal(row["clean_per_100"]) - Decimal(row["clean"]) * scale) <= Decimal("1e-12")
                assert abs(Decimal(row["dirty_per_100"]) - Decimal(row["dirty"]) * scale) <= Decimal("1e-24")
                assert abs(Decimal(row["accrued_per_100"]) - Decimal(row["accrued"]) * scale) <= Decimal("1e-24")
                assert abs(Decimal(row["dv01_per_100"]) - Decimal(row["dv01"]) * scale) <= Decimal("1e-24")

    def test_c7_dv01_per_100_equals_dv01_scaled_for_distinct_face_values(self, tmp_path: Path) -> None:
        out_path = tmp_path / "results.json"
        assert cli_main(["price", "--input", str(SAMPLE_BONDS_PATH), "--output", str(out_path)]) == 0

        inputs_by_id = {
            b["id"]: b for b in json.loads(SAMPLE_BONDS_PATH.read_text(encoding="utf-8"))["bonds"]
        }
        results_by_id = {
            r["id"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))["results"]
        }

        target_ids = ("GILT-ACT365F", "US-30360-PAR", "HOL-MOD-FOLLOWING", "MM-ACT360")
        distinct_faces: set[Decimal] = set()

        with decimal_context():
            for bond_id in target_ids:
                face = Decimal(str(inputs_by_id[bond_id]["face_value"]))
                distinct_faces.add(face)
                row = results_by_id[bond_id]
                dv01_abs = Decimal(row["dv01"])
                dv01_100 = Decimal(row["dv01_per_100"])
                expected = dv01_abs * (Decimal("100") / face)
                assert dv01_100 == expected
                assert abs(dv01_100 - (dv01_abs / face) * Decimal("100")) <= Decimal("1e-24")

        assert len(distinct_faces) >= 3
