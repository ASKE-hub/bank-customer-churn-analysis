import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import bank_pipeline as pipeline


def record(**changes):
    row = {
        "CustomerId": "SYN001", "CreditScore": "650", "Geography": "FRA",
        "Gender": "Female", "Age": "42", "Tenure": "5", "Balance": "120000",
        "NumOfProducts": "2", "HasCrCard": "1", "IsActiveMember": "1",
        "EstimatedSalary": "80000", "Exited": "0", "Surname": "PRIVATE_SENTINEL",
    }
    row.update(changes)
    return row


class FeatureTests(unittest.TestCase):
    def test_safe_ratio_and_identifier_target_exclusion(self):
        rows, report = pipeline.prepare_records([record()], data_kind="synthetic")
        self.assertEqual(rows[0]["Balance_v_Sal"], 1.5)
        self.assertEqual(rows[0]["Balance_v_Sal_Unavailable"], 0)
        self.assertEqual(rows[0]["Geography"], "France")
        self.assertNotIn("CustomerId", rows[0])
        self.assertNotIn("Surname", rows[0])
        self.assertNotIn("Exited", pipeline.FEATURE_COLUMNS)
        self.assertFalse(report["model_trained"])

    def test_zero_salary_is_explicit_missing_ratio(self):
        rows, report = pipeline.prepare_records([record(EstimatedSalary="0")], data_kind="synthetic")
        self.assertIsNone(rows[0]["Balance_v_Sal"])
        self.assertEqual(rows[0]["Balance_v_Sal_Unavailable"], 1)
        self.assertEqual(report["warnings"]["Balance_v_Sal:ZERO_SALARY"], 1)

    def test_ratio_overflow_never_exports_infinity(self):
        rows, report = pipeline.prepare_records([record(Balance="1e308", EstimatedSalary="1e-308")], data_kind="synthetic")
        self.assertIsNone(rows[0]["Balance_v_Sal"])
        self.assertEqual(report["warnings"]["Balance_v_Sal:NONFINITE_RESULT"], 1)
        for value in rows[0].values():
            if isinstance(value, float):
                self.assertTrue(math.isfinite(value))

    def test_ratio_underflow_is_unavailable_without_rejecting_valid_inputs(self):
        rows, report = pipeline.prepare_records(
            [record(Balance="1e-308", EstimatedSalary="1e308")], data_kind="synthetic")
        self.assertEqual(report["accepted_rows"], 1)
        self.assertEqual(report["rejected_rows"], 0)
        self.assertEqual(rows[0]["Balance"], 1e-308)
        self.assertEqual(rows[0]["EstimatedSalary"], 1e308)
        self.assertIsNone(rows[0]["Balance_v_Sal"])
        self.assertEqual(rows[0]["Balance_v_Sal_Unavailable"], 1)
        self.assertEqual(report["warnings"], {"Balance_v_Sal:UNDERFLOW_RESULT": 1})

    def test_ratio_genuine_zero_and_representable_subnormal_remain_available(self):
        for balance, salary, expected in (("0", "1e308", 0.0),
                                          ("-0", "1e308", 0.0),
                                          ("1e-308", "2", 5e-309),
                                          ("5e-324", "1", 5e-324)):
            with self.subTest(balance=balance, salary=salary):
                rows, report = pipeline.prepare_records(
                    [record(Balance=balance, EstimatedSalary=salary)], data_kind="synthetic")
                self.assertEqual(rows[0]["Balance_v_Sal"], expected)
                self.assertEqual(rows[0]["Balance_v_Sal_Unavailable"], 0)
                self.assertEqual(report["warnings"], {})

    def test_invalid_numeric_values_are_quarantined(self):
        cases = [
            ("EstimatedSalary", "-999999", "NEGATIVE"),
            ("Balance", "nan", "NONFINITE"),
            ("Balance", "inf", "NONFINITE"),
            ("Age", "", "MISSING"),
            ("Age", "0", "NOT_POSITIVE"),
            ("Tenure", "3.5", "NOT_INTEGER"),
            ("Tenure", "-1e-400", "NEGATIVE"),
            ("Tenure", "1e-999999999999999999999", "NOT_NUMERIC"),
            ("HasCrCard", "2", "NOT_BINARY"),
            ("Exited", "bad", "NOT_NUMERIC"),
        ]
        for column, value, reason in cases:
            with self.subTest(column=column, value=value):
                rows, report = pipeline.prepare_records([record(**{column: value})], data_kind="synthetic")
                self.assertEqual(rows, [])
                self.assertEqual(report["rejection_reasons"], {column + ":" + reason: 1})

    def test_monetary_fields_reject_negative_underflow(self):
        for column in ("Balance", "EstimatedSalary"):
            for value in ("-1e-400", "-1e-9999"):
                with self.subTest(column=column, value=value):
                    rows, report = pipeline.prepare_records(
                        [record(**{column: value})], data_kind="synthetic")
                    self.assertEqual(rows, [])
                    self.assertEqual(report["rejection_reasons"], {column + ":NEGATIVE": 1})

    def test_monetary_fields_reject_positive_underflow(self):
        for column in ("Balance", "EstimatedSalary"):
            for value in ("1e-400", "1e-9999"):
                with self.subTest(column=column, value=value):
                    rows, report = pipeline.prepare_records(
                        [record(**{column: value})], data_kind="synthetic")
                    self.assertEqual(rows, [])
                    self.assertEqual(report["rejection_reasons"], {column + ":UNDERFLOW": 1})
                    self.assertNotIn("Balance_v_Sal:ZERO_SALARY", report["warnings"])

    def test_monetary_fields_accept_signed_zero_and_small_positive_values(self):
        for value in ("-0", "-0.0", "-0e-400", "0", "1e-308", "5e-324"):
            with self.subTest(value=value):
                rows, report = pipeline.prepare_records(
                    [record(Balance=value, EstimatedSalary=value)], data_kind="synthetic")
                self.assertEqual(report["accepted_rows"], 1)
                self.assertTrue(math.isfinite(rows[0]["Balance"]))
                self.assertTrue(math.isfinite(rows[0]["EstimatedSalary"]))
                if float(value) == 0:
                    self.assertIsNone(rows[0]["Balance_v_Sal"])
                else:
                    self.assertEqual(rows[0]["Balance_v_Sal"], 1.0)

    def test_integer_fields_reject_fractions_hidden_by_float_rounding(self):
        for column, value in (("Exited", "1.00000000000000001"),
                              ("Age", "2.99999999999999999"),
                              ("Tenure", "1e-400")):
            with self.subTest(column=column):
                rows, report = pipeline.prepare_records([record(**{column: value})], data_kind="synthetic")
                self.assertEqual(rows, [])
                self.assertEqual(report["rejection_reasons"], {column + ":NOT_INTEGER": 1})

    def test_integer_fields_preserve_exact_values_and_scientific_notation(self):
        rows, _ = pipeline.prepare_records(
            [record(CreditScore="9007199254740993", Tenure="5e0", Age="42.0")], data_kind="synthetic")
        self.assertEqual(rows[0]["CreditScore"], 9007199254740993)
        self.assertEqual(rows[0]["Tenure"], 5)
        self.assertEqual(rows[0]["Age"], 42)

    def test_all_duplicate_customer_rows_are_rejected(self):
        rows, report = pipeline.prepare_records([record(), record(Exited="1"), record(CustomerId="UNIQUE")], data_kind="synthetic")
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["rejected_rows"], 2)
        self.assertEqual(report["rejection_reasons"]["CustomerId:DUPLICATE"], 2)

    def test_blank_identity_is_rejected(self):
        rows, report = pipeline.prepare_records([record(CustomerId=" ")], data_kind="synthetic")
        self.assertEqual(rows, [])
        self.assertEqual(report["rejection_reasons"], {"CustomerId:MISSING": 1})

    def test_target_cannot_influence_split_or_features(self):
        first, _ = pipeline.prepare_records([record(Exited="0")], data_kind="synthetic")
        second, _ = pipeline.prepare_records([record(Exited="1")], data_kind="synthetic")
        self.assertEqual(first[0]["Split"], second[0]["Split"])
        for column in pipeline.FEATURE_COLUMNS:
            self.assertEqual(first[0][column], second[0][column])

    def test_row_order_does_not_change_output_or_split(self):
        records = [record(CustomerId=f"SYN{i:03}", Exited=str(i % 2)) for i in range(100)]
        first, report_a = pipeline.prepare_records(records, data_kind="synthetic")
        second, report_b = pipeline.prepare_records(reversed(records), data_kind="synthetic")
        self.assertEqual(first, second)
        self.assertEqual(report_a, report_b)
        self.assertEqual(sum(report_a["split_rows"].values()), 100)

    def test_missing_unknown_categories_have_fixed_vocabulary(self):
        rows, report = pipeline.prepare_records([record(Geography="=PRIVATE_FORMULA", Gender="")], data_kind="synthetic")
        self.assertEqual(rows[0]["Geography"], "OTHER")
        self.assertEqual(rows[0]["Gender"], "MISSING")
        self.assertNotIn("PRIVATE_FORMULA", json.dumps(report))
        self.assertNotIn("PRIVATE_SENTINEL", json.dumps(rows))

    def test_record_iterator_stops_at_row_bound(self):
        produced = 0
        def records():
            nonlocal produced
            for _ in range(pipeline.MAX_ROWS + 2):
                produced += 1
                yield record()
        with self.assertRaisesRegex(pipeline.InputError, "ROW_LIMIT_EXCEEDED"):
            pipeline.prepare_records(records(), data_kind="synthetic")
        self.assertEqual(produced, pipeline.MAX_ROWS + 1)

    def test_data_kind_must_be_declared(self):
        with self.assertRaisesRegex(pipeline.InputError, "DATA_KIND_REQUIRED"):
            pipeline.prepare_records([record()], data_kind="private")


class CsvAndCliTests(unittest.TestCase):
    def write_csv(self, path, rows, columns=None):
        columns = list(columns or pipeline.REQUIRED_COLUMNS)
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def test_case_insensitive_headers_and_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            cols = [column.lower() for column in pipeline.REQUIRED_COLUMNS]
            self.write_csv(path, [{key.lower(): value for key, value in record().items()}], cols)
            rows, fingerprint = pipeline.load_csv(path)
            self.assertEqual(rows[0]["CustomerId"], "SYN001")
            self.assertEqual(len(fingerprint), 64)

    def test_ambiguous_and_missing_headers_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            path.write_text("CustomerId,CustomerID\nA,B\n", encoding="utf-8")
            with self.assertRaisesRegex(pipeline.InputError, "AMBIGUOUS_HEADERS"):
                pipeline.load_csv(path)
            path.write_text("CustomerId\nA\n", encoding="utf-8")
            with self.assertRaisesRegex(pipeline.InputError, "MISSING_REQUIRED_COLUMNS"):
                pipeline.load_csv(path)

    def test_row_width_mismatch_rejects_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.csv"
            columns = [*pipeline.REQUIRED_COLUMNS, "Ignored"]
            values = [record()[column] for column in pipeline.REQUIRED_COLUMNS]
            for suffix in ([], ["safe", "extra"]):
                with self.subTest(field_count=len(values + suffix)):
                    with source.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(columns)
                        writer.writerow(values + suffix)
                    diagnostic = io.StringIO()
                    with contextlib.redirect_stderr(diagnostic):
                        code = pipeline.main(["--input", str(source), "--output-dir",
                                              str(root / "result"), "--data-kind", "synthetic"])
                    self.assertEqual(code, 1)
                    self.assertEqual(json.loads(diagnostic.getvalue()),
                                     {"status": "INPUT_REJECTED", "reason": "ROW_WIDTH_MISMATCH"})
                    self.assertFalse((root / "result").exists())

    def test_nul_csv_rejected_before_output_without_raw_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.csv"
            for column in ("CustomerId", "Geography", "Ignored"):
                with self.subTest(column=column):
                    output = root / column
                    self.write_csv(source, [record(**{column: "SENSITIVE\x00VALUE"})],
                                   [*pipeline.REQUIRED_COLUMNS, "Ignored"])
                    diagnostic = io.StringIO()
                    with contextlib.redirect_stderr(diagnostic), contextlib.redirect_stdout(io.StringIO()):
                        code = pipeline.main(["--input", str(source), "--output-dir",
                                              str(output), "--data-kind", "synthetic"])
                    self.assertEqual(code, 1)
                    self.assertEqual(json.loads(diagnostic.getvalue()),
                                     {"status": "INPUT_REJECTED", "reason": "INVALID_CSV"})
                    self.assertFalse(output.exists())

    def test_explicit_empty_ignored_field_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.csv"
            self.write_csv(source, [record()], [*pipeline.REQUIRED_COLUMNS, "Ignored"])
            records, _ = pipeline.load_csv(source)
            rows, report = pipeline.prepare_records(records, data_kind="synthetic")
            self.assertEqual(report["accepted_rows"], 1)
            self.assertNotIn("Ignored", rows[0])

    def test_input_failures_are_private_leave_no_output_and_allow_repair(self):
        for failure in ("missing", "read_error", "invalid_utf8", "unterminated_quote"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "PRIVATE_SOURCE_NAME.csv", root / "result"
                self.write_csv(source, [record()])
                valid_bytes = source.read_bytes()
                if failure == "missing":
                    source.unlink()
                elif failure == "invalid_utf8":
                    source.write_bytes(valid_bytes + b"PRIVATE_ROW_DETAIL\xff\n")
                elif failure == "unterminated_quote":
                    source.write_bytes(valid_bytes + b'"PRIVATE_ROW_DETAIL\n')
                before = source.read_bytes() if source.exists() else None
                read_patch = (
                    mock.patch.object(Path, "open", side_effect=OSError("PRIVATE_READ_DETAIL"))
                    if failure == "read_error" else contextlib.nullcontext())
                argv = ["--input", str(source), "--output-dir", str(output),
                        "--data-kind", "synthetic"]
                diagnostic, stdout = io.StringIO(), io.StringIO()
                with read_patch, contextlib.redirect_stderr(diagnostic), contextlib.redirect_stdout(stdout):
                    self.assertEqual(pipeline.main(argv), 1)
                expected = ({"status": "IO_FAILED"} if failure in {"missing", "read_error"}
                            else {"status": "INPUT_REJECTED", "reason": "INVALID_CSV"})
                self.assertEqual(json.loads(diagnostic.getvalue()), expected)
                self.assertEqual(stdout.getvalue(), "")
                self.assertFalse(output.exists())
                self.assertEqual(source.read_bytes() if source.exists() else None, before)

                source.write_bytes(valid_bytes)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(pipeline.main(argv), 0)
                report = json.loads((output / "quality.json").read_text())
                self.assertEqual((report["accepted_rows"], report["rejected_rows"]), (1, 0))

    def test_size_row_and_empty_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            self.write_csv(path, [record(CustomerId="A"), record(CustomerId="B")])
            with self.assertRaisesRegex(pipeline.InputError, "INPUT_SIZE_LIMIT_EXCEEDED"):
                pipeline.load_csv(path, max_bytes=10)
            with self.assertRaisesRegex(pipeline.InputError, "ROW_LIMIT_EXCEEDED"):
                pipeline.load_csv(path, max_rows=1)
            self.write_csv(path, [])
            with self.assertRaisesRegex(pipeline.InputError, "EMPTY_INPUT"):
                pipeline.load_csv(path)

    def test_cli_success_export_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "private-input-name.csv"
            self.write_csv(source, [record(), record(CustomerId="SYN002", EstimatedSalary="0")])
            with contextlib.redirect_stdout(io.StringIO()):
                for name in ("one", "two"):
                    self.assertEqual(pipeline.main(["--input", str(source), "--output-dir", str(root/name), "--data-kind", "synthetic"]), 0)
            for filename in ("features.csv", "quality.json"):
                self.assertEqual((root/"one"/filename).read_bytes(), (root/"two"/filename).read_bytes())
            text = (root/"one"/"features.csv").read_text(encoding="utf-8")
            self.assertNotIn("SYN001", text)
            self.assertNotIn("PRIVATE_SENTINEL", text)
            report = (root/"one"/"quality.json").read_text(encoding="utf-8")
            self.assertNotIn("private-input-name", report)
            self.assertNotIn(str(root), report)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pipeline.main(["--input", str(source), "--output-dir", str(root/"one"), "--data-kind", "synthetic"]), 1)

    def test_failed_output_write_removes_partial_artifacts_and_allows_retry(self):
        for failed_file in ("features.csv", "quality.json"):
            with self.subTest(failed_file=failed_file), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "input.csv", root / "result"
                self.write_csv(source, [record()])
                argv = ["--input", str(source), "--output-dir", str(output),
                        "--data-kind", "synthetic"]

                def fail_csv(writer, rows):
                    writer.writerow(rows[0])
                    raise OSError("PRIVATE_FAILURE_DETAIL")

                def fail_json(path, text, **kwargs):
                    with path.open("w", encoding="utf-8") as stream:
                        stream.write(text[:10])
                    raise OSError("PRIVATE_FAILURE_DETAIL")

                patch = (mock.patch.object(csv.DictWriter, "writerows", fail_csv)
                         if failed_file == "features.csv" else
                         mock.patch.object(Path, "write_text", fail_json))
                diagnostic, stdout = io.StringIO(), io.StringIO()
                with patch, contextlib.redirect_stderr(diagnostic), contextlib.redirect_stdout(stdout):
                    self.assertEqual(pipeline.main(argv), 1)
                self.assertEqual(json.loads(diagnostic.getvalue()), {"status": "IO_FAILED"})
                self.assertEqual(stdout.getvalue(), "")
                self.assertFalse(output.exists())
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(pipeline.main(argv), 0)
                self.assertEqual(json.loads((output / "quality.json").read_text())["accepted_rows"], 1)

    def test_failed_cleanup_preserves_incomplete_output_and_refuses_retry(self):
        for failure in ("unlink", "rmdir", "unrelated_file"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "input.csv", root / "result"
                self.write_csv(source, [record()])
                argv = ["--input", str(source), "--output-dir", str(output),
                        "--data-kind", "synthetic"]

                def fail_write(writer, rows):
                    writer.writerow(rows[0])
                    if failure == "unrelated_file":
                        (output / "keep.txt").write_text("SYNTHETIC_SENTINEL", encoding="utf-8")
                    raise OSError("PRIVATE_WRITE_DETAIL")

                cleanup_patch = (
                    mock.patch.object(Path, failure, side_effect=OSError("PRIVATE_CLEANUP_DETAIL"))
                    if failure != "unrelated_file" else contextlib.nullcontext())
                diagnostic, stdout = io.StringIO(), io.StringIO()
                with mock.patch.object(csv.DictWriter, "writerows", fail_write), cleanup_patch, \
                        contextlib.redirect_stderr(diagnostic), contextlib.redirect_stdout(stdout):
                    self.assertEqual(pipeline.main(argv), 1)
                self.assertEqual(json.loads(diagnostic.getvalue()), {"status": "IO_FAILED"})
                self.assertEqual(stdout.getvalue(), "")
                self.assertTrue(output.is_dir())
                if failure == "unlink":
                    self.assertGreater((output / "features.csv").stat().st_size, 0)
                elif failure == "rmdir":
                    self.assertEqual(list(output.iterdir()), [])
                else:
                    self.assertEqual((output / "keep.txt").read_text(), "SYNTHETIC_SENTINEL")
                    self.assertEqual({p.name for p in output.iterdir()}, {"keep.txt"})

                before = {p.name: p.read_bytes() for p in output.iterdir()}
                diagnostic, stdout = io.StringIO(), io.StringIO()
                with contextlib.redirect_stderr(diagnostic), contextlib.redirect_stdout(stdout):
                    self.assertEqual(pipeline.main(argv), 1)
                self.assertEqual(json.loads(diagnostic.getvalue()),
                                 {"status": "INPUT_REJECTED", "reason": "OUTPUT_ALREADY_EXISTS"})
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, before)

    def test_quarantine_exit_code_and_no_raw_values_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"input.csv"
            self.write_csv(source, [record(), record(CustomerId="SENSITIVE_ID", EstimatedSalary="secret-value")])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pipeline.main(["--input", str(source), "--output-dir", str(root/"result"), "--data-kind", "synthetic"]), 2)
            report = json.loads((root/"result"/"quality.json").read_text(encoding="utf-8"))
            self.assertEqual(report["accepted_rows"], 1)
            self.assertEqual(report["rejected_rows"], 1)
            self.assertNotIn("SENSITIVE_ID", json.dumps(report))
            self.assertNotIn("secret-value", json.dumps(report))

    def test_all_quarantined_cli_exports_schema_and_complete_private_diagnostics(self):
        cases = (
            ([record(CustomerId="SENSITIVE_DUPLICATE"),
              record(CustomerId="SENSITIVE_DUPLICATE", Exited="1")],
             {"CustomerId:DUPLICATE": 2}),
            ([record(CustomerId="SENSITIVE_ID", Age="PRIVATE_INVALID_VALUE",
                     EstimatedSalary="-1")],
             {"Age:NOT_NUMERIC": 1, "EstimatedSalary:NEGATIVE": 1}),
        )
        for records, reasons in cases:
            with self.subTest(reasons=reasons), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, output = root / "input.csv", root / "result"
                self.write_csv(source, records)
                original = source.read_bytes()
                diagnostic, stdout = io.StringIO(), io.StringIO()
                with contextlib.redirect_stderr(diagnostic), contextlib.redirect_stdout(stdout):
                    code = pipeline.main(["--input", str(source), "--output-dir", str(output),
                                          "--data-kind", "synthetic"])
                self.assertEqual(code, 2)
                self.assertEqual(diagnostic.getvalue(), "")
                self.assertEqual(json.loads(stdout.getvalue()),
                                 {"status": "QUARANTINED_ROWS", "accepted_rows": 0,
                                  "rejected_rows": len(records)})
                with (output / "features.csv").open(encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames, list(pipeline.OUTPUT_COLUMNS))
                    self.assertEqual(list(reader), [])
                report = json.loads((output / "quality.json").read_text(encoding="utf-8"))
                self.assertEqual(report["input_rows"], len(records))
                self.assertEqual(report["accepted_rows"], 0)
                self.assertEqual(report["rejected_rows"], len(records))
                self.assertEqual(report["rejection_reasons"], reasons)
                self.assertEqual(report["warnings"], {})
                self.assertEqual(report["split_rows"], {part: 0 for part in ("train", "validation", "test")})
                self.assertEqual(report["split_target_counts"],
                                 {part: {"0": 0, "1": 0} for part in ("train", "validation", "test")})
                self.assertEqual(report["data_kind"], "synthetic")
                self.assertFalse(report["model_trained"])
                self.assertEqual(source.read_bytes(), original)
                exported = stdout.getvalue() + diagnostic.getvalue()
                for path in output.iterdir():
                    exported += path.read_text(encoding="utf-8")
                for private in ("SENSITIVE_DUPLICATE", "SENSITIVE_ID", "PRIVATE_INVALID_VALUE", str(root)):
                    self.assertNotIn(private, exported)

    def test_demo_fixture_declared_synthetic(self):
        fixture = Path(__file__).resolve().parents[1]/"examples"/"synthetic_bank.csv"
        records, _ = pipeline.load_csv(fixture)
        rows, report = pipeline.prepare_records(records, data_kind="synthetic")
        self.assertEqual(report["accepted_rows"], 5)
        self.assertEqual(report["rejected_rows"], 0)
        self.assertFalse(report["learned_preprocessing"])
        self.assertTrue(all(row["Split"] in {"train", "validation", "test"} for row in rows))


if __name__ == "__main__":
    unittest.main()
