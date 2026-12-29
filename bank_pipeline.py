"""Bounded, stateless preparation for the existing bank churn analysis.

No model is trained. Identifiers are used only in memory for duplicate checks and
target-independent split assignment; they never enter the exported features.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
from itertools import islice
import json
import math
from pathlib import Path
import sys

VERSION = "1.0"
SPLIT_SEED = "aske-bank-v1"
NUMERIC_COLUMNS = (
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
)
REQUIRED_COLUMNS = ("CustomerId", "Geography", "Gender", *NUMERIC_COLUMNS, "Exited")
FEATURE_COLUMNS = (
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
    "Balance_v_Sal", "Balance_v_Sal_Unavailable",
)
OUTPUT_COLUMNS = (*FEATURE_COLUMNS, "Split", "Exited")
INTEGER_COLUMNS = {"CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard", "IsActiveMember", "Exited"}
BINARY_COLUMNS = {"HasCrCard", "IsActiveMember", "Exited"}
COUNTRIES = {
    "france": "France", "fra": "France", "french": "France",
    "germany": "Germany", "deu": "Germany", "german": "Germany",
    "spain": "Spain", "esp": "Spain", "spanish": "Spain",
}
MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 50_000


class InputError(ValueError):
    """Fixed diagnostic code; no input values or paths are included."""


def _text(value):
    return "" if value is None else str(value).strip()


def split_for_customer(customer_id):
    """Stable 70/15/15 allocation independent of targets and row order."""
    digest = hashlib.sha256((SPLIT_SEED + "\0" + customer_id).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10_000
    return "train" if bucket < 7000 else "validation" if bucket < 8500 else "test"


def _numeric(value, column):
    raw = _text(value)
    if not raw:
        return None, column + ":MISSING"
    try:
        number = float(raw)
    except (ValueError, OverflowError):
        return None, column + ":NOT_NUMERIC"
    if not math.isfinite(number):
        return None, column + ":NONFINITE"
    # Check the original decimal sign: float underflow can turn a negative
    # balance or salary into -0.0, which compares equal to zero.
    try:
        exact = Decimal(raw)
    except InvalidOperation:
        return None, column + ":NOT_NUMERIC"
    if exact < 0:
        return None, column + ":NEGATIVE"
    if column in INTEGER_COLUMNS:
        # Validate before float rounding can hide a fraction or change an
        # integer beyond the float precision limit.
        if exact != exact.to_integral_value():
            return None, column + ":NOT_INTEGER"
        number = int(exact)
    elif exact > 0 and number == 0:
        # Preserve the distinction between genuine zero and a positive amount
        # too small for the exported float representation.
        return None, column + ":UNDERFLOW"
    if column in BINARY_COLUMNS and number not in (0, 1):
        return None, column + ":NOT_BINARY"
    if column in {"Age", "NumOfProducts"} and number == 0:
        return None, column + ":NOT_POSITIVE"
    return number, None


def prepare_records(records, *, data_kind):
    """Validate/quarantine records, normalize categories and compute safe features.

    No medians, encoders or other learned transforms are fitted. The explicit
    target column is metadata, not a member of FEATURE_COLUMNS.
    """
    if data_kind not in {"synthetic", "public"}:
        raise InputError("DATA_KIND_REQUIRED")
    records = list(islice(records, MAX_ROWS + 1))
    if len(records) > MAX_ROWS:
        raise InputError("ROW_LIMIT_EXCEEDED")
    ids = Counter(_text(row.get("CustomerId")) for row in records)
    reasons = Counter()
    warnings = Counter()
    prepared = []
    for row in records:
        customer_id = _text(row.get("CustomerId"))
        errors = []
        if not customer_id:
            errors.append("CustomerId:MISSING")
        elif ids[customer_id] != 1:
            errors.append("CustomerId:DUPLICATE")
        feature = {}
        for column in (*NUMERIC_COLUMNS, "Exited"):
            number, error = _numeric(row.get(column), column)
            if error:
                errors.append(error)
            feature[column] = number
        if errors:
            reasons.update(errors)
            continue

        geography = _text(row.get("Geography")).casefold()
        feature["Geography"] = COUNTRIES.get(geography, "OTHER" if geography else "MISSING")
        if feature["Geography"] in {"OTHER", "MISSING"}:
            warnings["Geography:" + feature["Geography"]] += 1
        gender = _text(row.get("Gender")).casefold()
        feature["Gender"] = {"female": "Female", "male": "Male"}.get(gender, "OTHER" if gender else "MISSING")
        if feature["Gender"] in {"OTHER", "MISSING"}:
            warnings["Gender:" + feature["Gender"]] += 1

        balance, salary = feature["Balance"], feature["EstimatedSalary"]
        ratio = balance / salary if salary > 0 else None
        if ratio is not None and not math.isfinite(ratio):
            ratio = None
            warnings["Balance_v_Sal:NONFINITE_RESULT"] += 1
        elif ratio == 0 and balance > 0:
            # Positive operands can produce a false zero after float division.
            ratio = None
            warnings["Balance_v_Sal:UNDERFLOW_RESULT"] += 1
        feature["Balance_v_Sal"] = ratio
        feature["Balance_v_Sal_Unavailable"] = int(ratio is None)
        if salary == 0:
            warnings["Balance_v_Sal:ZERO_SALARY"] += 1
        feature["Split"] = split_for_customer(customer_id)
        # This internal key is discarded before output; input row order is irrelevant.
        prepared.append((hashlib.sha256(customer_id.encode("utf-8")).hexdigest(), feature))
    prepared.sort(key=lambda pair: pair[0])
    output = [feature for _, feature in prepared]
    report = {
        "pipeline_version": VERSION,
        "data_kind": data_kind,
        "classification_verified_externally": False,
        "input_rows": len(records),
        "accepted_rows": len(output),
        "rejected_rows": len(records) - len(output),
        "rejection_reasons": dict(sorted(reasons.items())),
        "warnings": dict(sorted(warnings.items())),
        "feature_columns": list(FEATURE_COLUMNS),
        "excluded_from_features": ["CustomerId", "Surname", "Exited", "Split"],
        "target_column": "Exited",
        "split_policy": "sha256 identity allocation; fixed versioned seed; 70/15/15; not stratified",
        "split_seed": SPLIT_SEED,
        "split_rows": {part: sum(row["Split"] == part for row in output) for part in ("train", "validation", "test")},
        "split_target_counts": {
            part: {str(label): sum(row["Split"] == part and row["Exited"] == label for row in output) for label in (0, 1)}
            for part in ("train", "validation", "test")
        },
        "learned_preprocessing": False,
        "model_trained": False,
        "result": "ACCEPTED" if len(output) == len(records) and output else "QUARANTINED_ROWS",
    }
    return output, report


def load_csv(path, *, max_bytes=MAX_BYTES, max_rows=MAX_ROWS):
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise InputError("INPUT_SIZE_LIMIT_EXCEEDED")
    # NUL bytes indicate malformed text, including in ignored fields. Reject
    # before parsing can silently treat them as valid identity/category text.
    if b"\x00" in raw:
        raise InputError("INVALID_CSV")
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        headers = reader.fieldnames or []
        canonical = {column.casefold(): column for column in REQUIRED_COLUMNS}
        seen = set()
        mapping = {}
        for header in headers:
            folded = header.strip().casefold()
            if not folded or folded in seen:
                raise InputError("AMBIGUOUS_HEADERS")
            seen.add(folded)
            mapping[header] = canonical.get(folded)
        if not set(canonical).issubset(seen):
            raise InputError("MISSING_REQUIRED_COLUMNS")
        records = []
        for row in reader:
            if len(records) >= max_rows:
                raise InputError("ROW_LIMIT_EXCEEDED")
            if None in row or any(value is None for value in row.values()):
                raise InputError("ROW_WIDTH_MISMATCH")
            records.append({mapping[key]: value for key, value in row.items() if mapping[key] is not None})
    except (UnicodeError, csv.Error):
        raise InputError("INVALID_CSV") from None
    if not records:
        raise InputError("EMPTY_INPUT")
    return records, hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-kind", choices=("synthetic", "public"), required=True)
    args = parser.parse_args(argv)
    try:
        if args.output_dir.exists():
            raise InputError("OUTPUT_ALREADY_EXISTS")
        records, fingerprint = load_csv(args.input)
        features, report = prepare_records(records, data_kind=args.data_kind)
        report["source_sha256"] = fingerprint
        args.output_dir.mkdir(parents=True, exist_ok=False)
        try:
            with (args.output_dir / "features.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
                writer.writeheader()
                writer.writerows(features)
            (args.output_dir / "quality.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        except OSError:
            # Only remove artifacts from the directory this invocation created.
            # Never recurse or clean up a pre-existing output directory.
            for filename in ("features.csv", "quality.json"):
                try:
                    (args.output_dir / filename).unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                args.output_dir.rmdir()
            except OSError:
                pass
            raise
    except InputError as error:
        print(json.dumps({"status": "INPUT_REJECTED", "reason": str(error)}), file=sys.stderr)
        return 1
    except OSError:
        print(json.dumps({"status": "IO_FAILED"}), file=sys.stderr)
        return 1
    print(json.dumps({"status": report["result"], "accepted_rows": report["accepted_rows"], "rejected_rows": report["rejected_rows"]}))
    return 0 if report["rejected_rows"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
