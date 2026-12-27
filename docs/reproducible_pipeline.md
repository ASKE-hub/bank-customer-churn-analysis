# Reproducible preparation and quality checks

The original notebook and figures remain unchanged. This addition implements the
quality/feature-preparation step as an executable Python standard-library tool.
It does not rerun the original Excel analysis, reproduce the README's historical
statistics, or train/evaluate a churn model.

## Executed software demonstration

Requires Python 3.10 or newer; no dependency installation is needed.

~~~powershell
python -B -m unittest discover -s tests -v
python -B bank_pipeline.py --input examples/synthetic_bank.csv --output-dir outputs/synthetic-demo --data-kind synthetic
~~~

The output directory must not already exist. Keep it for evidence or select a new
directory for another run; the tool never deletes prior results.

The fixture contains five entirely invented customers and no real bank records.
The CLI emits features.csv and quality.json. A clean accepted input exits 0,
quarantined invalid rows exit 2 with quality output, and invalid schema/input or
I/O errors exit 1. Reasons are fixed codes, never raw row values or local paths.

## Input contract and transformations

CSV is UTF-8 (BOM supported), at most 20 MiB / 50,000 rows. NUL bytes anywhere
in the file, including ignored fields, fail with INVALID_CSV before output
creation; they are never silently stripped or treated as category/identity text.
Headers are
case-insensitive and whitespace-trimmed, but duplicate/ambiguous names fail.
Required columns are CustomerId, CreditScore, Geography, Gender, Age, Tenure,
Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary and Exited.
Extra columns are ignored and never exported. Every row must have exactly the
header field count, including ignored columns; short or long rows fail with
ROW_WIDTH_MISMATCH before any output directory is created. An explicitly empty
field is structurally valid and follows the usual missing-value rules.

- IDs must be nonempty and unique. Every row for a duplicated ID is quarantined
  rather than arbitrarily keeping a potentially conflicting customer.
- Numeric values must be finite and nonnegative. Age and NumOfProducts must be
  positive. The original decimal sign is checked before float underflow can
  hide a negative balance or salary as -0.0; signed zero remains valid.
  Positive balance/salary values that round to zero are quarantined with
  UNDERFLOW, so they cannot be mistaken for genuine zero salary or balance.
  Representable positive subnormal values remain valid.
  Integer fields reject fractions; flags and target must be 0/1.
  Integer validation uses the original decimal text, so float rounding cannot
  hide a fraction or alter a large integer. Integral decimal/scientific forms
  such as 42.0 and 5e0 remain valid; the finite numeric limit still applies.
  These are the explicit software contract, not inferred business validation.
- FRA/French/France, DEU/German/Germany and ESP/Spanish/Spain are standardized.
  Unknown or missing categories get fixed OTHER/MISSING values and warnings.
- Balance_v_Sal uses balance divided by positive salary. Zero salary, numeric
  overflow or a positive ratio rounded to zero produces a missing ratio and an
  explicit unavailable indicator. Ratio underflow emits UNDERFLOW_RESULT;
  genuine zero balance and representable positive subnormal ratios remain
  available. No infinity is exported. No row-derived median or outlier clipping
  is fitted.
- CustomerId and Surname are not exported. Exited and Split are metadata
  columns, explicitly excluded from FEATURE_COLUMNS.

Output contains prepared individual features for the declared public/synthetic
input. It is local and ignored by Git, not an automatic publication surface.
Data classification is caller-declared and is not externally verified by code.
A declaration of public does not grant redistribution rights: independently
verify provenance and permission before using or publishing any dataset.

## Leakage boundaries and limitations

A fixed versioned SHA256 rule assigns each accepted customer to train,
validation or test with nominal 70/15/15 allocation, independently of Exited
and input order. Output order is deterministic. Identity hashes are used only
in memory and are not exported. This is not stratification and does not promise
an exact ratio, label coverage, adequate sample size or temporal validity.

The original data has no verified observation/prediction-time contract in this
repository. For a real predictive task, define the churn horizon and whether
features precede it. Prefer a temporal holdout when the data supports it. Never
mix repeated customers across splits or learn preprocessing from validation/test
records. Handle the explicit missing ratio and categorical vocabulary using
training-only transforms in the future model pipeline.

The five-row demonstration validates software behavior only. No accuracy,
causal, fairness, profitability or employability metric is claimed. The source
workbook is still absent, and the original notebook's historical numbers have
not been independently recomputed.

## Test coverage

Tests exercise zero salary, overflow/nonfinite/negative/invalid numeric values,
duplicate and missing identities, target-independent stable splits, reordered
input, fixed category vocabulary, sensitive-value suppression, BOM/header
ambiguity, row/file limits, byte-reproducible CLI output and overwrite refusal.

## Automated software checks

Public GitHub Actions runs the standard-library synthetic regression suite and the five-row CLI demonstration on relevant pull requests and main. No packages are installed. Permissions are read-only, jobs time out after five minutes, and superseded runs are cancelled. This validates preparation behavior only; it does not train or evaluate a churn model.
