# Bank churn project instructions

Continue this existing portfolio. Preserve BankChurn.ipynb, original figures, visibility and license. Do not invent results or claim EDA is a validated model.

- Use public or explicitly synthetic inputs only. Never commit customer/company records, credentials, cached private outputs or personal local paths. Raw data and generated outputs stay ignored.
- The included five-row fixture is synthetic software-test input, not a representative customer dataset.
- bank_pipeline.py is a stateless preparation/quality tool, not a model. Exited is the target and CustomerId/Surname are excluded from features. Do not use target information to choose split membership.
- Learn imputation, encoding, scaling and feature selection only from training data after a justified train/validation/test design. State prediction timing, target horizon and source provenance before predictive claims.
- Preserve rejection/unknown-category diagnostics and finite-value guarantees. Never silently divide by zero, drop ambiguous duplicate IDs or overwrite a previous output directory.
- Run python -B -m unittest discover -s tests -v and the synthetic CLI example for changes to the pipeline. Check data classification, actual outcomes and sensitive-file exclusions before a meaningful commit.
- Use isolated branches, verified non-sensitive pushes and pull requests for major/risky changes under the current task authorization. Do not auto-merge unrelated work.
- Use existing standard-library tools and bounded samples. No paid services, purchases, standing training or resource-heavy experiments without a scoped task.
