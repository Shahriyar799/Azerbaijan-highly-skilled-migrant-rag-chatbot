# Evaluation

Default tests are offline and use no provider calls. Run `python -m unittest discover -v`. The regression suite covers the observed security false positive, injection, multilingual fixed routing, ASCII Azerbaijani normalization, parser hierarchy and session isolation. `evals/golden_cases.yaml` is the seed human-review queue; expand it with article labels before reporting Recall@k, MRR, nDCG or a statistically meaningful legal pass rate.

The supplied 100-case corpus is converted with `scripts/prepare_qa_dataset.py` and evaluated with `scripts/evaluate_qa.py`. The evaluator writes `evals/evaluation_results.json` with BM25/vector/RRF/reranker/parent/context traces and `evals/evaluation_report.md` with failure classes. Code-only cases are reported as `source_not_active` while the Migration Code remains opt-in.

Do not run live provider or 45-user load evaluations without explicit approval and test credentials.
