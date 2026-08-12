# 250-question multilingual RAG evaluation

- Tests: 30
- Overall accuracy: 46.7%
- Retrieval recall@k: 98.9%
- Reranker top-1 accuracy: 50.0%
- Case 5/5 consistency: 5/6

## Accuracy by language

- az: 9/18 (50.0%)
- en: 2/6 (33.3%)
- ru: 3/6 (50.0%)

## Accuracy by style

- ascii_noisy: 3/6 (50.0%)
- formal: 8/18 (44.4%)
- informal: 3/6 (50.0%)

## Failure classes

- reranker_failure: 15
- retrieval_failure: 1
