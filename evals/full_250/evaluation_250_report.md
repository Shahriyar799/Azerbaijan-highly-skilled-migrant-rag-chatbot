# 250-question multilingual RAG evaluation

- Tests: 250
- Overall accuracy: 89.6%
- Retrieval recall@k: 98.7%
- Before retrieval recall@k: 60.2%
- After retrieval recall@k: 98.7%
- Improvement: +38.5%
- Reranker top-1 accuracy: 90.0%
- Case 5/5 consistency: 48/50

## Accuracy by language

- az: 135/150 (90.0%)
- en: 44/50 (88.0%)
- ru: 45/50 (90.0%)

## Accuracy by style

- ascii_noisy: 45/50 (90.0%)
- formal: 134/150 (89.3%)
- informal: 45/50 (90.0%)

## Failure classes

- reranker_failure: 22
- retrieval_failure: 4
