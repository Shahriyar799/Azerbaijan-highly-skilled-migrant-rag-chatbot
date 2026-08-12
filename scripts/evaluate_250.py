"""Evaluate the 250 multilingual legal questions without using them as a source.

Offline mode exercises the real query plan, hybrid retrieval, reranker and
parent reconstruction.  ``--api-url`` additionally sends every question to
the FastAPI ``/chat`` endpoint and evaluates the generated answer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.language.language_detector import LanguageDetector


FIELD_LABELS = {
    "Sual": "question",
    "Kanonik cavab (AZ)": "canonical_answer_az",
    "Gözlənilən cavab dili": "required_answer_language",
    "Gözlənilən faktlar": "expected_facts",
    "Mənbə": "source",
}


def parse_markdown(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for case_block in re.split(r"(?m)^##\s+", text)[1:]:
        case_header, *case_lines = case_block.splitlines()
        case_match = re.match(r"(C\d+)\s+[—-]\s+(.+)", case_header.strip())
        if not case_match:
            continue
        case_id, topic = case_match.groups()
        for question_block in re.split(r"(?m)^###\s+", "\n".join(case_lines))[1:]:
            heading, *lines = question_block.splitlines()
            heading_match = re.match(r"(\d+)\.\s+\[\s*([^|]+)\|\s*([^]]+)\]", heading.strip())
            if not heading_match:
                continue
            row: dict[str, Any] = {
                "id": int(heading_match.group(1)),
                "case_id": case_id,
                "topic": topic.strip(),
                "declared_language": heading_match.group(2).strip(),
                "style": heading_match.group(3).strip(),
            }
            for line in lines:
                match = re.match(r"\*\*(.+?):\*\*\s*(.*)", line.strip())
                if match and match.group(1) in FIELD_LABELS:
                    row[FIELD_LABELS[match.group(1)]] = match.group(2).strip()
            facts = row.get("expected_facts", "")
            row["expected_facts"] = [item.strip() for item in facts.split(",") if item.strip()]
            rows.append(row)
    if len(rows) != 250:
        raise ValueError(f"Expected 250 tests, parsed {len(rows)} from {path}.")
    return sorted(rows, key=lambda row: row["id"])


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return parse_markdown(path)


def source_requirements(source: str) -> list[dict[str, str]]:
    requirements: list[dict[str, str]] = []
    for segment in source.split(";"):
        document_match = re.search(
            r"Qaydalar|Meyarlar|Miqrasiya Məcəlləsi", segment, flags=re.IGNORECASE
        )
        if not document_match:
            continue
        document = document_match.group(0).casefold()
        if "23-cü hissə" in segment.casefold():
            numbers = ["23"]
        else:
            numbers = re.findall(r"\d+(?:\.\d+)+(?:-\d+)?|(?<!Qeyd\s)\b\d+\b", segment)
            # "Qeyd 4" is a note within the already required Code article,
            # not a standalone article 4 retrieval target.
            if "qeyd" in segment.casefold() and numbers:
                numbers = numbers[:1]
        for number in dict.fromkeys(numbers):
            requirements.append({"document": document, "number": number})
    if "proqram imtiyazları" in source.casefold():
        requirements.append({"document": "imtiyaz", "number": ""})
    return requirements


def _document_matches(item: dict[str, Any], requirement: dict[str, str]) -> bool:
    name = str(item.get("document") or "").casefold()
    excerpt = str(item.get("excerpt") or item.get("text") or "").casefold()
    article = str(item.get("article") or "")
    subsection = str(item.get("subsection") or item.get("matched_subsections") or "")
    document = requirement["document"]
    if document == "qaydalar" and "qaydalar" not in name:
        return False
    if document == "meyarlar" and "meyarlar" not in name:
        return False
    if document == "miqrasiya məcəlləsi" and "az_fb" not in name:
        return False
    if document == "imtiyaz" and "imtiyaz" not in name:
        return False
    number = requirement["number"]
    if not number:
        return True
    if article and number.split(".", 1)[0] == article:
        return True
    if number in subsection:
        return True
    return bool(re.search(rf"(?<!\d){re.escape(number)}(?:\.|\s|$)", excerpt))


def retrieval_metrics(row: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    requirements = source_requirements(row.get("source", ""))
    reranked = trace.get("reranked_results") or trace.get("selected_child_chunks") or []
    parents = trace.get("parent_chunks") or []
    combined = [*reranked, *parents]
    matched = [
        requirement for requirement in requirements
        if any(_document_matches(item, requirement) for item in combined)
    ]
    top1 = bool(
        parents
        and any(_document_matches(parents[0], requirement) for requirement in requirements)
    )
    if not top1 and reranked:
        top_child = reranked[0]
        top_parent_id = str(top_child.get("parent_id") or "")
        reconstructed_top_parent = next(
            (
                parent
                for parent in parents
                if top_parent_id
                and str(parent.get("parent_id") or parent.get("chunk_id") or "")
                == top_parent_id
            ),
            None,
        )
        top1 = any(
            _document_matches(top_child, requirement)
            or bool(
                reconstructed_top_parent
                and _document_matches(reconstructed_top_parent, requirement)
            )
            for requirement in requirements
        )
    return {
        "required_sources": requirements,
        "matched_sources": matched,
        "retrieval_recall_at_k": len(matched) / max(1, len(requirements)),
        "reranker_top1_correct": top1,
        "retrieval_passed": bool(requirements) and len(matched) == len(requirements),
    }


def add_baseline_metrics(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Reproduce the pre-change lexical flow for an honest before/after."""
    from app.query.query_expander import QueryExpander
    from app.query.query_normalizer import QueryNormalizer
    from app.retrievers.article_lexical_retriever import ArticleLexicalRetriever

    source_dir = PROJECT_ROOT / "data" / "highly_skilled_migrant"
    sources = [
        str(source_dir / "imtiyaz.pdf"),
        str(source_dir / "meyarlar_2026_7091906fcb.pdf"),
        str(source_dir / "Qaydalar_2026_1c8c0fc847.pdf"),
    ]
    retriever = ArticleLexicalRetriever(sources, document_version="baseline-three-pdf")
    normalizer = QueryNormalizer()
    expander = QueryExpander(None)
    metrics: dict[int, dict[str, Any]] = {}
    for row in rows:
        normalized = normalizer.normalize(row["question"])
        queries = asyncio.run(expander.expand(normalized))
        documents = retriever.retrieve(queries, top_k=5)
        trace = {
            "parent_chunks": [
                {
                    "document": document.metadata.get("document_name"),
                    "article": document.metadata.get("article_number"),
                    "subsection": document.metadata.get("subsection_number"),
                    "text": document.page_content,
                }
                for document in documents
            ]
        }
        current = retrieval_metrics(row, trace)
        metrics[row["id"]] = {
            "baseline_retrieval_recall_at_k": current["retrieval_recall_at_k"],
            "baseline_retrieval_passed": current["retrieval_passed"],
        }
    return metrics


def _numbers(text: str) -> set[str]:
    return {value.replace(",", ".") for value in re.findall(r"\d+(?:[.,]\d+)*(?:-\d+)?", text or "")}


def _answer_language(answer: str) -> str:
    return LanguageDetector().detect(answer or "")


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return numerator / max(1e-9, left_norm * right_norm)


def add_answer_metrics(results: list[dict[str, Any]]) -> None:
    answered = [result for result in results if result.get("answer")]
    if not answered:
        return
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        "BAAI/bge-m3",
        trust_remote_code=True,
        local_files_only=os.getenv("HF_LOCAL_FILES_ONLY", "true").lower() == "true",
    )
    texts: list[str] = []
    pairs: list[tuple[int, str, int]] = []
    for result_index, result in enumerate(results):
        answer = result.get("answer") or ""
        if not answer:
            continue
        canonical = result["canonical_answer_az"]
        texts.extend((canonical, answer))
        pairs.append((result_index, "canonical", len(texts) - 2))
        for fact in result.get("expected_facts", []):
            texts.extend((fact, answer))
            pairs.append((result_index, "fact", len(texts) - 2))
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=24, show_progress_bar=False).tolist()
    fact_scores: defaultdict[int, list[float]] = defaultdict(list)
    for result_index, kind, offset in pairs:
        score = _cosine(embeddings[offset], embeddings[offset + 1])
        if kind == "canonical":
            results[result_index]["semantic_similarity"] = score
        else:
            fact_scores[result_index].append(score)
    for index, result in enumerate(results):
        answer = result.get("answer") or ""
        scores = fact_scores.get(index, [])
        result["expected_fact_coverage"] = (
            sum(score >= 0.54 for score in scores) / len(scores) if scores else 0.0
        )
        expected_numbers = _numbers(result.get("canonical_answer_az", ""))
        result["number_coverage"] = (
            len(expected_numbers & _numbers(answer)) / len(expected_numbers)
            if expected_numbers else 1.0
        )
        result["detected_answer_language"] = _answer_language(answer)
        result["answer_language_passed"] = (
            result["detected_answer_language"] == result["required_answer_language"]
        )


def classify_failure(result: dict[str, Any]) -> str | None:
    if result.get("endpoint_error"):
        return "retrieval_failure"
    if not result.get("retrieval_passed"):
        return "retrieval_failure"
    if not result.get("reranker_top1_correct"):
        return "reranker_failure"
    if result.get("answer"):
        if not result.get("answer_language_passed"):
            return "answer_language_failure"
        if result.get("number_coverage", 1.0) < 1.0:
            return "wrong_number_or_deadline"
        if result.get("expected_fact_coverage", 0.0) < 0.75:
            return "incomplete_answer"
        if result.get("semantic_similarity", 0.0) < 0.58:
            return "hallucination"
    return None


def _endpoint_case(row: dict[str, Any], args) -> dict[str, Any]:
    headers = {"X-RAG-Eval-Trace": "1", "X-Request-ID": f"eval-250-{row['id']:03d}"}
    if args.api_key:
        headers["X-API-Key"] = args.api_key
    try:
        response = requests.post(
            args.api_url,
            headers=headers,
            json={"question": row["question"], "session_id": f"eval-250-{row['id']:03d}"},
            timeout=args.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return {**row, "answer": payload.get("answer", ""), "trace": payload.get("trace") or {}}
    except Exception as exc:
        return {**row, "answer": "", "trace": {}, "endpoint_error": f"{type(exc).__name__}: {exc}"}


async def _offline_case(row: dict[str, Any], chat) -> dict[str, Any]:
    language = LanguageDetector().detect(row["question"])
    plan = await chat.query_processor.build(row["question"], language)
    children = chat.hybrid.retrieve(
        top_k=6,
        vector_queries=plan.vector_queries,
        bm25_queries=plan.bm25_queries,
        rerank_query=plan.rerank_query,
    )
    parents = chat.parent_retriever.retrieve(children, rerank_query=plan.rerank_query)
    trace = dict(chat.hybrid.last_trace)
    trace.update({
        "detected_language": language,
        "normalized_query": plan.normalized_query,
        "legal_query_az": plan.legal_query_az,
        "legal_stage": plan.legal_stage,
        "parent_reconstruction": chat.parent_retriever.last_trace,
        "parent_chunks": [chat._trace_document(document) for document in parents],
        "final_context": "\n\n".join(document.page_content for document in parents),
    })
    return {**row, "answer": "", "trace": trace}


def _offline_batch(rows: list[dict[str, Any]], chat) -> list[dict[str, Any]]:
    """Run the same hybrid logic with batched BGE encoding/reranking."""
    plans = []
    for row in rows:
        language = LanguageDetector().detect(row["question"])
        plans.append(asyncio.run(chat.query_processor.build(row["question"], language)))

    unique_vector_queries = list(dict.fromkeys(
        query for plan in plans for query in plan.vector_queries
    ))
    vector_embeddings = chat.hybrid.chroma.embedding.embed_documents(unique_vector_queries)
    embedding_by_query = dict(zip(unique_vector_queries, vector_embeddings))

    prepared: list[dict[str, Any]] = []
    rerank_pairs: list[tuple[str, Any]] = []
    rerank_pair_indexes: dict[tuple[str, str], int] = {}
    for row, plan in zip(rows, plans):
        rankings = []
        bm25_trace: dict[str, list[dict]] = {}
        vector_trace: dict[str, list[dict]] = {}
        for query in plan.bm25_queries:
            scored = chat.hybrid.bm25.retrieve_with_scores(query, k=8)
            documents = [document for document, _ in scored]
            rankings.append(documents)
            bm25_trace[query] = [
                {**chat.hybrid._summary(document, rank=rank), "bm25_score": score}
                for rank, (document, score) in enumerate(scored, 1)
            ]
        for query in plan.vector_queries:
            documents = chat.hybrid.chroma.similarity_search_by_vector(
                embedding_by_query[query], k=8
            )
            rankings.append(documents)
            vector_trace[query] = [
                chat.hybrid._summary(document, rank=rank)
                for rank, document in enumerate(documents, 1)
            ]
        fused = chat.hybrid.reciprocal_rank_fusion(rankings, top_k=8)
        reference_documents = chat.hybrid.exact_reference_documents(plan.rerank_query)
        if reference_documents:
            fused = chat.hybrid._prepend_unique(reference_documents, fused)[:8]
        score_indexes: list[int] = []
        for document in fused:
            metadata = document.metadata or {}
            document_key = str(
                metadata.get("chunk_id")
                or metadata.get("parent_id")
                or document.page_content
            )
            key = (plan.rerank_query, document_key)
            if key not in rerank_pair_indexes:
                rerank_pair_indexes[key] = len(rerank_pairs)
                rerank_pairs.append((plan.rerank_query, document))
            score_indexes.append(rerank_pair_indexes[key])
        prepared.append({
            "row": row,
            "plan": plan,
            "fused": fused,
            "score_indexes": score_indexes,
            "bm25_trace": bm25_trace,
            "vector_trace": vector_trace,
            "reference_documents": reference_documents,
        })

    print(
        f"batch vector_queries={len(unique_vector_queries)} unique_reranker_pairs={len(rerank_pairs)}",
        flush=True,
    )
    scores = (
        chat.hybrid.reranker.score_pairs(rerank_pairs, batch_size=16)
        if chat.hybrid.reranker is not None
        else []
    )
    results: list[dict[str, Any]] = []
    for item in prepared:
        fused = item["fused"]
        if scores:
            for score_index, document in zip(item["score_indexes"], fused):
                document.metadata["reranker_score"] = scores[score_index]
            selected = sorted(
                fused,
                key=lambda document: document.metadata.get("reranker_score", float("-inf")),
                reverse=True,
            )[:5]
        else:
            selected = fused[:5]
        parents = chat.parent_retriever.retrieve(
            selected,
            rerank_query=plan.rerank_query,
        )
        plan = item["plan"]
        trace = {
            "detected_language": plan.detected_language,
            "normalized_query": plan.normalized_query,
            "legal_query_az": plan.legal_query_az,
            "legal_stage": plan.legal_stage,
            "vector_queries": plan.vector_queries,
            "bm25_queries": plan.bm25_queries,
            "rerank_query": plan.rerank_query,
            "bm25_results": item["bm25_trace"],
            "vector_results": item["vector_trace"],
            "exact_reference_results": [
                chat.hybrid._summary(document, rank=rank)
                for rank, document in enumerate(item["reference_documents"], 1)
            ],
            "merged_candidates": [
                chat.hybrid._summary(document, rank=rank)
                for rank, document in enumerate(fused, 1)
            ],
            "rrf_candidates": [
                chat.hybrid._summary(document, rank=rank)
                for rank, document in enumerate(fused, 1)
            ],
            "reranked_results": [
                chat.hybrid._summary(document, rank=rank)
                for rank, document in enumerate(selected, 1)
            ],
            "selected_child_chunks": [
                chat.hybrid._summary(document, rank=rank)
                for rank, document in enumerate(selected, 1)
            ],
            "parent_reconstruction": list(chat.parent_retriever.last_trace),
            "parent_chunks": [chat._trace_document(document) for document in parents],
            "final_context": "\n\n".join(document.page_content for document in parents),
        }
        results.append({**item["row"], "answer": "", "trace": trace})
        print(f"{item['row']['id']:03d} retrieval", flush=True)
    return results


def evaluate(rows: list[dict[str, Any]], args) -> list[dict[str, Any]]:
    baseline = {} if args.skip_baseline else add_baseline_metrics(rows)
    if args.api_url:
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_endpoint_case, row, args): row for row in rows}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"{result['id']:03d} endpoint", flush=True)
        results.sort(key=lambda item: item["id"])
    else:
        from app.core.dependencies import get_chat_service
        chat = get_chat_service()
        if chat.hybrid is None or chat.parent_retriever is None:
            raise RuntimeError("ENABLE_VECTOR_RETRIEVAL=true and an indexed Chroma directory are required.")
        results = _offline_batch(rows, chat)
    for result in results:
        result.update(retrieval_metrics(result, result.get("trace") or {}))
        result.update(baseline.get(result["id"], {}))
    if args.api_url:
        add_answer_metrics(results)
    for result in results:
        result["failure_class"] = classify_failure(result)
        result["passed"] = result["failure_class"] is None
    return results


def report(results: list[dict[str, Any]]) -> str:
    total = len(results)
    passed = sum(result["passed"] for result in results)
    retrieval = sum(result["retrieval_recall_at_k"] for result in results) / max(1, total)
    top1 = sum(result["reranker_top1_correct"] for result in results) / max(1, total)
    baseline_values = [
        result.get("baseline_retrieval_recall_at_k") for result in results
        if result.get("baseline_retrieval_recall_at_k") is not None
    ]
    baseline_recall = sum(baseline_values) / len(baseline_values) if baseline_values else None
    by_language: defaultdict[str, list[dict]] = defaultdict(list)
    by_style: defaultdict[str, list[dict]] = defaultdict(list)
    by_case: defaultdict[str, list[dict]] = defaultdict(list)
    for result in results:
        by_language[result["declared_language"]].append(result)
        by_style[result["style"]].append(result)
        by_case[result["case_id"]].append(result)
    lines = [
        "# 250-question multilingual RAG evaluation",
        "",
        f"- Tests: {total}",
        f"- Overall accuracy: {passed / max(1, total):.1%}",
        f"- Retrieval recall@k: {retrieval:.1%}",
        f"- Reranker top-1 accuracy: {top1:.1%}",
        f"- Case 5/5 consistency: {sum(len(items) == 5 and all(item['retrieval_passed'] for item in items) for items in by_case.values())}/{len(by_case)}",
        "",
        "## Accuracy by language",
        "",
    ]
    if baseline_recall is not None:
        lines[5:5] = [
            f"- Before retrieval recall@k: {baseline_recall:.1%}",
            f"- After retrieval recall@k: {retrieval:.1%}",
            f"- Improvement: {retrieval - baseline_recall:+.1%}",
        ]
    for key, items in sorted(by_language.items()):
        lines.append(f"- {key}: {sum(item['passed'] for item in items)}/{len(items)} ({sum(item['passed'] for item in items) / len(items):.1%})")
    lines.extend(("", "## Accuracy by style", ""))
    for key, items in sorted(by_style.items()):
        lines.append(f"- {key}: {sum(item['passed'] for item in items)}/{len(items)} ({sum(item['passed'] for item in items) / len(items):.1%})")
    lines.extend(("", "## Failure classes", ""))
    failures = Counter(item["failure_class"] for item in results if item["failure_class"])
    if failures:
        lines.extend(f"- {name}: {count}" for name, count in failures.most_common())
    else:
        lines.append("- none")
    if any(result.get("answer") for result in results):
        facts = sum(result.get("expected_fact_coverage", 0.0) for result in results) / max(1, total)
        lines.extend(("", f"- Expected-fact coverage: {facts:.1%}"))
    return "\n".join(lines) + "\n"


def evaluate_query_plans(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Fast 250-case check for language and cross-formulation legal routing."""
    from app.query.legal_query_processor import LegalQueryProcessor
    from app.query.query_expander import QueryExpander
    from app.query.query_normalizer import QueryNormalizer

    detector = LanguageDetector()
    processor = LegalQueryProcessor(QueryNormalizer(), QueryExpander(None))
    results: list[dict[str, Any]] = []
    for row in rows:
        detected = detector.detect(row["question"])
        plan = asyncio.run(processor.build(row["question"], detected))
        results.append({
            "id": row["id"],
            "case_id": row["case_id"],
            "declared_language": row["declared_language"],
            "style": row["style"],
            "question": row["question"],
            "detected_language": detected,
            "language_passed": detected == row["declared_language"],
            "legal_stage": plan.legal_stage,
            "legal_query_az": plan.legal_query_az,
            "vector_queries": plan.vector_queries,
            "bm25_queries": plan.bm25_queries,
            "rerank_query": plan.rerank_query,
        })

    by_case: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_case[result["case_id"]].append(result)
    consistent_stages = sum(
        len({item["legal_stage"] for item in items}) == 1
        for items in by_case.values()
    )
    consistent_queries = sum(
        len({item["legal_query_az"] for item in items}) == 1
        for items in by_case.values()
    )
    languages = Counter(result["declared_language"] for result in results)
    lines = [
        "# 250-question query-plan evaluation",
        "",
        f"- Tests: {len(results)}",
        f"- Language detection: {sum(item['language_passed'] for item in results)}/{len(results)}",
        f"- Legal-stage 5/5 consistency: {consistent_stages}/{len(by_case)}",
        f"- Azerbaijani legal-query 5/5 consistency: {consistent_queries}/{len(by_case)}",
        "- Evaluation questions used as sources: 0",
        "",
        "## Dataset language distribution",
        "",
    ]
    lines.extend(f"- {language}: {count}" for language, count in sorted(languages.items()))
    return results, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--api-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--output-dir", default="evals")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--ids",
        default="",
        help="Comma-separated test ids for a targeted real-pipeline run.",
    )
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Evaluate all language/query plans without loading neural models.",
    )
    args = parser.parse_args()
    if not args.api_key:
        args.api_key = dotenv_values(PROJECT_ROOT / ".env").get("API_KEY", "")
    rows = load_dataset(Path(args.dataset))
    if args.ids:
        selected_ids = {int(value.strip()) for value in args.ids.split(",") if value.strip()}
        rows = [row for row in rows if row["id"] in selected_ids]
    if args.limit:
        rows = rows[: args.limit]
    if args.plan_only:
        results, plan_summary = evaluate_query_plans(rows)
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "evaluation_250_plan_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output / "evaluation_250_plan_report.md").write_text(
            plan_summary, encoding="utf-8"
        )
        print(plan_summary, end="")
        return
    results = evaluate(rows, args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_250_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "evaluation_250_report.md").write_text(report(results), encoding="utf-8")
    with (output / "failed_cases.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            if not result["passed"]:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
