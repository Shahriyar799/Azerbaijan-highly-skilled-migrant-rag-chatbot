"""Evaluate the supplied 100-question programme QA set.

The evaluator is intentionally deterministic: it records retrieval evidence and
uses lexical/numeric coverage checks rather than treating an LLM judge as legal
authority.  With ``--api-url`` it also exercises the real FastAPI endpoint.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.dependencies import _legal_source_paths
from app.language.language_detector import LanguageDetector
from app.query.query_expander import QueryExpander
from app.query.query_normalizer import QueryNormalizer
from app.query.legal_query_processor import LegalQueryProcessor
from app.retrievers.article_lexical_retriever import ArticleLexicalRetriever


STOPWORDS = {
    "bu", "və", "ya", "ilə", "üçün", "olan", "olaraq", "edilir", "edə",
    "bilər", "bilərlər", "nə", "necə", "hansı", "mən", "siz", "şəxs", "şəxsin",
    "proqram", "məsələ", "barədə", "haqqında", "etmək", "etməli", "olur", "olması",
    "edilməsi", "zamanı", "sonra", "daha", "olan", "var", "mi", "mı", "mu", "mü",
}


def parse_markdown(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^###\s+", text)[1:]
    rows: list[dict[str, Any]] = []
    for index, block in enumerate(blocks, 1):
        lines = block.splitlines()
        question = lines[0].strip()
        answer_lines: list[str] = []
        source = ""
        mode = None
        for line in lines[1:]:
            label = line.casefold()
            if line.startswith("**") and "cavab" in label:
                mode = "answer"
                answer_lines.append(line.split(":", 1)[1].replace("**", "").strip())
            elif line.startswith("**") and "nb" in label:
                mode = "source"
                source = line.split(":", 1)[1].replace("**", "").strip()
            elif mode == "answer" and line.strip():
                answer_lines.append(line.strip())
        rows.append({
            "id": index,
            "question": re.sub(r"^\d+\.\s*", "", question),
            "ideal_answer": re.sub(r"\s+", " ", " ".join(answer_lines)).strip(),
            "source": source,
        })
    if len(rows) != 100:
        raise ValueError(f"Expected 100 QA cases, parsed {len(rows)} from {path}.")
    return rows


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load the regression corpus without treating its answers as RAG sources."""
    if path.suffix.casefold() == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) != 100:
            raise ValueError(f"Expected 100 QA cases, parsed {len(rows)} from {path}.")
        required = {"id", "question", "ideal_answer", "source"}
        for index, row in enumerate(rows, 1):
            missing = required - row.keys()
            if missing:
                raise ValueError(
                    f"Regression row {index} is missing: {', '.join(sorted(missing))}."
                )
        return rows
    return parse_markdown(path)


def tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[\wƏəÖöÜüĞğÇçŞşİı-]{4,}", text.casefold())
        if token not in STOPWORDS
    }


def facts(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)*(?:-\d+)?", text))


def compare(ideal: str, answer: str) -> dict[str, Any]:
    expected_tokens = tokens(ideal)
    actual_tokens = tokens(answer)
    expected_facts = facts(ideal)
    actual_facts = facts(answer)
    token_recall = len(expected_tokens & actual_tokens) / max(1, len(expected_tokens))
    fact_recall = (
        len(expected_facts & actual_facts) / len(expected_facts)
        if expected_facts else 1.0
    )
    missing_facts = sorted(expected_facts - actual_facts)
    # Facts are safety-critical; a fluent answer with missing dates, scores or
    # thresholds is not marked as a pass.
    passed = bool(answer.strip()) and token_recall >= 0.35 and fact_recall >= 0.8
    return {
        "token_recall": round(token_recall, 3),
        "fact_recall": round(fact_recall, 3),
        "missing_facts": missing_facts,
        "passed": passed,
    }


def classify_failure(row: dict[str, Any], result: dict[str, Any]) -> str | None:
    if result.get("status_code") != 200:
        return "endpoint_error"
    trace = result.get("trace") or {}
    code_only = "Miqrasiya Məcəlləsi" in row["source"] and not any(
        term in row["source"] for term in ("Qaydalar", "Meyarlar", "imtiyaz")
    )
    if code_only and not any(
        item.get("document") == "AZ_fb337d21f2.pdf"
        for item in trace.get("parent_chunks", [])
    ):
        return "source_not_active"
    comparison = result.get("comparison", {})
    if comparison.get("missing_facts"):
        return "numeric_or_date_fact_missing"
    if trace.get("failure_class"):
        return trace["failure_class"]
    if not comparison.get("passed"):
        return "semantic_coverage_low"
    return None


def evaluate(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = load_dataset(Path(args.dataset))
    if args.limit:
        rows = rows[: args.limit]
    api_key = dotenv_values(".env").get("API_KEY", "")
    session = requests.Session()
    results: list[dict[str, Any]] = []
    for row in rows:
        started = time.perf_counter()
        record: dict[str, Any] = {**row, "status_code": None, "answer": "", "trace": None}
        if args.api_url:
            try:
                response = session.post(
                    args.api_url,
                    headers={"X-API-Key": api_key, "X-RAG-Eval-Trace": "1"},
                    json={"question": row["question"], "session_id": f"eval-{row['id']:03d}"},
                    timeout=args.timeout,
                )
                record["status_code"] = response.status_code
                payload = response.json()
                record["answer"] = payload.get("answer") or ""
                record["trace"] = payload.get("trace")
                record["sources"] = payload.get("sources", [])
            except Exception as exc:  # noqa: BLE001 - persisted as evaluation failure
                record["error"] = type(exc).__name__
        else:
            # Offline retrieval mode is fast and reproducible for recall work.
            retriever = args._retriever
            language = args._language_detector.detect(row["question"])
            plan = asyncio.run(args._query_processor.build(row["question"], language))
            queries = plan.bm25_queries
            parents = retriever.retrieve(queries, top_k=5)
            record.update({
                "status_code": 200,
                # Evaluation questions and ideal answers are not an answer
                # source. Offline mode measures retrieval only; generated
                # answers must be exercised through --api-url.
                "answer": "",
                "retrieval_only": True,
                "trace": {
                    "detected_language": language,
                    "normalized_query": plan.normalized_query,
                    "legal_query_az": plan.legal_query_az,
                    "legal_stage": plan.legal_stage,
                    "queries": queries,
                    "parent_chunks": [
                        {"document": d.metadata.get("document_name"), "page": d.metadata.get("page_number"), "text": d.page_content}
                        for d in parents
                    ],
                    "final_context": "\n\n--- PARENT CHUNK ---\n\n".join(d.page_content for d in parents),
                },
            })
        record["comparison"] = (
            {"token_recall": 0.0, "fact_recall": 0.0, "missing_facts": [], "passed": bool((record.get("trace") or {}).get("parent_chunks"))}
            if record.get("retrieval_only")
            else compare(row["ideal_answer"], record["answer"])
        )
        record["failure_class"] = classify_failure(row, record)
        record["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        results.append(record)
        overall_pass = record["comparison"]["passed"] and not record.get("failure_class")
        print(f"{row['id']:03d} {overall_pass} {record.get('failure_class') or 'ok'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--api-url", default="")
    parser.add_argument("--output-dir", default="evals")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not args.api_url:
        sources = _legal_source_paths()
        args._retriever = ArticleLexicalRetriever(sources, document_version="evaluation")
        args._language_detector = LanguageDetector()
        args._query_processor = LegalQueryProcessor(
            QueryNormalizer(),
            QueryExpander(None),
        )
    results = evaluate(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = sum(bool(item["comparison"]["passed"] and not item.get("failure_class")) for item in results)
    failures: dict[str, int] = {}
    for item in results:
        if item.get("failure_class"):
            failures[item["failure_class"]] = failures.get(item["failure_class"], 0) + 1
    report = [
        "# Highly Skilled Migrant QA evaluation",
        "",
        f"Cases evaluated: {len(results)}",
        f"Passes: {passed}",
        f"Pass rate: {passed / max(1, len(results)):.1%}",
        "",
        "## Failure classes",
        "",
    ]
    report.extend(f"- `{name}`: {count}" for name, count in sorted(failures.items()))
    report.extend(["", "Detailed retrieval traces are stored in `evaluation_results.json`."])
    (output_dir / "evaluation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
