"""Merge targeted reruns into a complete 250-case evaluation report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_250 import report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--updates", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    base_rows = json.loads(Path(args.base).read_text(encoding="utf-8"))
    rows_by_id = {row["id"]: row for row in base_rows}
    for update_path in args.updates:
        update_rows = json.loads(Path(update_path).read_text(encoding="utf-8"))
        for row in update_rows:
            previous = rows_by_id.get(row["id"], {})
            for key in (
                "baseline_retrieval_recall_at_k",
                "baseline_retrieval_passed",
            ):
                if key in previous and key not in row:
                    row[key] = previous[key]
            rows_by_id[row["id"]] = row

    results = [rows_by_id[test_id] for test_id in sorted(rows_by_id)]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_250_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "evaluation_250_report.md").write_text(
        report(results), encoding="utf-8"
    )
    with (output / "failed_cases.jsonl").open("w", encoding="utf-8") as handle:
        for row in results:
            if not row["passed"]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
