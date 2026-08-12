"""Convert the supplied 250-question Markdown file to JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_250 import parse_markdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="evals/yuksekixtisasli_miqrant_250_multilingual_tests.jsonl")
    args = parser.parse_args()
    rows = parse_markdown(Path(args.input))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} tests to {output}")


if __name__ == "__main__":
    main()
