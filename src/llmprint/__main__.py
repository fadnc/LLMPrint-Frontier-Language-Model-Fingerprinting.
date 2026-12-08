"""Command-line tools for the LLMPrint project."""

import argparse
import csv
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an LLMPrint training CSV.")
    parser.add_argument(
        "dataset", nargs="?", type=Path,
        default=Path("data/raw/train.csv"),
        help="training CSV path (default: data/raw/train.csv)",
    )
    args = parser.parse_args()

    try:
        with args.dataset.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            required = {"id", "prompt_id", "text", "model"}
            missing = required.difference(rows.fieldnames or ())
            if missing:
                parser.error(f"{args.dataset}: missing columns {', '.join(sorted(missing))}")
            model_counts: Counter[str] = Counter()
            prompt_ids: set[str] = set()
            for row in rows:
                if None in row or any(row[column] is None for column in required):
                    parser.error(f"{args.dataset}: malformed row at line {rows.line_num}")
                if not row["model"] or not row["prompt_id"]:
                    parser.error(f"{args.dataset}: missing model or prompt ID at line {rows.line_num}")
                model_counts[row["model"]] += 1
                prompt_ids.add(row["prompt_id"])
    except (OSError, UnicodeError, csv.Error) as error:
        parser.error(f"{args.dataset}: {error}")

    print(f"{sum(model_counts.values()):,} responses across "
          f"{len(prompt_ids):,} prompts and {len(model_counts):,} models")
    for model, count in sorted(model_counts.items()):
        print(f"{model}\t{count:,}")


if __name__ == "__main__":
    main()
