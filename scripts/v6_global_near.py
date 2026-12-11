"""Run a bounded global near-duplicate audit over exact representatives."""

import json
import zlib
from collections import Counter

import duckdb

from llmprint.v6.sources import REPORT, ROOT, normalized


def anchors(words):
    """Keep bottom independent signatures from four-word shingles."""
    buckets = [2**32] * 4
    for index in range(len(words) - 3):
        value = zlib.crc32(" ".join(words[index : index + 4]).encode())
        band = value >> 30
        buckets[band] = min(buckets[band], value)
    return [value for value in buckets if value < 2**32]


def run():
    db = duckdb.connect(str(ROOT / "screened/audit.duckdb"), read_only=True)
    db.execute("SET memory_limit='400MB'; SET threads=1")
    retained = dict(
        db.execute(
            "SELECT normalized_text_sha256, eligibility_status FROM decisions WHERE eligibility_status <> 'quarantine'"
        ).fetchall()
    )
    query = db.execute("""
        SELECT text, model, dataset_id, normalized_text_sha256
        FROM ordered WHERE rank=1
    """)
    representatives = []
    index = {}
    counts = Counter()
    outcomes = []
    while page := query.fetchmany(1024):
        for text, label, source, key in page:
            state = retained.get(key, "quarantine")
            words = normalized(text).split()
            signatures = anchors(words)
            current = len(representatives)
            votes = Counter()
            for signature in signatures:
                for candidate in index.get(signature, ()) or ():
                    votes[candidate] += 1
            if votes:
                grams = set(zip(words, words[1:], words[2:]))
                for candidate, hits in votes.items():
                    if hits < 2:
                        continue
                    (
                        candidate_text,
                        other_label,
                        other_source,
                        other_key,
                        other_state,
                    ) = representatives[candidate]
                    other = candidate_text.split()
                    if not 0.82 * len(words) <= len(other) <= len(words) / 0.82:
                        continue
                    counts["verified_candidates"] += 1
                    other_grams = set(zip(other, other[1:], other[2:]))
                    score = len(grams & other_grams) / max(1, len(grams | other_grams))
                    if score < 0.82:
                        continue
                    relation = (
                        "conflict"
                        if label and other_label and label != other_label
                        else "same_or_unresolved_label"
                    )
                    counts[relation] += 1
                    counts["cross_dataset"] += int(source != other_source)
                    outcomes.append(
                        (
                            key,
                            other_key,
                            label,
                            other_label,
                            source,
                            other_source,
                            state,
                            other_state,
                            score,
                            relation,
                        )
                    )
            for signature in signatures:
                bucket = index.setdefault(signature, [])
                if bucket is not None:
                    if len(bucket) == 12:
                        index[signature] = None
                        counts["saturated_anchors"] += 1
                    else:
                        bucket.append(current)
            representatives.append((" ".join(words), label, source, key, state))
            counts["representatives"] += 1
        if len(representatives) // 20000 != (len(representatives) - len(page)) // 20000:
            print(f"Global near scan: {len(representatives):,} rows", flush=True)
    import csv

    with (REPORT / "global_near_duplicate_edges.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "hash_a",
                "hash_b",
                "label_a",
                "label_b",
                "source_a",
                "source_b",
                "state_a",
                "state_b",
                "word_trigram_jaccard",
                "relation",
            )
        )
        writer.writerows(outcomes)
    (REPORT / "global_near_duplicate_summary.json").write_text(
        json.dumps(dict(counts), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
