"""Deduplicate the inventory and build disjoint Parquet releases."""

import json
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from v6_global_near import anchors

from llmprint.constants import MODEL_LABELS
from llmprint.v6.sources import (
    REPORT,
    ROOT,
    batches,
    config,
    digest,
    normalized,
    prompt_key,
    select_aux,
)


def quoted(path):
    return "'" + str(path).replace("'", "''") + "'"


def export(db, query, file):
    path = ROOT / "canonical" / file
    db.execute(f"COPY ({query}) TO {quoted(path)} (FORMAT PARQUET, COMPRESSION ZSTD)")


def near_pairs(query, reference, threshold, self_compare=False):
    """Yield sparse character four-gram hits using bounded row blocks."""
    if not query or not reference:
        return
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(4, 4), min_df=2, dtype=np.float32
    )
    base = vectorizer.fit_transform(reference).tocsr()
    if self_compare:
        index = {}
        for i, text in enumerate(query):
            votes = Counter()
            signatures = anchors(text.split())
            for signature in signatures:
                votes.update(index.get(signature, ()))
            for j, hits in votes.items():
                if hits >= 2 and base[i].multiply(base[j]).sum() >= threshold:
                    yield j, i
            for signature in signatures:
                bucket = index.setdefault(signature, [])
                if len(bucket) < 24:
                    bucket.append(i)
        return
    basis = base.T.tocsr()
    vectors = vectorizer.transform(query)
    for start in range(0, len(query), 48):
        dots = (vectors[start : start + 48] @ basis).tocoo()
        mask = dots.data >= threshold
        for i, j in zip(dots.row[mask], dots.col[mask], strict=True):
            yield int(i) + start, int(j)


def reference_data():
    official = pd.read_csv("data/raw/train.csv")
    held = []
    for filename, manifest in (
        ("claude_conditional_eval.parquet", "external_source_manifest.json"),
        ("openai_conditional_eval.parquet", "external_openai_manifest.json"),
    ):
        path = Path("artifacts/v5/source-audit") / filename
        expected = json.loads((Path("reports/v5") / manifest).read_text())[
            "frozen_sha256"
        ]
        if digest(path) != expected:
            raise ValueError(f"Protected V5 holdout checksum changed: {filename}")
        held.append(pd.read_parquet(path))
    locked = pd.concat(held, ignore_index=True)
    published = pd.read_csv("artifacts/v5/source-audit/prompts.csv")
    protected_prompts = (
        published.loc[published.prompt_id.isin(locked.prompt_id), "prompt"]
        .dropna()
        .tolist()
    )
    recon = select_aux(
        "pjmathematician/ntl-train-prompts-reconstructed",
        "train_prompts_reconstructed.csv",
    )
    for frame in batches(*recon) if recon else ():
        for name in (
            "prompt",
            "prompt_text",
            "reconstructed_prompt",
            "inferred_prompt",
        ):
            if name in frame:
                protected_prompts.extend(frame[name].dropna().tolist())
                break
    protected_prompts = sorted(
        {prompt_key(text) for text in protected_prompts if prompt_key(text)}
    )
    return official, locked, protected_prompts


def run(near=True):
    screen = config("data_screening")
    for prefix in ("canonical", "quarantine", "manifests"):
        (ROOT / prefix).mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(ROOT / "screened/audit.duckdb"))
    db.execute("SET memory_limit = '950MB'; SET threads = 2")
    db.execute(f"SET temp_directory = {quoted(ROOT / 'screened/duck_tmp')}")
    db.execute(
        f"CREATE OR REPLACE VIEW inventory AS SELECT * FROM read_parquet({quoted(ROOT / 'screened/inventory.parquet')})"
    )
    official, locked, protected_prompts = reference_data()
    protected = pd.concat([official[["text", "model"]], locked[["text", "model"]]])
    protected["normalized_text_sha256"] = protected.text.map(
        lambda text: digest(normalized(text))
    )
    db.register(
        "protected", protected[["normalized_text_sha256", "model"]].drop_duplicates()
    )
    db.execute("""
        CREATE OR REPLACE TABLE exact_index AS
            SELECT normalized_text_sha256, count(*) AS copies, count(DISTINCT model) AS distinct_labels,
                   count(DISTINCT text_sha256) AS raw_forms, count(DISTINCT dataset_id) AS publications,
                   count(DISTINCT generation_source) AS original_sources
            FROM inventory GROUP BY 1;
        CREATE OR REPLACE TABLE originals AS
            SELECT DISTINCT generation_source, normalized_text_sha256, model
            FROM inventory WHERE dataset_id = generation_source;
        CREATE OR REPLACE TABLE ordered AS
            SELECT i.*, row_number() OVER (
                PARTITION BY normalized_text_sha256
                ORDER BY (eligibility_status='review') DESC, (dataset_id=generation_source) DESC,
                provenance_tier, dataset_id, source_file, record_id) AS rank,
                CASE
                    WHEN e.distinct_labels>1 THEN 'conflicting_exact_labels'
                    WHEN normalized_text_sha256 IN (SELECT normalized_text_sha256 FROM protected)
                        THEN 'protected_official_or_v5_overlap'
                    WHEN rank>1 THEN 'duplicate_or_repackaged'
                    ELSE rejection_reason
                END AS first_reason
            FROM inventory i JOIN exact_index e USING(normalized_text_sha256)
    """)
    observed = db.execute("""
        SELECT dataset_id, generation_source, model, count(*) AS rows,
               count(*) FILTER (WHERE o.generation_source IS NOT NULL) AS original_same_hash_label
        FROM inventory i LEFT JOIN originals o USING(generation_source, normalized_text_sha256, model)
        GROUP BY 1,2,3
    """).df()
    observed.to_csv(REPORT / "source_provenance.csv", index=False)
    db.execute("""
        CREATE OR REPLACE TABLE tainted AS
        SELECT DISTINCT prompt_ancestry_id FROM ordered WHERE prompt_ancestry_id IS NOT NULL
        AND (
            normalized_text_sha256 IN (
                SELECT normalized_text_sha256 FROM ordered
                WHERE rejection_reason='official_prompt_replay_or_flag' OR first_reason='protected_official_or_v5_overlap'
            )
            OR prompt_pool_key IN (
                SELECT prompt_pool_key FROM ordered WHERE prompt_pool_key IS NOT NULL
                AND (rejection_reason='official_prompt_replay_or_flag' OR first_reason='protected_official_or_v5_overlap')
            )
        );
    """)
    candidates = db.execute("""
        SELECT record_id,text,model,dataset_id,prompt_text,prompt_ancestry_id
        FROM ordered WHERE first_reason IS NULL
        AND prompt_ancestry_id NOT IN (SELECT prompt_ancestry_id FROM tainted)
        ORDER BY provenance_tier, dataset_id, record_id
    """).df()
    print("Near-screen candidate rows:", len(candidates), flush=True)
    reasons, tainted, fuzzy_pairs = {}, set(map(digest, protected_prompts)), Counter()
    candidate_prompts = candidates[
        ["prompt_ancestry_id", "prompt_text"]
    ].drop_duplicates("prompt_ancestry_id")
    prompt_values = candidate_prompts.prompt_text.map(prompt_key).tolist()
    prompt_ids = candidate_prompts.prompt_ancestry_id.tolist()
    if near:
        for i, j in near_pairs(
            prompt_values, protected_prompts, screen["prompt_near_cosine"]
        ):
            tainted.add(prompt_ids[i])
            fuzzy_pairs["protected_prompt_hits"] += 1
        print("Protected prompt screening complete", flush=True)
        text = candidates.text.map(normalized).tolist()
        for i, j in near_pairs(
            text,
            protected.text.map(normalized).tolist(),
            screen["response_near_cosine"],
        ):
            tainted.add(candidates.prompt_ancestry_id.iat[i])
            fuzzy_pairs["protected_response_hits"] += 1
        print("Protected response screening complete", flush=True)
        ids = candidates.record_id.tolist()
        labels = candidates.model.tolist()
        for i, j in near_pairs(text, text, screen["response_near_cosine"], True):
            if labels[i] != labels[j]:
                reasons[ids[i]] = reasons[ids[j]] = "conflicting_near_duplicate_labels"
                fuzzy_pairs["cross_label_near_pairs"] += 1
            else:
                reasons.setdefault(ids[j], "near_duplicate")
                fuzzy_pairs["same_label_near_pairs"] += 1

    print("Eligible near-duplicate screening complete", flush=True)
    available = candidates.loc[
        ~candidates.prompt_ancestry_id.isin(tainted)
        & ~candidates.record_id.isin(reasons)
    ]
    holdout_source = screen["evaluation_source"]
    eval_pool = available[available.dataset_id.eq(holdout_source)]
    coverage = eval_pool.groupby("prompt_ancestry_id").model.nunique()
    groups = sorted(coverage[coverage.eq(5)].index)
    choices = np.random.default_rng(screen["evaluation_seed"]).choice(
        groups, size=min(len(groups), screen["evaluation_groups"]), replace=False
    )
    evaluation = eval_pool[eval_pool.prompt_ancestry_id.isin(choices)].drop_duplicates(
        ["model", "prompt_ancestry_id"]
    )
    all_holdout_prompts = db.execute(
        """
        SELECT DISTINCT prompt_ancestry_id,prompt_text
        FROM inventory
        WHERE prompt_ancestry_id IS NOT NULL AND normalized_text_sha256 IN (
            SELECT normalized_text_sha256 FROM inventory WHERE dataset_id=?
        )
    """,
        [holdout_source],
    ).df()
    holdout_ancestry = set(all_holdout_prompts.prompt_ancestry_id)
    if near and not all_holdout_prompts.empty:
        refs = all_holdout_prompts.prompt_text.map(prompt_key).tolist()
        for i, _ in near_pairs(prompt_values, refs, screen["prompt_near_cosine"]):
            holdout_ancestry.add(prompt_ids[i])
    for frame, name, cols in (
        (
            pd.DataFrame(
                {"record_id": list(reasons), "near_reason": list(reasons.values())},
                dtype="string",
            ),
            "near_reject",
            (),
        ),
        (
            pd.DataFrame({"prompt_ancestry_id": sorted(tainted)}, dtype="string"),
            "protected_ancestry",
            (),
        ),
        (
            pd.DataFrame(
                {"prompt_ancestry_id": sorted(holdout_ancestry)}, dtype="string"
            ),
            "evaluation_ancestry",
            (),
        ),
        (evaluation[["record_id"]], "evaluation_ids", ()),
    ):
        db.register(name, frame)
    db.execute(f"""
        CREATE OR REPLACE TABLE decisions AS
        SELECT * EXCLUDE(first_reason,eligibility_status,rejection_reason,rank),
            CASE
              WHEN record_id IN (SELECT record_id FROM evaluation_ids) THEN 'evaluation'
              WHEN first_reason IS NOT NULL OR near_reason IS NOT NULL OR prompt_ancestry_id IS NULL
                  OR prompt_ancestry_id IN (SELECT prompt_ancestry_id FROM tainted UNION SELECT prompt_ancestry_id FROM protected_ancestry)
                  OR prompt_ancestry_id IN (SELECT prompt_ancestry_id FROM evaluation_ancestry)
                  OR dataset_id = '{holdout_source}' THEN 'quarantine'
              ELSE 'admitted'
            END AS eligibility_status,
            CASE WHEN record_id IN (SELECT record_id FROM evaluation_ids) THEN NULL
                 ELSE coalesce(first_reason,near_reason,
                    CASE WHEN prompt_ancestry_id IN (SELECT prompt_ancestry_id FROM tainted UNION SELECT prompt_ancestry_id FROM protected_ancestry)
                                THEN 'protected_prompt_ancestry'
                         WHEN prompt_ancestry_id IN (SELECT prompt_ancestry_id FROM evaluation_ancestry) OR dataset_id='{holdout_source}'
                                THEN 'reserved_evaluation_source_or_ancestry' END)
            END AS rejection_reason
        FROM ordered LEFT JOIN near_reject USING(record_id)
    """)
    training = "SELECT * EXCLUDE(near_reason) FROM decisions WHERE eligibility_status='admitted'"
    export(db, training, "publisher_attested.parquet")
    export(db, training + " AND provenance_tier='A'", "strict.parquet")
    export(
        db,
        "SELECT * EXCLUDE(near_reason) FROM decisions WHERE eligibility_status='evaluation'",
        "independent_evaluation.parquet",
    )
    export(
        db,
        f"SELECT * FROM ({training}) QUALIFY row_number() OVER(PARTITION BY prompt_ancestry_id,model ORDER BY provenance_tier,record_id)=1",
        "prompt_balanced.parquet",
    )
    export(
        db,
        f"""WITH counts AS (SELECT model, generation_source, count(*) n FROM ({training}) GROUP BY 1,2),
        caps AS (SELECT model,min(n) AS cap FROM counts GROUP BY 1)
        SELECT t.* FROM ({training}) t JOIN caps USING(model)
        QUALIFY row_number() OVER(PARTITION BY model,generation_source ORDER BY record_id)<=cap""",
        "source_balanced.parquet",
    )
    for (provider,) in db.execute(
        f"SELECT DISTINCT provider FROM ({training})"
    ).fetchall():
        export(
            db,
            training + f" AND provider={quoted(provider)}",
            f"specialist_{provider.lower().replace(' ', '_')}.parquet",
        )
    export(
        db,
        "SELECT record_id,dataset_id,generation_source,source_row_id,source_file,model,provenance_tier,prompt_ancestry_id,normalized_text_sha256,rejection_reason FROM decisions WHERE eligibility_status='quarantine'",
        "quarantine_index.parquet",
    )
    export(
        db,
        "SELECT record_id,dataset_id,generation_source,source_row_id,source_file,model,also_in,text_sha256,normalized_text_sha256 FROM ordered WHERE normalized_text_sha256 IN (SELECT normalized_text_sha256 FROM exact_index WHERE copies>1)",
        "duplicate_citations.parquet",
    )
    for name, sql in {
        "duplicate_analysis": """SELECT count(*) AS unique_normalized, sum(copies) AS rows,
            count(*) FILTER (WHERE copies>1) AS duplicate_clusters,
            sum(copies-1) AS excess_duplicate_rows, count(*) FILTER (WHERE distinct_labels>1) AS conflicting_clusters,
            count(*) FILTER (WHERE raw_forms>1) AS normalized_variant_clusters,
            count(*) FILTER (WHERE publications>1) AS cross_publication_clusters FROM exact_index""",
        "quarantine_manifest": "SELECT dataset_id,model,provenance_tier,rejection_reason,count(*) AS rows FROM decisions WHERE eligibility_status='quarantine' GROUP BY ALL",
        "model_identity_audit": "SELECT dataset_id,model,provenance_tier,eligibility_status,count(*) AS rows FROM decisions GROUP BY ALL",
        "prompt_ancestry_audit": "SELECT dataset_id,eligibility_status,count(DISTINCT prompt_ancestry_id) ancestries,count(*) FILTER(WHERE prompt_ancestry_id IS NULL) unresolved_rows,count(*) AS rows FROM decisions GROUP BY ALL",
        "source_distribution": "SELECT dataset_id,generation_source,provider,model,eligibility_status,count(*) AS rows,avg(word_count) mean_words,median(word_count) median_words,count(*) FILTER(WHERE contains(text,chr(10))) multiline,count(*) FILTER(WHERE contains(text,'—')) em_dash,count(*) FILTER(WHERE contains(text,';')) semicolon, avg(length(text)-length(replace(text,'.',''))) mean_periods FROM decisions GROUP BY ALL",
    }.items():
        db.execute(sql).df().to_csv(REPORT / f"{name}.csv", index=False)
    counts = (
        db.execute("""SELECT model,count(*) raw,count(DISTINCT normalized_text_sha256) unique_rows,
        count(*) FILTER (WHERE dataset_id IN ('kaanefekeles/ntl-claude-api-generations','alisheryusufov/name-that-llm-13k-api-responses-with-provenance','prvsiyan/prvsiyans-extended-name-that-llm-dataset')) AS existing,
        count(*) FILTER (WHERE provenance_tier='A') tier_a,count(*) FILTER (WHERE provenance_tier='B') tier_b,
        count(*) FILTER (WHERE provenance_tier='C') tier_c,count(*) FILTER (WHERE provenance_tier='D') tier_d,
        count(*) FILTER (WHERE eligibility_status='quarantine') quarantined,
        count(*) FILTER (WHERE eligibility_status='admitted') admitted,
        count(*) FILTER (WHERE eligibility_status='evaluation') locked,
        count(DISTINCT prompt_ancestry_id) FILTER (WHERE eligibility_status='admitted') admitted_ancestries,
        count(DISTINCT generation_source) FILTER (WHERE eligibility_status='admitted') admitted_sources
        FROM decisions GROUP BY model""")
        .df()
        .set_index("model")
        .reindex(MODEL_LABELS)
        .fillna(0)
        .astype(int)
    )
    counts["official"] = official.model.value_counts()
    counts["newly_downloaded"] = counts.raw - counts.existing
    counts.to_csv(REPORT / "class_coverage.csv")
    summary = {
        "raw_materialized": db.execute("SELECT count(*) FROM inventory").fetchone()[0],
        "unique_normalized": db.execute("SELECT count(*) FROM exact_index").fetchone()[
            0
        ],
        "status_counts": dict(
            db.execute(
                "SELECT eligibility_status,count(*) FROM decisions GROUP BY 1"
            ).fetchall()
        ),
        "admitted_ancestries": db.execute(
            "SELECT count(DISTINCT prompt_ancestry_id) FROM decisions WHERE eligibility_status='admitted'"
        ).fetchone()[0],
        "evaluation_ancestries": int(evaluation.prompt_ancestry_id.nunique()),
        "near_screen_executed": near,
        "near_events": dict(fuzzy_pairs),
        "protected_prompt_references": len(protected_prompts),
        "corpora": {
            p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in (ROOT / "canonical").glob("*.parquet")
        },
    }
    overlap = db.execute("""SELECT count(*) FROM (SELECT prompt_ancestry_id FROM decisions WHERE eligibility_status='admitted'
        INTERSECT SELECT prompt_ancestry_id FROM decisions WHERE eligibility_status='evaluation')""").fetchone()[
        0
    ]
    if overlap:
        raise ValueError("Training and evaluation ancestry overlap")
    if not near:
        raise ValueError("Near-screen bypass is for debugging only")
    (ROOT / "manifests/corpus.json").write_text(json.dumps(summary, indent=2) + "\n")
    (REPORT / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
