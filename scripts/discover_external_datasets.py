"""Capture public registry search results and discovery decisions."""

import argparse
import json
import subprocess
import time

import pandas as pd
import requests

from llmprint.constants import MODEL_LABELS
from llmprint.v6.sources import POOL, REPORT, ROOT, config

TOPICS = (
    "Name That LLM",
    "NTL generations",
    "NTL synthetic",
    "NTL API passages",
    "LLM authorship attribution",
    "Frontier model fingerprinting",
    "Gemini Flash generations",
    "GPT-5.6 generations",
    "GLM 5.3 generations",
    "Claude Fable generations",
    "Model response corpus",
    "Exact model attribution",
)


def read_cli_csv(path):
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            table = pd.read_csv(path, encoding=encoding)
            if "ref" in table:
                return table
        except (UnicodeError, ValueError, pd.errors.ParserError):
            continue
    return pd.DataFrame()


def run(refresh):
    out = ROOT / "metadata/discovery"
    out.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    registry = config("dataset_registry")
    priorities = set(
        registry["priority"] + registry["originals"] + registry["existing"]
    )
    found = {}

    def add(identifier, platform, title, query, updated=None):
        entry = found.setdefault(
            (platform, identifier),
            {
                "identifier": identifier,
                "platform": platform,
                "title": " ".join(title.split()) if isinstance(title, str) else None,
                "queries": [],
                "updated": updated,
            },
        )
        if query not in entry["queries"]:
            entry["queries"].append(query)

    for i, query in enumerate((*TOPICS, *MODEL_LABELS), 1):
        path = out / f"{i}.csv"
        if refresh or not path.exists():
            result = subprocess.run(
                ["kaggle", "datasets", "list", "-s", query, "--page-size", "20", "-v"],
                capture_output=True,
                check=False,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            path.write_text(
                result.stdout if not result.returncode else "", encoding="utf-8"
            )
            (out / f"{i}.query").write_text(query, encoding="utf-8")
            time.sleep(0.4)
        if path.is_file():
            for row in read_cli_csv(path).to_dict("records"):
                add(
                    row["ref"],
                    "Kaggle",
                    row.get("title"),
                    query,
                    row.get("lastUpdated"),
                )
    for source in priorities:
        add(source, "Kaggle", None, "priority or previously verified")
    origins = ROOT / "raw/kaggle" / POOL.replace("/", "__") / "sources.csv"
    for x in pd.read_csv(origins).source_dataset:
        add(x, "Kaggle", None, "Open Pool original source registry")
    cached = out / "other_platforms.json"
    if refresh or not cached.exists():
        other = []
        for api, queries in (
            (
                "Hugging Face",
                (
                    "name-that-llm",
                    "llm-authorship",
                    "GPT-5.6",
                    "Gemini-3.7-Flash",
                    "GLM-5.3",
                    "Claude-Fable-5",
                ),
            ),
            (
                "GitHub",
                (
                    "Name That LLM kaggle",
                    "LLM authorship attribution dataset",
                    "model personality corpus",
                ),
            ),
        ):
            for query in queries:
                url, params = (
                    (
                        "https://huggingface.co/api/datasets",
                        {"search": query, "limit": 15},
                    )
                    if api == "Hugging Face"
                    else (
                        "https://api.github.com/search/repositories",
                        {"q": query, "per_page": 10},
                    )
                )
                try:
                    response = requests.get(url, params=params, timeout=12)
                    if response.status_code != 200:
                        other.append(
                            {
                                "platform": api,
                                "query": query,
                                "status": response.status_code,
                            }
                        )
                        if response.status_code == 429:
                            break
                    else:
                        value = response.json()
                        items = value if api == "Hugging Face" else value["items"]
                        for item in items:
                            other.append(
                                {
                                    "platform": api,
                                    "query": query,
                                    "identifier": item.get("id")
                                    if api == "Hugging Face"
                                    else item["full_name"],
                                    "title": item.get("description"),
                                    "status": 200,
                                }
                            )
                    time.sleep(0.5)
                except requests.RequestException as exc:
                    other.append(
                        {"platform": api, "query": query, "status": type(exc).__name__}
                    )
        cached.write_text(json.dumps(other, indent=2) + "\n", encoding="utf-8")
    for row in json.loads(cached.read_text(encoding="utf-8")):
        if row.get("identifier"):
            add(row["identifier"], row["platform"], row.get("title"), row["query"])
    rows = []
    for (platform, identifier), record in sorted(found.items()):
        is_original = "Open Pool original source registry" in record["queries"]
        relevant = (
            identifier in priorities
            or is_original
            or any(
                t in identifier.lower()
                for t in (
                    "name-that-llm",
                    "ntl-",
                    "authorship",
                    "fingerprint",
                    "model-personality",
                )
            )
        )
        if not relevant:
            continue
        prefix = {
            "Kaggle": "https://www.kaggle.com/datasets/",
            "Hugging Face": "https://huggingface.co/datasets/",
            "GitHub": "https://github.com/",
        }[platform]
        decision = (
            "priority or downloaded original; see inventory"
            if identifier in priorities
            else "aggregate registry only; original license and generator identity not independently checked"
            if is_original
            else "discovery only; exact taxonomy, passage rights, and row-level provenance not established"
        )
        rows.append(
            {
                **record,
                "queries": " | ".join(record["queries"]),
                "url": prefix + identifier,
                "decision": decision,
            }
        )
    pd.DataFrame(rows).to_csv(REPORT / "dataset_discovery.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    run(parser.parse_args().refresh)
