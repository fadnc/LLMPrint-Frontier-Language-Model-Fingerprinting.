"""Read versioned external inputs without importing any publisher code."""

import hashlib
import io
import json
import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path("data/external/v6")
REPORT = Path("reports/v6/data")
POOL = "crtproduction/name-that-llm-open-pool"
CLAUDE = "kaanefekeles/ntl-claude-api-generations"
EXTENDED = "prvsiyan/prvsiyans-extended-name-that-llm-dataset"
SEYIT = "seyitkaangunes/ntl-extra-api-passages"
MATCHED = "markbarney/ntl-matched-passages-five-models-1k"
PROXY = "zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations"
SYNTH = "lxdlxdlxd/ntl-synth-generations-v1"
ARX = "arxitekton/ntl-claude-gen-v1"
GOOGLE = "harshitkmr/ntl-google-gen-v1"
KILUPY = "kilupy/ntl-claude-family-passages"
COMMUNITY = "alisheryusufov/name-that-llm-13k-api-responses-with-provenance"
LOCAL = {
    CLAUDE: Path("data/external/claude-extra 24k/claude_generations.parquet"),
    EXTENDED: Path("artifacts/v5/source-audit/passages.csv"),
    COMMUNITY: Path("data/external/extras-anonymous/train.csv"),
}
CENTRAL = {
    POOL: ("ntl_open_pool.parquet", "gemini37_unverified.parquet"),
    MATCHED: ("passages.csv",),
    PROXY: ("ntl_proxy_generations.csv",),
    SYNTH: ("generations.parquet",),
    SEYIT: ("ntl_extra_passages_claude.csv",),
    ARX: ("passages.csv",),
    GOOGLE: ("google_gen_v1.csv",),
    KILUPY: ("ntl_claude_family_passages.parquet",),
}


def config(name):
    return yaml.safe_load(Path(f"configs/v6/{name}.yaml").read_text())


def digest(value):
    if isinstance(value, Path):
        with value.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def prompt_key(text):
    text = re.sub(
        r"(?is)\s*(?:write|respond|answer)\s+(?:in\s+)?a\s+single\s+paragraph\s+of\s+(?:about\s+)?(?:\d+|\{n\})\s+words.*$",
        "",
        text,
    )
    return normalized(text)


def read_metadata(source):
    path = ROOT / "metadata" / source.replace("/", "__") / "dataset-metadata.json"
    return (
        json.loads(path.read_text(encoding="utf-8-sig"))["info"]
        if path.exists()
        else {}
    )


def source_files(source):
    root = ROOT / "raw/kaggle" / source.replace("/", "__")
    if source in LOCAL:
        return [(LOCAL[source], None)] if LOCAL[source].exists() else []
    unique = []
    for name in CENTRAL.get(source, ()):
        direct = root / name
        if direct.is_file() and direct.stat().st_size:
            unique.append((direct, None))
            continue
        for package in sorted(root.glob("*.zip")):
            with ZipFile(package) as archive:
                if name in archive.namelist():
                    unique.append((package, name))
                    break
    return unique


def select_aux(source, name):
    directory = ROOT / "raw/kaggle" / source.replace("/", "__")
    path = directory / name
    if path.is_file():
        return path, None
    for bundle in sorted(directory.glob("*.zip")):
        with ZipFile(bundle) as archive:
            if name in archive.namelist():
                return bundle, name
    return None


def batches(path, member=None, size=4096):
    filename = member or path.name
    if member:
        with ZipFile(path) as z, z.open(member) as stream:
            if filename.endswith(".parquet"):
                yield from _parquet(io.BytesIO(stream.read()), size)
            else:
                yield from pd.read_csv(
                    stream, chunksize=size, dtype=str, keep_default_na=False
                )
    elif filename.endswith(".parquet"):
        yield from _parquet(path, size)
    else:
        yield from pd.read_csv(path, chunksize=size, dtype=str, keep_default_na=False)


def _parquet(path, size):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size):
        yield batch.to_pandas().fillna("")
