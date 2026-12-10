"""Publish and verify the separately pinned V3 topic-residual CPU release."""

import json
import re
import time
from pathlib import Path
from zipfile import ZipFile

import nbformat
from kaggle_deploy import (
    CONFIG,
    OWNER,
    RUN,
    STATE,
    digest,
    kaggle,
    remote_notebook,
    save,
    submit,
)

ROOT = Path("artifacts/v3/release")
ENTRYPOINT = Path("kaggle/submission_v3_topic_residual.ipynb")
SHARD = "v3head"
SLUG = "llmprint-v3-topic-residual"
DATASET = f"{OWNER}/{SLUG}"
KERNEL = f"{OWNER}/llmprint-v3-topic-residual-cpu"


def package(state, root=ROOT, shard=SHARD, slug=SLUG):
    dataset = f"{OWNER}/{slug}"
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    pin = digest(raw)
    expected = {
        "manifest.json": pin,
        **manifest.get("files", {}),
        **{item["file"]: item["sha256"] for item in manifest["models"].values()},
    }
    if manifest.get("source_sha256"):
        expected["augment_v3.py"] = manifest["source_sha256"]
    stage = RUN / "datasets" / shard
    stage.mkdir(parents=True, exist_ok=True)
    with ZipFile(stage / f"{shard}_release.zip", "w") as archive:
        for name, sha in expected.items():
            source = root / name
            if digest(source.read_bytes()) != sha:
                raise ValueError(f"V3 artifact mismatch: {name}")
            archive.write(source, name)
    (stage / "dataset-metadata.json").write_text(
        json.dumps({"id": dataset, "title": slug, "licenses": [{"name": "other"}]})
    )
    if dataset not in kaggle("datasets", "list", "--mine", "-s", slug):
        print(kaggle("datasets", "create", "-q", cwd=stage), flush=True)
    while True:
        status = json.loads(
            kaggle(
                "datasets",
                "status",
                dataset,
                "--format",
                "json(status,current_version_number)",
            )
        )
        if status["status"].lower() == "ready":
            break
        if status["status"].lower() not in {"pending", "processing", "creating"}:
            raise RuntimeError(f"V3 dataset processing returned {status}")
        time.sleep(CONFIG["poll_seconds"])
    verified = RUN / "verified" / shard
    verified.mkdir(parents=True, exist_ok=True)
    kaggle("datasets", "metadata", dataset, "-p", str(verified))
    info = json.loads((verified / "dataset-metadata.json").read_text())["info"]
    if info["isPrivate"] is not True:
        raise RuntimeError("V3 dataset must be private")
    files = kaggle("datasets", "files", dataset, "--page-size", "200", "-v")
    packed = f"{shard}_release.zip" in files
    if packed:
        filename = f"{shard}_release.zip"
        kaggle(
            "datasets", "download", dataset, "-f", filename, "-p", str(verified), "-q"
        )
        remote = verified / filename
    else:
        kaggle("datasets", "download", dataset, "-p", str(verified), "-q")
        remote = verified / f"{slug}.zip"
    with ZipFile(remote) as archive:
        for name, sha in expected.items():
            if digest(archive.read(name)) != sha:
                raise ValueError(f"Remote V3 artifact mismatch: {name}")
    state["datasets"][shard] = {
        "ref": dataset,
        "url": f"https://www.kaggle.com/datasets/{dataset}",
        "id": info["datasetId"],
        "version": status["current_version_number"],
        "status": "DATASET_READY",
        "private": True,
        "packed": packed,
        "manifest_sha256": pin,
        "files": len(expected),
        "verified_download_bytes": remote.stat().st_size,
    }
    save(state)
    return pin


def write_notebook(pin):
    doc = nbformat.read("kaggle/submission_v2b_lusr.ipynb", as_version=4)
    doc.cells[
        0
    ].source = "# V3 topic-residual LUSR. Reuse verified Variant B artifacts."
    setup = doc.cells[1]
    setup.source = setup.source.replace(
        "for key, root in roots.items():",
        f"PINS['v3head'] = '{pin}'\n"
        "roots['v3head'] = Path('/kaggle/input/llmprint-v3-topic-residual') if ON_KAGGLE else Path('artifacts/v3/release')\n"
        "for key, root in roots.items():",
    ).replace("notebook_runs/B", "notebook_runs/V3")
    doc.cells[-1].source = """from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location

import joblib

from llmprint.data.official import read_passages
from llmprint.inference.deploy_v22 import Deployment, check_source, write_predictions
from llmprint.inference.runtime_v22 import Profile

root = roots["v3head"]
manifest = json.loads((root / "manifest.json").read_text())
if manifest["release"] != "llmprint-v3-topic-residual-r1":
    raise ValueError("Unexpected V3 release")
source_file = root / "augment_v3.py"
slot = manifest["models"][version("scikit-learn")]
bundle_path = root / slot["file"]
for path, expected in ((source_file, manifest["source_sha256"]), (bundle_path, slot["sha256"])):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected V3 artifact digest for {path}")
print(f"V3 release {manifest['release']} | Git {manifest['git_commit']} | {source_file}", flush=True)
print(json.dumps(manifest, sort_keys=True), flush=True)
spec = spec_from_file_location("pinned_augment_v3", source_file)
module = module_from_spec(spec)
spec.loader.exec_module(module)
profile = Profile(output / "runtime_profile.csv", profile="production", variant="V3")
with profile.stage("read_test"):
    test = read_passages(data / "test.csv")
deploy = Deployment(roots, "B", REVISION, profile, THREADS)
check_source(roots["lexical"] / "src")
with profile.stage("load_residual_head"):
    bundle = joblib.load(bundle_path)
probs = module.predict(deploy, test.text.tolist(), bundle, manifest["inference_settings"], profile)
write_predictions(test, probs, output / "submission.parquet", profile)
"""
    nbformat.write(doc, ENTRYPOINT)


def main():
    account = kaggle("config", "view")
    if not re.search(
        rf"(?m)^[ \t]*(?:- )?username: {re.escape(OWNER)}[ \t]*$", account
    ):
        raise RuntimeError("Unexpected Kaggle account")
    state = json.loads(STATE.read_text())
    if not all(state["submissions"].get(k, {}).get("publicScore") for k in ("D", "E")):
        raise RuntimeError("Wait for definitive D and E public scores")
    pin = package(state)
    write_notebook(pin)
    CONFIG["notebooks"]["V3"] = {
        "source": ENTRYPOINT.name,
        "shards": ["lexical", "neural", SHARD],
    }
    state["notebooks"].setdefault(
        "V3",
        {
            "ref": KERNEL,
            "status": "CPU_FALLBACK_READY",
            "accelerator": "CPU",
        },
    )
    save(state)
    record = remote_notebook("V3", state, force_cpu=True)
    record["release_name"] = "LLMPrint V3 topic-residual"
    save(state)
    submit("V3", record, state)


if __name__ == "__main__":
    main()
