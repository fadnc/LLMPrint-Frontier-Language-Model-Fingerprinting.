"""Reuse the private Kaggle rollout for a confirmed V6 layer specialist."""

import argparse
import ast
import json
import re
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from kaggle_deploy import (
    CONFIG,
    OWNER,
    STATE,
    digest,
    kaggle,
    remote_notebook,
    save,
    submit,
)
from kaggle_deploy_v3 import package
from kaggle_deploy_v5 import notebook as v5_notebook
from v6_confirm import HEAD, REPORT, ROOT

SHARD = "v6head"
SLUG = "llmprint-v6-multilayer-claude"
RELEASE = ROOT / "release"
PIN_NAMES = ["lexical", "neural", "v4head", "claudehead"]


def gate() -> None:
    """Require the confirmed candidate and local deployment evidence."""
    final = json.loads((REPORT / "frozen_external_evaluation.json").read_text())
    if final["conditional_v6_ba"] < final["conditional_v5_ba"] - 0.01:
        raise ValueError("V6 introduced unacceptable conditional lockbox degradation")
    local = pd.read_csv(REPORT / "deployment_runtime_cuda.csv")
    if set(local.rows) != {3, 100, 1000, 4000, 6000}:
        raise ValueError("Incomplete local scalability benchmarks")
    a, b = (
        np.load(ROOT / "submissions" / f"{device}_3.npy") for device in ("cuda", "cpu")
    )
    np.testing.assert_array_equal(a.argmax(1), b.argmax(1))
    np.testing.assert_allclose(a, b, atol=0.01, rtol=0)


def prepare(state: dict) -> str:
    """Build a weights-only release pinned to the audited producer and inputs."""
    RELEASE.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((REPORT / "frozen_candidate.json").read_text())
    if digest(HEAD.read_bytes()) != frozen["weights_sha256"]:
        raise ValueError("Frozen head checksum changed")
    sources = {
        "pooled.py": Path("src/llmprint/v5/pooled.py"),
        "fingerprinting.py": Path("src/llmprint/v6/fingerprinting.py"),
        "pooled_claude.npz": HEAD,
    }
    for name, source in sources.items():
        shutil.copyfile(source, RELEASE / name)
    manifest = {
        "release": "llmprint-v6-multilayer-claude-r1",
        "research_commit": frozen["research_commit"],
        "files": {name: digest((RELEASE / name).read_bytes()) for name in sources},
        "models": {},
        "v4_release_pins": {
            name: state["datasets"][name]["manifest_sha256"] for name in PIN_NAMES
        },
        "within_claude_mix": 0.30,
        "training": frozen,
        "external_attribution": {
            "https://www.kaggle.com/datasets/kaanefekeles/ntl-claude-api-generations": "kaanefekeles, CC0 1.0",
            "https://www.kaggle.com/datasets/lxdlxdlxd/ntl-synth-generations-v1": "lxdlxdlxd, CC BY 4.0",
            "https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset": "prvsiyan, CC BY 4.0",
        },
    }
    data = (json.dumps(manifest, indent=2) + "\n").encode()
    (RELEASE / "manifest.json").write_bytes(data)
    return digest(data)


def notebook(path: Path, state: dict, pin: str, diagnostic: bool) -> None:
    """Use the pinned V5 scaffold with the independent LUSR layer recorder."""
    v5_notebook(path, state, pin, diagnostic)
    book = nbformat.read(path, as_version=4)
    book.cells[0].source = "# V6 independent multi-layer Claude specialist"
    book.cells[1].source = (
        book.cells[1]
        .source.replace("v5head", SHARD)
        .replace("artifacts/v5/release", RELEASE.as_posix())
        .replace("notebook_runs/V5", "notebook_runs/V6")
    )
    body = book.cells[-1]
    source = (
        body.source.replace("v5head", SHARD)
        .replace("llmprint-v5-pooled-claude-r1", "llmprint-v6-multilayer-claude-r1")
        .replace('variant="V5"', 'variant="V6"')
        .replace("Unexpected V5", "Unexpected V6")
    )
    left = source.index("def infer(texts):")
    right = source.index("probs = infer(", left)
    source = (
        source[:left]
        + """layer_spec = spec_from_file_location("v6_fingerprinting", v5_root / "fingerprinting.py")
layer_module = module_from_spec(layer_spec)
layer_spec.loader.exec_module(layer_module)
encoder = layer_module.FingerprintEncoder(deploy.checkpoint, profile, deploy.threads)

def infer(texts):
    deploy.encoder = encoder
    base = module.predict(deploy, texts, root / "luar", head, specialist, manifest, profile)
    with np.load(v5_root / "pooled_claude.npz") as weights, profile.stage("multilayer_specialist"):
        corrected = pooled.correct(base, pooled.pooled_specialist(encoder.fingerprints, weights), v5["within_claude_mix"])
        return layer_module.correct_google(corrected, encoder.fingerprints, weights)

"""
        + source[right:]
    )
    body.source = source.replace(
        "from llmprint.inference.deploy_v22 import Encoder\n", ""
    )
    for cell in book.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbformat.validate(book)
    nbformat.write(book, path)


def run(remote: bool, score: bool) -> None:
    gate()
    state = json.loads(STATE.read_text())
    pin = prepare(state)
    paths = {
        "V6diag": Path("kaggle/debug_v6_multilayer.ipynb"),
        "V6": Path("kaggle/submission_v6_multilayer.ipynb"),
    }
    for kind, path in paths.items():
        notebook(path, state, pin, kind == "V6diag")
    if not (remote or score):
        return
    if not re.search(
        rf"(?m)^[ \t]*(?:- )?username: {re.escape(OWNER)}[ \t]*$",
        kaggle("config", "view"),
    ):
        raise RuntimeError("Unexpected Kaggle user")
    if package(state, RELEASE, SHARD, SLUG) != pin:
        raise ValueError("V6 manifest changed during upload")
    for kind, path in paths.items():
        suffix = "diagnostic" if kind == "V6diag" else "cpu"
        CONFIG["notebooks"][kind] = {"source": path.name, "shards": [*PIN_NAMES, SHARD]}
        state["notebooks"].setdefault(
            kind,
            {
                "ref": f"{OWNER}/{SLUG}-{suffix}",
                "accelerator": "CPU",
                "status": "CPU_FALLBACK_READY",
            },
        )
        save(state)
        record = remote_notebook(kind, state, force_cpu=True)
        if kind == "V6diag":
            path = Path(record["outputs"])
            kaggle(
                "kernels",
                "output",
                f"{record['ref']}/{record['version']}",
                "-p",
                str(path),
                "--file-pattern",
                r"diagnostic_100\.parquet$|diagnostic_result\.json$",
            )
            measures = json.loads((path / "diagnostic_result.json").read_text())
            if (
                measures["rows"] != 100
                or len(pd.read_parquet(path / "diagnostic_100.parquet")) != 100
            ):
                raise ValueError(
                    "V6 Kaggle diagnostic did not validate the independent 100-row batch"
                )
            (REPORT / "kaggle_diagnostic.json").write_text(
                json.dumps(measures, indent=2)
            )
    record["release_name"] = "LLMPrint V6 multi-layer Claude specialist"
    save(state)
    if score:
        submit("V6", record, state)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--remote", action="store_true")
    cli.add_argument("--submit", action="store_true")
    options = cli.parse_args()
    run(options.remote, options.submit)
