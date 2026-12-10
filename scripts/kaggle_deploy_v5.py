"""Stage and verify the pooled V5 specialist with the pinned V4 notebook stack."""

import argparse
import ast
import json
import re
import shutil
from pathlib import Path

import nbformat
import pandas as pd
import yaml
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
from kaggle_deploy_v4 import generate

REPORT = Path("reports/v5")
ROOT = Path("artifacts/v5/release")
SLUG = "llmprint-v5-pooled-claude"
SHARD = "v5head"


def verify_research() -> None:
    gates = yaml.safe_load(Path("configs/v5/deployment.yaml").read_text())
    primary = []
    for suffix in ("", "_topic", "_103", "_271"):
        grouped = pd.read_csv(
            REPORT / f"neural_adaptation_results{suffix}.csv"
        ).set_index("adaptation")
        delta = (
            grouped.at["pooled", "balanced_accuracy"]
            - grouped.at["same_rows_V4", "balanced_accuracy"]
        )
        if suffix == "" and grouped.at["pooled", "lower"] <= 0:
            raise ValueError("V5 original grouped paired gate failed")
        if suffix == "_topic" and delta <= 0:
            raise ValueError("V5 held-topic gate failed")
        primary.append(delta)
        measures = pd.read_csv(REPORT / f"neural_adaptation_length{suffix}.csv")
        lengths = measures.pivot(
            index="stratum", columns="model", values="balanced_accuracy"
        )
        primary.extend(lengths.pooled - lengths.same_rows_V4)
    if min(primary) < -gates["maximum_primary_environment_degradation"]:
        raise ValueError(f"V5 primary environment degraded by {min(primary):.4f}")
    external = json.loads((REPORT / "candidate_external_claude.json").read_text())
    if external["candidate_conditional_ba"] - external["v4_conditional_ba"] < -0.01:
        raise ValueError("V5 conditional external BA degraded")
    invariant = json.loads((REPORT / "candidate_invariance.json").read_text())
    if (
        invariant["cpu_gpu_label_agreement"] != invariant["rows"]
        or invariant["max_absolute_probability_change"] > 1e-5
    ):
        raise ValueError("V5 CPU/GPU parity or independence check failed")
    for rows in (3, 100, 1000, 4000, 6000):
        bench = json.loads((REPORT / f"candidate_benchmark_{rows}.json").read_text())
        if bench["rows"] != rows:
            raise ValueError(f"Missing verified rehearsal of {rows} rows")


def build_manifest(state: dict) -> str:
    ROOT.mkdir(parents=True, exist_ok=True)
    files = {
        "pooled.py": Path("src/llmprint/v5/pooled.py"),
        "pooled_claude.npz": Path("artifacts/v5/candidate/pooled_claude.npz"),
    }
    for target, source in files.items():
        shutil.copyfile(source, ROOT / target)
    manifest = {
        "release": "llmprint-v5-pooled-claude-r1",
        "files": {name: digest(path.read_bytes()) for name, path in files.items()},
        "models": {},
        "v4_release_pins": {
            name: state["datasets"][name]["manifest_sha256"]
            for name in ("lexical", "neural", "v4head", "claudehead")
        },
        "official_training_sha256": "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707",
        "external_training_source": "https://www.kaggle.com/datasets/kaanefekeles/ntl-claude-api-generations",
        "external_training_license": "CC0-1.0",
        "within_claude_mix": 0.30,
    }
    path = ROOT / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return digest(path.read_bytes())


def notebook(path: Path, state: dict, pin: str, diagnostic: bool) -> None:
    generate(
        path,
        state["datasets"]["v4head"]["manifest_sha256"],
        state["datasets"]["claudehead"]["manifest_sha256"],
        diagnostic,
    )
    book = nbformat.read(path, as_version=4)
    book.cells[0].source = "# V5 independent pooled Claude specialist"
    setup = book.cells[1]
    setup.source = setup.source.replace(
        "for key, root in roots.items():",
        f"PINS['{SHARD}'] = '{pin}'\nroots['{SHARD}'] = Path('artifacts/v5/release')\nfor key, root in roots.items():",
    ).replace("notebook_runs/V4", "notebook_runs/V5")
    body = book.cells[-1]
    body.source = body.source.replace('variant="V4"', 'variant="V5"')
    body.source = body.source.replace(
        'probs = module.predict(deploy, test.text.tolist(), root / "luar", head, specialist, manifest, profile)',
        """import numpy as np
from llmprint.inference.deploy_v22 import Encoder

v5_root = roots["v5head"]
v5 = json.loads((v5_root / "manifest.json").read_text())
if v5["release"] != "llmprint-v5-pooled-claude-r1":
    raise ValueError("Unexpected V5 release")
for name, expected in v5["files"].items():
    with (v5_root / name).open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Unverified V5 file {name}")
for name, expected in v5["v4_release_pins"].items():
    if PINS[name] != expected:
        raise ValueError(f"Wrong V4 input pin for {name}")
print(json.dumps(v5, sort_keys=True), flush=True)
pooled_spec = spec_from_file_location("v5_pooled", v5_root / "pooled.py")
pooled = module_from_spec(pooled_spec)
pooled_spec.loader.exec_module(pooled)

def infer(texts):
    captured = []
    class RecordingEncoder(Encoder):
        def encode(self, texts, profile):
            vectors = super().encode(texts, profile)
            captured.append(vectors)
            return vectors

    deploy.encoder = RecordingEncoder(deploy.checkpoint, profile, deploy.threads)
    base = module.predict(deploy, texts, root / "luar", head, specialist, manifest, profile)
    with np.load(v5_root / "pooled_claude.npz") as weights, profile.stage("pooled_specialist"):
        return pooled.correct(base, pooled.pooled_specialist(captured[0], weights), v5["within_claude_mix"])

probs = infer(test.text.tolist())""",
    ).replace(
        'extra = module.predict(deploy, sample.text.tolist(), root / "luar", head, specialist, manifest, profile)',
        "extra = infer(sample.text.tolist())",
    )
    for cell in book.cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nbformat.validate(book)
    nbformat.write(book, path)


def run(remote: bool, score: bool) -> None:
    state = json.loads(STATE.read_text())
    production = Path("kaggle/submission_v5_pooled_claude.ipynb")
    diagnostic = Path("kaggle/debug_v5_pooled_claude.ipynb")
    pin = build_manifest(state)
    notebook(production, state, pin, False)
    notebook(diagnostic, state, pin, True)
    if not (remote or score):
        return
    verify_research()
    account = kaggle("config", "view")
    if not re.search(
        rf"(?m)^[ \t]*(?:- )?username: {re.escape(OWNER)}[ \t]*$", account
    ):
        raise RuntimeError("Unexpected Kaggle account")
    try:
        remote_pin = package(state, ROOT, SHARD, SLUG)
    except RuntimeError as error:
        if "403" not in str(error) or f"{OWNER}/{SLUG}" not in kaggle(
            "datasets", "list", "--mine", "-s", SLUG
        ):
            raise
        # Status can lag creation. A second call reuses a listed private dataset.
        from time import sleep

        sleep(15)
        remote_pin = package(state, ROOT, SHARD, SLUG)
    if remote_pin != pin:
        raise ValueError("V5 manifest changed during upload")
    records = {}
    for kind, path, label in (
        ("V5diag", diagnostic, "diagnostic"),
        ("V5", production, "cpu"),
    ):
        CONFIG["notebooks"][kind] = {
            "source": path.name,
            "shards": ["lexical", "neural", "v4head", "claudehead", SHARD],
        }
        state["notebooks"].setdefault(
            kind,
            {
                "ref": f"{OWNER}/{SLUG}-{label}",
                "accelerator": "CPU",
                "status": "CPU_FALLBACK_READY",
            },
        )
        save(state)
        record = remote_notebook(kind, state, force_cpu=True)
        records[kind] = record
        if kind == "V5diag":
            folder = Path(record["outputs"])
            pinned = f"{record['ref']}/{record['version']}"
            kaggle(
                "kernels",
                "output",
                pinned,
                "-p",
                str(folder),
                "--file-pattern",
                r"diagnostic_100\.parquet$|diagnostic_result\.json$|runtime_profile\.csv$",
            )
            measured = json.loads((folder / "diagnostic_result.json").read_text())
            if (
                measured["rows"] != 100
                or len(pd.read_parquet(folder / "diagnostic_100.parquet")) != 100
            ):
                raise ValueError("Kaggle diagnostic did not validate 100 rows")
            (REPORT / "kaggle_cpu_diagnostic.json").write_text(
                json.dumps(measured, indent=2) + "\n"
            )
    records["V5"]["release_name"] = "LLMPrint V5 pooled neural Claude specialist"
    save(state)
    if score:
        submit("V5", records["V5"], state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    run(args.remote, args.submit)
