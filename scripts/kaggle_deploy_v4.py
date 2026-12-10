"""Validate the gated V4 release on Kaggle and submit the exact production notebook."""

import argparse
import json
import re
from pathlib import Path

import nbformat
import pandas as pd
from build_v4_release import qualified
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

ROOT = Path("artifacts/v4/release")
CLAUDE = Path("artifacts/v3_1a/release")
SLUG = "llmprint-v4-independent"
SHARD = "v4head"
REPORT = Path("reports/v4")


def generate(local, v4_pin, claude_pin, diagnostic=False):
    doc = nbformat.read("kaggle/submission_v2b_lusr.ipynb", as_version=4)
    doc.cells[0].source = "# V4 independent authorship model"
    setup = doc.cells[1]
    setup.source = setup.source.replace(
        "for key, root in roots.items():",
        f"PINS.update(v4head='{v4_pin}', claudehead='{claude_pin}')\n"
        "roots['v4head'] = Path('artifacts/v4/release')\n"
        "roots['claudehead'] = Path('artifacts/v3_1a/release')\n"
        "for key, root in roots.items():",
    ).replace("notebook_runs/B", "notebook_runs/V4")
    doc.cells[-1].source = """from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location

import joblib
import pandas as pd

from llmprint.data.official import read_passages
from llmprint.inference.deploy_v22 import Deployment, check_source, write_predictions
from llmprint.inference.runtime_v22 import Profile

root = roots["v4head"]
claude_root = roots["claudehead"]
manifest = json.loads((root / "manifest.json").read_text())
claude_manifest = json.loads((claude_root / "manifest.json").read_text())
if manifest["release"] != "llmprint-v4-independent-r1":
    raise ValueError("Unexpected V4 release")
if claude_manifest["release"] != "llmprint-v3-1a-claude-r1":
    raise ValueError("Unexpected Claude release")
slot = version("scikit-learn")
selected = manifest["models"][slot]
specialist_slot = claude_manifest["models"][slot]
for parent, name, expected in [
    *((root, name, value) for name, value in manifest["files"].items()),
    (root, selected["file"], selected["sha256"]),
    (claude_root, specialist_slot["file"], specialist_slot["sha256"]),
]:
    with (parent / name).open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Unverified release file {name}")
print("V4", json.dumps(manifest, sort_keys=True), flush=True)
print("Claude", json.dumps(claude_manifest, sort_keys=True), flush=True)
source = root / "v4_production.py"
spec = spec_from_file_location("v4_production", source)
module = module_from_spec(spec)
spec.loader.exec_module(module)
manifest.update(claude_classes=claude_manifest["claude_classes"], claude_mix=claude_manifest["mix"])
profile = Profile(output / "runtime_profile.csv", variant="V4", profile="Kaggle")
test = read_passages(data / "test.csv")
print(f"Read {len(test)} official test rows", flush=True)
deploy = Deployment(roots, "B", REVISION, profile, THREADS)
check_source(roots["lexical"] / "src")
head = joblib.load(root / selected["file"])
specialist = joblib.load(claude_root / specialist_slot["file"])
probs = module.predict(deploy, test.text.tolist(), root / "luar", head, specialist, manifest, profile)
write_predictions(test, probs, output / "submission.parquet", profile)
"""
    if diagnostic:
        doc.cells[-1].source += """
from time import perf_counter

train_text = pd.read_csv(data / "train.csv", usecols=["text"], dtype=str)
sample = train_text.sample(n=100, random_state=42).reset_index(drop=True)
sample.insert(0, "id", [f"v4-debug-{i:04d}" for i in range(len(sample))])
start = perf_counter()
extra = module.predict(deploy, sample.text.tolist(), root / "luar", head, specialist, manifest, profile)
write_predictions(sample, extra, output / "diagnostic_100.parquet", profile)
(out := output / "diagnostic_result.json").write_text(json.dumps({"rows": len(extra), "wall_seconds": perf_counter() - start}))
print(out, flush=True)
"""
    nbformat.write(doc, local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument(
        "--monitor-only",
        action="store_true",
        help="Resume a recorded V4 submission without uploading or submitting",
    )
    args = parser.parse_args()
    if not args.monitor_only:
        qualified()
    account = kaggle("config", "view")
    if not re.search(
        rf"(?m)^[ \t]*(?:- )?username: {re.escape(OWNER)}[ \t]*$", account
    ):
        raise RuntimeError("Unexpected Kaggle account")
    state = json.loads(STATE.read_text())
    if args.monitor_only:
        record = state.get("submissions", {}).get("V4", {})
        if not record.get("ref"):
            raise RuntimeError("No recorded V4 Kaggle submission ID to monitor")
        submit("V4", state["notebooks"]["V4"], state)
        return
    v4_pin = package(state, ROOT, SHARD, SLUG)
    claude_pin = digest((CLAUDE / "manifest.json").read_bytes())
    if claude_pin != state["datasets"]["claudehead"]["manifest_sha256"]:
        raise ValueError("Claude artifact differs from the verified deployment")
    source = Path("kaggle/submission_v4_independent.ipynb")
    debug = Path("kaggle/debug_v4_independent.ipynb")
    generate(source, v4_pin, claude_pin)
    generate(debug, v4_pin, claude_pin, diagnostic=True)
    shards = ["lexical", "neural", SHARD, "claudehead"]
    for kind, book, slug in (
        ("V4diag", debug, f"{SLUG}-diagnostic"),
        ("V4", source, f"{SLUG}-cpu"),
    ):
        CONFIG["notebooks"][kind] = {"source": book.name, "shards": shards}
        state["notebooks"].setdefault(
            kind,
            {
                "ref": f"{OWNER}/{slug}",
                "status": "CPU_FALLBACK_READY",
                "accelerator": "CPU",
            },
        )
        save(state)
        record = remote_notebook(kind, state, force_cpu=True)
        if kind == "V4diag":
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
            assert (
                measured["rows"]
                == len(pd.read_parquet(folder / "diagnostic_100.parquet"))
                == 100
            )
            (REPORT / "kaggle_cpu_diagnostic.json").write_text(
                json.dumps(measured, indent=2)
            )
    record["release_name"] = "LLMPrint V4 independent LUAR-Claude"
    save(state)
    if args.submit:
        gpu = pd.read_csv(REPORT / "production_gpu_benchmark.csv")
        cpu = pd.read_csv(REPORT / "production_cpu_benchmark.csv")
        if (
            set(gpu.valid_rows) != {4000, 6000}
            or cpu.invariance_max_absolute_probability_delta.max() > 1e-4
        ):
            raise RuntimeError("V4 production benchmark or invariance gate failed")
        submit("V4", record, state)


if __name__ == "__main__":
    main()
