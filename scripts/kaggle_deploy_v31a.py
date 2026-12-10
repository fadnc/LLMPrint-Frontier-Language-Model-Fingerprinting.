"""Prepare the audited Claude specialist on top of the pinned V3 notebook."""

import argparse
import json
import re
import time
from pathlib import Path

import nbformat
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
from kaggle_deploy_v3 import ENTRYPOINT as V3_NOTEBOOK
from kaggle_deploy_v3 import package

ROOT = Path("artifacts/v3_1a/release")
TARGET = Path("kaggle/submission_v31a_claude_specialist.ipynb")
SHARD = "claudehead"
SLUG = "llmprint-v31a-claude-specialist"


def write_notebook(pin):
    doc = nbformat.read(V3_NOTEBOOK, as_version=4)
    doc.cells[0].source = "# V3.1a, V3 with a screened external Claude specialist."
    setup = doc.cells[1]
    setup.source = setup.source.replace(
        "for key, root in roots.items():",
        f"PINS['claudehead'] = '{pin}'\n"
        "roots['claudehead'] = Path('/kaggle/input/llmprint-v31a-claude-specialist') if ON_KAGGLE else Path('artifacts/v3_1a/release')\n"
        "for key, root in roots.items():",
    ).replace("notebook_runs/V3", "notebook_runs/V31A")
    inference = doc.cells[-1]
    old = 'write_predictions(test, probs, output / "submission.parquet", profile)'
    inference.source = inference.source.replace('variant="V3"', 'variant="V31A"')
    inference.source = inference.source.replace(
        old,
        """import numpy as np
from threadpoolctl import threadpool_limits
from llmprint.constants import MODEL_LABELS

with threadpool_limits(limits=THREADS), profile.stage("claude_specialist"):
    claude_root = roots["claudehead"]
    claude_manifest = json.loads((claude_root / "manifest.json").read_text())
    if claude_manifest["release"] != "llmprint-v3-1a-claude-r1":
        raise ValueError("Unexpected Claude specialist release")
    claude_slot = claude_manifest["models"][version("scikit-learn")]
    claude_path = claude_root / claude_slot["file"]
    if hashlib.sha256(claude_path.read_bytes()).hexdigest() != claude_slot["sha256"]:
        raise ValueError("Unexpected Claude specialist artifact checksum")
    print(json.dumps(claude_manifest, sort_keys=True), flush=True)
    specialist = joblib.load(claude_path)
    classes = claude_manifest["claude_classes"]
    positions = [list(specialist.classes_).index(label) for label in classes]
    confidence = specialist.predict_proba(test.text.tolist())[:, positions]
    mask = [MODEL_LABELS.index(label) for label in classes]
    mass = probs[:, mask].sum(axis=1, keepdims=True)
    mix = claude_manifest["mix"]
    probs[:, mask] = (1 - mix) * probs[:, mask] + mix * confidence * mass
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0):
        raise ValueError("Invalid specialist probabilities")
write_predictions(test, probs, output / "submission.parquet", profile)""",
    )
    nbformat.write(doc, TARGET)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--wait-for-v3", action="store_true")
    args = parser.parse_args()
    pin = digest((ROOT / "manifest.json").read_bytes())
    write_notebook(pin)
    if args.local_only:
        return
    account = kaggle("config", "view")
    if not re.search(
        rf"(?m)^[ \t]*(?:- )?username: {re.escape(OWNER)}[ \t]*$", account
    ):
        raise RuntimeError("Unexpected Kaggle account")
    while True:
        state = json.loads(STATE.read_text())
        v3 = state["submissions"].get("V3", {})
        if v3.get("publicScore"):
            break
        terminal = ("COMPLETE", "ERROR", "FAILED", "CANCEL")
        if not args.wait_for_v3 or any(
            marker in v3.get("status", "") for marker in terminal
        ):
            raise RuntimeError(
                "V3 must receive a public score before the V3.1a rollout"
            )
        time.sleep(CONFIG["poll_seconds"])
    if pin != package(state, ROOT, SHARD, SLUG):
        raise ValueError("V3.1a package manifest changed")
    CONFIG["notebooks"]["V31A"] = {
        "source": TARGET.name,
        "shards": ["lexical", "neural", "v3head", SHARD],
    }
    state["notebooks"].setdefault(
        "V31A",
        {
            "ref": f"{OWNER}/{SLUG}-cpu",
            "status": "CPU_FALLBACK_READY",
            "accelerator": "CPU",
        },
    )
    save(state)
    record = remote_notebook("V31A", state, force_cpu=True)
    record["release_name"] = "LLMPrint V3.1a Claude specialist"
    save(state)
    if args.submit:
        submit("V31A", record, state)


if __name__ == "__main__":
    main()
