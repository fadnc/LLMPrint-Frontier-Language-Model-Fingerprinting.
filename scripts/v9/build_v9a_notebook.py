"""Build V9-A by adding the pinned ATLAS reader after the unchanged V7 stack."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V7_NOTEBOOK = ROOT / "kaggle" / "v7_twostage" / "submission_v7_twostage.ipynb"
ATLAS_DIAGNOSTIC = (
    ROOT / "kaggle" / "v9_atlas_diagnostic" / "diagnostic_v9_atlas.ipynb"
)
OUT = ROOT / "kaggle" / "v9a"


def _code_cell(source: str, cell_id: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build() -> None:
    """Create the private candidate from the verified V7 notebook source."""
    notebook = json.loads(V7_NOTEBOOK.read_text(encoding="utf-8"))
    diagnostic = json.loads(ATLAS_DIAGNOSTIC.read_text(encoding="utf-8"))
    final_cell_index = 9
    original_final = "".join(notebook["cells"][final_cell_index]["source"])
    split_point = "sub = pd.DataFrame({\"id\": test[\"id\"].astype(str),"
    if split_point not in original_final:
        raise ValueError("V7 output cell has changed; refuse to patch an unknown recipe")
    blend_setup, output_validation = original_final.split(split_point, 1)
    atlas_code_cell = "".join(diagnostic["cells"][2]["source"])
    if not atlas_code_cell.startswith("%%writefile /kaggle/working/v9_atlas_reader.py"):
        raise ValueError("ATLAS diagnostic no longer contains the reviewed reader source")

    intro = "".join(notebook["cells"][0]["source"])
    attribution = (
        "\n\n## V9-A ATLAS addition\n"
        "The V7 cells, feature recipe, fixed model weights, centered-twin processing, "
        "and postprocessing are preserved from the verified production notebook. "
        "After V7 produces its calibrated probability matrix, this candidate scores "
        "the same passages with Joseph Adamski's public ATLAS adapter "
        "(CC BY-SA 4.0 weights; Apache-2.0 package code; see the linked artifact and "
        "`reports/v9/atlas_artifact_review.md`) and uses the predefined arithmetic "
        "blend 0.80 V7 / 0.20 ATLAS. The adapter was trained on all official rows; "
        "this is a test-inference recipe, not an OOF result.\n"
    )
    notebook["cells"][0]["source"] = (intro + attribution).splitlines(keepends=True)

    # Keep the V7 calibration section byte-for-byte as notebook source.
    notebook["cells"][final_cell_index] = _code_cell(
        blend_setup, "v9a-preserved-v7-calibration"
    )
    module_cell = dict(diagnostic["cells"][2])
    module_cell["id"] = "v9a-atlas-reader-module"

    blend_cell = r'''import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "v9_atlas_reader", "/kaggle/working/v9_atlas_reader.py"
)
atlas_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = atlas_module
spec.loader.exec_module(atlas_module)
assert atlas_module.sha256_file(COMP_ROOT / "train.csv") == (
    "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
)

ATLAS_ROOT_CANDIDATES = [
    Path("/kaggle/input/ntl-atlas-qwen3-8b-v1/atlas_adapter/atlas_adapter"),
    Path("/kaggle/input/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1/atlas_adapter/atlas_adapter"),
]
ATLAS_ROOT_MATCHES = [p for p in ATLAS_ROOT_CANDIDATES if (p / "adapters.safetensors").is_file()]
assert len(ATLAS_ROOT_MATCHES) == 1, f"ATLAS input mount mismatch: {ATLAS_ROOT_MATCHES}"
ATLAS_ROOT = ATLAS_ROOT_MATCHES[0]
atlas_reader = atlas_module.AtlasReader(
    package_root=ATLAS_ROOT,
    base_model_root=BASE_ROOTS["8b"],
    expected_labels=LABELS,
    batch_size=1,
)
atlas_load_started = time.perf_counter()
atlas_reader.load()
atlas_load_seconds = time.perf_counter() - atlas_load_started
atlas_infer_started = time.perf_counter()
P_atlas_native = atlas_reader.predict_proba(test["text"].fillna("").astype(str).tolist())
atlas_infer_seconds = time.perf_counter() - atlas_infer_started
atlas_labels = json.loads((ATLAS_ROOT / "atlas_bundle.json").read_text(encoding="utf-8"))["labels"]
P_atlas = P_atlas_native[:, [atlas_labels.index(label) for label in LABELS]]
assert P_atlas.shape == P.shape and np.isfinite(P_atlas).all()
assert np.allclose(P_atlas.sum(axis=1), 1.0, atol=1e-5)
P_v7 = P.copy()
P = 0.80 * P_v7 + 0.20 * P_atlas
P /= P.sum(axis=1, keepdims=True)
assert np.isfinite(P).all() and np.allclose(P.sum(axis=1), 1.0, atol=1e-5)
ARTIFACT_MANIFEST["atlas"] = {
    "dataset": "josephadamski91/ntl-atlas-qwen3-8b-v1",
    "dataset_version": 1,
    "base": "qwen-lm/qwen-3/Transformers/8b-base/1",
    "base_revision": atlas_reader.expected_base_revision,
    "adapter_sha256": atlas_module.sha256_file(ATLAS_ROOT / "adapters.safetensors"),
    "blend": {"v7": 0.80, "atlas": 0.20, "method": "arithmetic"},
    "load_seconds": atlas_load_seconds,
    "inference_seconds": atlas_infer_seconds,
}
print("ATLAS_STAGE", json.dumps(ARTIFACT_MANIFEST["atlas"], sort_keys=True), flush=True)
atlas_reader.unload()
del atlas_reader, atlas_module, atlas_labels, P_atlas_native
gc.collect()
torch.cuda.empty_cache()
'''
    notebook["cells"].insert(final_cell_index + 1, module_cell)
    notebook["cells"].insert(final_cell_index + 2, _code_cell(blend_cell, "v9a-atlas-blend"))
    notebook["cells"].insert(
        final_cell_index + 3,
        _code_cell(split_point + output_validation, "v9a-validated-output"),
    )
    notebook["cells"][1]["source"] = "".join(notebook["cells"][1]["source"]).replace(
        "RELEASE='llmprint-v7-public-two-stage-qwen3-r1'",
        "RELEASE='llmprint-v9a-v7-atlas-r1'",
    ).splitlines(keepends=True)
    notebook["metadata"].setdefault("kaggle", {}).setdefault("dataSources", []).append(
        {"sourceType": "datasetVersion", "sourceId": 12657014}
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "submission_v9a.ipynb").write_text(
        json.dumps(notebook, indent=1), encoding="utf-8"
    )
    metadata_path = ROOT / "kaggle" / "v7_twostage" / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(
        {
            "id": "fad1928/llmprint-v9a-v7-atlas",
            "title": "LLMPrint V9A V7 Atlas",
            "code_file": "submission_v9a.ipynb",
            "dataset_sources": [
                "nishantdahal/ntl-two-stage-lora",
                "josephadamski91/ntl-atlas-qwen3-8b-v1",
            ],
            "competition_sources": ["name-that-llm"],
        }
    )
    (OUT / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    build()
