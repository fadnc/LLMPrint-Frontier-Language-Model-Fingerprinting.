"""Build V9-B and V9-C from the pinned V7/V9 notebook implementations."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V8A = ROOT / "kaggle" / "v8a" / "submission_v8a.ipynb"
V9A = ROOT / "kaggle" / "v9a" / "submission_v9a.ipynb"
ENCODER_MANIFEST = ROOT / "research" / "v8" / "kaggle_output" / "v8_encoder_manifest.json"


def code_cell(source: str, cell_id: str) -> dict[str, object]:
    """Create a clean notebook code cell."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _deberta_cell(hashes: dict[str, str], weight: float = 0.10) -> str:
    """Return verified DeBERTa inference, class alignment and fusion source."""
    expected = json.dumps(hashes, sort_keys=True)
    return f'''# Sequential DeBERTa-v3-large reader; artifact hashes pinned to V8 diagnostics.
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import transformers

DEB_ROOT_CANDIDATES = [
    Path("/kaggle/input/ntl-two-stage-encoders/desklib"),
    Path("/kaggle/input/datasets/nuridudak/ntl-two-stage-encoders/desklib"),
]
DEB_ROOTS = [
    p for p in DEB_ROOT_CANDIDATES
    if (p / "model.safetensors").is_file() and (p / "config.json").is_file()
]
assert len(DEB_ROOTS) == 1, f"Expected one DeBERTa mount, found {{DEB_ROOTS}}"
DEB_ROOT = DEB_ROOTS[0]
DEB_EXPECTED = {expected}
DEB_ACTUAL = {{name: sha256(DEB_ROOT / name) for name in DEB_EXPECTED}}
assert DEB_ACTUAL == DEB_EXPECTED, f"Unexpected DeBERTa artifact: {{DEB_ACTUAL}}"
deb_config = json.loads((DEB_ROOT / "config.json").read_text(encoding="utf-8"))
deb_labels = [deb_config["id2label"][str(i)] for i in range(18)]
assert len(set(deb_labels)) == 18 and set(deb_labels) == set(LABELS)
deb_started = time.perf_counter()
deb_tokenizer = AutoTokenizer.from_pretrained(str(DEB_ROOT), local_files_only=True)
deb_model = AutoModelForSequenceClassification.from_pretrained(
    str(DEB_ROOT), dtype=torch.float32, local_files_only=True
).to("cuda:0").eval()
deb_load_seconds = time.perf_counter() - deb_started
deb_ids = deb_tokenizer(
    test.text.fillna("").astype(str).tolist(), truncation=True, max_length=512
)["input_ids"]
deb_order = np.argsort([len(item) for item in deb_ids], kind="stable")
deb_logits = np.zeros((len(deb_ids), len(deb_labels)), dtype=np.float32)
torch.cuda.reset_peak_memory_stats(0)
deb_infer_started = time.perf_counter()
with torch.inference_mode():
    for deb_start in range(0, len(deb_order), 32):
        deb_pos = deb_order[deb_start:deb_start + 32]
        deb_batch = deb_tokenizer.pad(
            {{"input_ids": [deb_ids[int(i)] for i in deb_pos]}},
            return_tensors="pt",
        ).to("cuda:0")
        with torch.autocast("cuda", dtype=torch.float16):
            deb_out = deb_model(**deb_batch).logits.float()
        assert torch.isfinite(deb_out).all(), "DeBERTa produced non-finite logits"
        deb_logits[deb_pos] = deb_out.cpu().numpy()
        del deb_batch, deb_out
deb_predict_seconds = time.perf_counter() - deb_infer_started
deb_p_src = softmax(deb_logits.astype(np.float64), axis=1)
deb_p = deb_p_src[:, [deb_labels.index(label) for label in LABELS]]
assert deb_p.shape == (len(test), K) and np.isfinite(deb_p).all()
assert np.allclose(deb_p.sum(axis=1), 1.0, atol=1e-5)
LOGIT += {weight:.2f} * np.log(np.clip(deb_p, 1e-9, 1.0))
ARTIFACT_MANIFEST["deberta"] = {{
    "dataset": "nuridudak/ntl-two-stage-encoders",
    "reader": "desklib/ai-text-detector-v1.01 fine-tuned 18-class head",
    "artifact_sha256": DEB_ACTUAL,
    "class_order": deb_labels,
    "weight": {weight:.2f},
    "load_seconds": deb_load_seconds,
    "inference_seconds": deb_predict_seconds,
    "transformers": transformers.__version__,
}}
print("DEBERTA_STAGE", json.dumps(ARTIFACT_MANIFEST["deberta"], sort_keys=True), flush=True)
del deb_model, deb_tokenizer, deb_ids, deb_logits, deb_p_src, deb_p
gc.collect()
torch.cuda.empty_cache()
'''


def _header(notebook: dict[str, object], title: str, track_note: str) -> None:
    cells = notebook["cells"]
    assert isinstance(cells, list)
    text = "".join(cells[0]["source"])
    text = text.replace("# LLMPrint V8-A V7 Qwen plus ModernBERT", title)
    text += "\n\n" + track_note + "\n"
    cells[0]["source"] = text.splitlines(keepends=True)


def _metadata(
    slug: str, title: str, code: str, *, include_atlas: bool
) -> dict[str, object]:
    source = json.loads(
        (ROOT / "kaggle" / "v7_twostage" / "kernel-metadata.json").read_text(
            encoding="utf-8"
        )
    )
    source.update(
        {
            "id": f"fad1928/{slug}",
            "title": title,
            "code_file": code,
            "dataset_sources": [
                "nishantdahal/ntl-two-stage-lora",
                "nuridudak/ntl-two-stage-encoders",
                *(["josephadamski91/ntl-atlas-qwen3-8b-v1"] if include_atlas else []),
            ],
            "competition_sources": ["name-that-llm"],
        }
    )
    return source


def build() -> None:
    """Generate B (V7+encoders) and C (V7+ATLAS+encoders)."""
    manifest = json.loads(ENCODER_MANIFEST.read_text(encoding="utf-8"))
    readers = {item["identifier"]: item for item in manifest["readers"]}
    deberta_hashes = readers["desklib_deberta_large"]["artifact_sha256"]

    # B reuses the V8 validated V7+ModernBERT path and adds DeBERTa before
    # the existing final calibration/output cell.
    b = json.loads(V8A.read_text(encoding="utf-8"))
    _header(
        b,
        "# LLMPrint V9-B V7 plus ModernBERT and DeBERTa",
        "V9-B is an exploratory fixed log-probability blend: V7=1.0, "
        "ModernBERT=0.25, DeBERTa=0.10. Encoder package is Apache-2.0; its "
        "publisher reports a 45-source external pool. Source-level training "
        "rights are not independently established, and this candidate makes "
        "no OOF or accuracy claim. Attribution and limitations are recorded "
        "in reports/v9/encoder_rights_review.md.",
    )
    b["cells"][1]["source"] = "".join(b["cells"][1]["source"]).replace(
        "llmprint-v8a-v7-qwen-modernbert-r1", "llmprint-v9b-v7-encoders-r1"
    ).replace("RELEASE='llmprint-v8a-v7-qwen-modernbert-r1'", "RELEASE='llmprint-v9b-v7-encoders-r1'").splitlines(keepends=True)
    b["cells"].insert(10, code_cell(_deberta_cell(deberta_hashes), "v9b-deberta-reader"))
    # Update the execution manifest release and expose the extra dependency.
    out = ROOT / "kaggle" / "v9b"
    out.mkdir(parents=True, exist_ok=True)
    (out / "submission_v9b.ipynb").write_text(json.dumps(b, indent=1), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(
        json.dumps(
            _metadata(
                "llmprint-v9b-v7-encoders",
                "LLMPrint V9B V7 Encoders",
                "submission_v9b.ipynb",
                include_atlas=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    # C starts from V9-A. Encoder log probabilities enter the original V7
    # weighted logit stack before V7's unchanged calibration; then ATLAS
    # receives the predefined 0.20 arithmetic share.
    c = json.loads(V9A.read_text(encoding="utf-8"))
    c.setdefault("metadata", {}).setdefault("kaggle", {})["dataSources"] = [
        {"sourceType": "competition", "sourceId": "name-that-llm"},
        {"sourceType": "datasetVersion", "sourceId": "nishantdahal/ntl-two-stage-lora/1"},
        {"sourceType": "datasetVersion", "sourceId": "nuridudak/ntl-two-stage-encoders/1"},
        {"sourceType": "datasetVersion", "sourceId": "josephadamski91/ntl-atlas-qwen3-8b-v1/1"},
        {"sourceType": "modelInstanceVersion", "sourceId": "qwen-lm/qwen-3/Transformers/8b-base/1"},
        {"sourceType": "modelInstanceVersion", "sourceId": "qwen-lm/qwen-3/Transformers/14b-base/1"},
    ]
    _header(
        c,
        "# LLMPrint V9-C V7 plus ATLAS, ModernBERT and DeBERTa",
        "V9-C retains the V9-A 0.80/0.20 arithmetic V7-stack/ATLAS blend and "
        "adds fixed log-probability weights ModernBERT=0.25 and DeBERTa=0.10 "
        "to the V7 stack before its unchanged calibration. Weights are "
        "exploratory, not fitted to V7-aligned OOF predictions. Encoder data "
        "provenance limitations are documented in the V9 rights review.",
    )
    c["cells"][1]["source"] = "".join(c["cells"][1]["source"]).replace(
        "llmprint-v9a-v7-atlas-r1", "llmprint-v9c-v7-atlas-encoders-r1"
    ).splitlines(keepends=True)
    # Reuse the exact ModernBERT cell from the validated V8 integration.
    modern_cell = json.loads(V8A.read_text(encoding="utf-8"))["cells"][9]
    modern_text = "".join(modern_cell["source"])
    modern_text = modern_text.replace("V8 diagnostic v1", "V8 diagnostic v1; checksum pinned in the V8 manifest")
    insert_at = next(i for i, cell in enumerate(c["cells"]) if cell.get("id") == "v9a-preserved-v7-calibration")
    c["cells"].insert(insert_at, code_cell(modern_text, "v9c-modernbert-reader"))
    c["cells"].insert(insert_at + 1, code_cell(_deberta_cell(deberta_hashes), "v9c-deberta-reader"))
    # Give the ATLAS report the exact source probabilities it receives.
    atlas_blend = next(cell for cell in c["cells"] if cell.get("id") == "v9a-atlas-blend")
    atlas_source = "".join(atlas_blend["source"]).replace(
        '"v7": 0.80, "atlas": 0.20',
        '"v7_plus_encoders": 0.80, "atlas": 0.20',
    )
    atlas_blend["source"] = atlas_source.splitlines(keepends=True)
    out = ROOT / "kaggle" / "v9c"
    out.mkdir(parents=True, exist_ok=True)
    (out / "submission_v9c.ipynb").write_text(json.dumps(c, indent=1), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(
        json.dumps(
            _metadata(
                "llmprint-v9c-v7-atlas-encoders",
                "LLMPrint V9C V7 ATLAS Encoders",
                "submission_v9c.ipynb",
                include_atlas=True,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    build()
