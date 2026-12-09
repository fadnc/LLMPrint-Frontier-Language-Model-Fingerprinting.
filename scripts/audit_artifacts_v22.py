"""Fingerprint the available V2 evidence without assuming V2.1 provenance."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def digest(path):
    """Return a SHA-256 fingerprint with bounded file reads."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


archived = Path("artifacts/v2/submissions/llmprint_v2_kaggle.zip")
notebook = Path("kaggle/submission_v2.ipynb")
recipe = Path("artifacts/v2/release/release_v2.json")
report = Path("reports/v2_2")
report.mkdir(parents=True, exist_ok=True)
with ZipFile(archived) as archive:
    entries = {}
    for name in (
        "release_v2.json",
        "v2_final.joblib",
        "src/llmprint/features/lusr.py",
        "src/llmprint/inference/v2.py",
        "src/llmprint/inference/context.py",
    ):
        with archive.open(name) as stream:
            members = hashlib.file_digest(stream, "sha256").hexdigest()
        same_checkout = digest(Path(name)) == members if Path(name).is_file() else None
        entries[name] = {"sha256": members, "matches_checkout": same_checkout}
    original_recipe = json.loads(archive.read("release_v2.json"))
    matches = original_recipe == json.loads(recipe.read_text())
result = {
    "original_notebook": {"path": notebook.as_posix(), "sha256": digest(notebook)},
    "original_zip": {
        "path": archived.as_posix(),
        "sha256": digest(archived),
        "members": entries,
    },
    "original_recipe_matches_unpacked_release": matches,
    "original_recipe": original_recipe,
    "v2_1_notebook": None,
    "v2_1_zip": None,
}
(root := Path("artifacts/v2_2")).mkdir(exist_ok=True)
result["release_manifests"] = {
    p.parent.name: digest(p) for p in sorted(root.glob("*_release/manifest.json"))
}
(report / "artifact_checksums.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print(json.dumps(result, indent=2))
