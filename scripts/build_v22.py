"""Prepare shared prebuilt artifacts and pin explicit notebook inputs."""

import hashlib
import json
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

import joblib
import nbformat

ROOT = Path("artifacts/v2_2")
BASE = Path("artifacts/v2/release")
SHARDS = {
    "lexical": ("fused", "lexical"),
    "neural": ("lusr", "contrastive"),
    "full": ("topic",),
}
NOTEBOOKS = {
    "A": "submission_v2a_lexical",
    "B": "submission_v2b_lusr",
    "C": "submission_v2c_independent",
    "D": "submission_v2d_full",
    "debug": "debug_v2_runtime",
}
RELEASE = "llmprint-v2.2-r1"
RECIPE = "rerank_extended_geometric_strength3"


def digest(path):
    """Hash artifacts without reading the entire file into RAM."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_slots():
    """Split existing models in the matching sklearn version."""
    current = version("scikit-learn")
    if current == "1.6.1":
        original = ROOT / "prebuilt-161.joblib"
    elif current == "1.7.1":
        original = BASE / "v2_final.joblib"
    else:
        raise RuntimeError(f"Unsupported artifact build sklearn {current}")
    bundle = joblib.load(original)
    dependencies = {p: version(p) for p in ("scikit-learn", "numpy", "scipy", "joblib")}
    for name, components in SHARDS.items():
        root = ROOT / f"{name}_release"
        slot = root / current
        slot.mkdir(parents=True, exist_ok=True)
        files = {}
        for component in components:
            fitted = (
                bundle["topic"] if component == "topic" else bundle["models"][component]
            )
            target = slot / f"{component}.joblib"
            joblib.dump(fitted, target, compress=1)
            files[component] = target.relative_to(root).as_posix()
        (slot / "build.json").write_text(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "versions": dependencies,
                    "source_sha256": digest(original),
                    "files": files,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def manifests():
    """Copy committed source, add pinned encoder, and issue shard manifests."""
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    lexical = ROOT / "lexical_release"
    for file in Path("src/llmprint").rglob("*.py"):
        origin = file.as_posix()
        data = subprocess.check_output(["git", "show", f"{revision}:{origin}"])
        out = lexical / file
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    for file in (BASE / "lusr").iterdir():
        if file.is_file():
            out = ROOT / "neural_release/lusr" / file.name
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.is_file() or digest(out) != digest(file):
                shutil.copyfile(file, out)
    pins = {}
    for name in SHARDS:
        root = ROOT / f"{name}_release"
        slots = {}
        for location in sorted(root.glob("*/build.json")):
            data = json.loads(location.read_text(encoding="utf-8"))
            slots[data["versions"]["scikit-learn"]] = {
                "build": data,
                "files": data["files"],
            }
        manifest = {
            "release": RELEASE,
            "recipe": RECIPE,
            "git_commit": revision,
            "shard": name,
            "sklearn_slots": slots,
            "sha256": {
                p.relative_to(root).as_posix(): digest(p)
                for p in sorted(root.rglob("*"))
                if p.is_file()
                and p.name != "manifest.json"
                and "__pycache__" not in p.parts
            },
        }
        out = root / "manifest.json"
        out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        pins[name] = digest(out)
    return revision, pins


def notebooks(revision, pins):
    """Emit clean notebooks with explicit, version-pinned mounts."""
    for variant, name in NOTEBOOKS.items():
        needed = (
            ("lexical",)
            if variant == "A"
            else (("lexical", "neural") if variant in {"B", "C"} else tuple(SHARDS))
        )
        local = Path("artifacts/v2_2")
        joined = {k: f"/kaggle/input/llmprint-v22-{k}/{k}_release" for k in needed}
        notebook_pins = {k: pins[k] for k in needed}
        code = f"""import hashlib
import json
import os
import sys
from pathlib import Path

THREADS = 2
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = str(THREADS)
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REVISION = {revision!r}
PINS = {notebook_pins!r}
ON_KAGGLE = Path("/kaggle/input").is_dir()
KAGGLE_RELEASES = {joined!r}
roots = {{k: Path(KAGGLE_RELEASES[k]) if ON_KAGGLE else Path({local.as_posix()!r}) / (k + "_release") for k in PINS}}
data = Path("/kaggle/input/competitions/name-that-llm") if ON_KAGGLE else Path("data/raw")
output = Path("/kaggle/working") if ON_KAGGLE else Path("artifacts/v2_2/notebook_runs/{variant}")

for key, root in roots.items():
    manifest = root / "manifest.json"
    if not manifest.is_file() or hashlib.sha256(manifest.read_bytes()).hexdigest() != PINS[key]:
        raise ValueError(f"Wrong V2.2 release manifest at {{manifest}}")
source = (roots["lexical"] / "src").resolve()
bundle = json.loads((roots["lexical"] / "manifest.json").read_text(encoding="utf-8"))
for relative, digest in bundle["sha256"].items():
    if relative.startswith("src/"):
        path = (roots["lexical"] / relative).resolve()
        if not path.is_relative_to(source) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source bytes at {{path}}")
if any(key == "llmprint" or key.startswith("llmprint.") for key in sys.modules):
    raise ImportError("Restart the kernel before importing the pinned release")
sys.path.insert(0, str(source))
print(f"Release {RELEASE} | Git {{REVISION}} | recipe {RECIPE}", flush=True)
"""
        if variant == "debug":
            run = """from llmprint.inference.diagnose_v22 import rehearsal

rehearsal(roots, REVISION, data / "train.csv", output / "v22_diagnostics", threads=THREADS)
"""
            title = "V2.2 runtime diagnosis. Run as a regular notebook. Use the official training text only."
        else:
            run = f"""from llmprint.inference.deploy_v22 import production

production(roots, {variant!r}, REVISION, data, output / "submission.parquet", threads=THREADS)
"""
            title = f"V2.2 production variant {variant}. Attach the exact release inputs in the guide."
        nbformat.write(
            nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_markdown_cell("# " + title),
                    nbformat.v4.new_code_cell(code),
                    nbformat.v4.new_code_cell(run),
                ]
            ),
            Path("kaggle") / f"{name}.ipynb",
        )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--finalize"]:
        notebooks(*manifests())
    else:
        prepare_slots()
