"""Build a local ZIP for a private offline Kaggle model input."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib


def package(output: Path, artifact: Path) -> None:
    """Package the source, trusted fitted bundle, and inference version record."""
    bundle = joblib.load(artifact)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(artifact, "smoke_final.joblib")
        for path in sorted(Path("src/llmprint").rglob("*.py")):
            archive.write(path, path.as_posix())
        versions = Path("reports/smoke_resource_usage.json")
        if versions.is_file():
            metadata = json.loads(versions.read_text(encoding="utf-8"))
            archive.writestr("runtime.json", json.dumps(metadata["packages"], indent=2))
        archive.writestr("selected_models.json", json.dumps(bundle["names"]))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/submissions/smoke_kaggle.zip")
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("artifacts/checkpoints/smoke_final.joblib"),
    )
    args = parser.parse_args()
    package(args.output, args.artifact)
