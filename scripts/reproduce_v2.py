"""Reproduce V1 fusion in the V2 directory without changing V1 artifacts."""

from pathlib import Path

from llmprint.training import smoke

if __name__ == "__main__":
    root = Path("artifacts/v2")
    smoke.OOF = root / "oof_predictions"
    smoke.CHECKPOINTS = root / "checkpoints"
    smoke.REGISTRY = Path("reports/v2/baseline_registry.csv")
    smoke.REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    if not smoke.REGISTRY.exists():
        header = Path("experiments/registry.csv").read_text().splitlines()[0]
        smoke.REGISTRY.write_text(header + "\n")
    root.mkdir(parents=True, exist_ok=True)
    config = root / "baseline.yaml"
    config.write_text("seed: 42\ndata_dir: data/raw\nmodels: [fused]\nthreads: 2\n")
    smoke.run(config)
