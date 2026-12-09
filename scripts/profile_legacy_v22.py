"""Profile the archived V2 cold inference path, preserving its stage order."""

import json
from pathlib import Path
from time import perf_counter

import joblib

from llmprint.data.official import read_passages
from llmprint.inference import v2
from llmprint.inference.deploy_v22 import Encoder
from llmprint.inference.runtime_v22 import Profile

root = Path("artifacts/v2/release")
profile = Profile(
    Path("artifacts/v2_2/diagnostics/legacy_profile.csv"),
    run="legacy_cold",
    threads_requested=3,
    batch_rows=3,
)
with profile.stage("legacy_joblib"):
    spec = json.loads((root / "release_v2.json").read_text())
    bundle = joblib.load(root / "v2_final.joblib")
texts = read_passages(Path("data/raw/test.csv")).text.tolist()
original = v2.encode


def instrumented(texts, checkpoint):
    """Add timers inside the uninstrumented interval of the archived encoder."""
    return Encoder(checkpoint, profile, 3).encode(texts, profile)


start = perf_counter()
v2.encode = instrumented
with profile.stage("legacy_total_profiled"):
    v2.predict(spec, bundle, texts, root)
print(f"Legacy split profile finished in {perf_counter() - start:.3f}s", flush=True)
v2.encode = original
