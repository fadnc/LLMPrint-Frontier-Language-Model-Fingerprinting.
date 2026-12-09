"""Compare pinned deployments against original V2 and the V1 output contract."""

import argparse
import json
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rows", type=int, default=100)
args = parser.parse_args()
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

root = Path("artifacts/v2_2")
roots = {k: root / f"{k}_release" for k in ("lexical", "neural", "full")}
sys.path.insert(0, str((roots["lexical"] / "src").resolve()))

import joblib
import numpy as np
import pandas as pd

from llmprint.data.official import read_passages
from llmprint.inference import v2
from llmprint.inference.deploy_v22 import Deployment, Encoder, write_predictions
from llmprint.inference.runtime_v22 import Profile

report = Path("reports/v2_2")
report.mkdir(parents=True, exist_ok=True)
profile = Profile(
    root / "diagnostics/parity_profile.csv",
    run="parity",
    threads_requested=2,
    batch_rows=args.rows,
)
legacy = Path("artifacts/v2/release")
spec = json.loads((legacy / "release_v2.json").read_text())
reference_bundle = joblib.load(legacy / "v2_final.joblib")
revision = json.loads((roots["lexical"] / "manifest.json").read_text())["git_commit"]
deploy = Deployment(roots, "D", revision, profile)
test = read_passages(Path("data/raw/test.csv"))
train = pd.read_csv("data/raw/train.csv", usecols=["text"], dtype=str)
texts = (
    test.text.tolist()
    + train.text.sample(n=args.rows - len(test), random_state=3).tolist()
)
deploy.encoder = Encoder(deploy.checkpoint, profile, 2)
vectors = deploy.encoder.encode(texts, profile)
deploy.encoder.encode = lambda *_: vectors
original = v2.encode
v2.encode = lambda *_: vectors
try:
    expected = v2.predict(spec, reference_bundle, texts, legacy)
finally:
    v2.encode = original
actual = deploy.combine(deploy.components(texts, profile), texts, "D", profile)
np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))

old_prediction = pd.read_parquet("artifacts/v2/submissions/submission.parquet")
# Check real example predictions separately because D depends on the inference batch.
p = deploy.encoder.__class__.encode(deploy.encoder, test.text.tolist(), profile)
deploy.encoder.encode = lambda *_: p
actual_examples = deploy.combine(
    deploy.components(test.text.tolist(), profile), test.text.tolist(), "D", profile
)
example_output = write_predictions(
    test, actual_examples, root / "diagnostics/parity.parquet", profile
)
pd.testing.assert_frame_equal(example_output, old_prediction)
v1 = pd.read_parquet("artifacts/submissions/submission.parquet")
pd.testing.assert_series_equal(example_output.id, v1.id)
assert tuple(example_output.columns) == tuple(v1.columns)
assert example_output.dtypes.equals(v1.dtypes)
result = {
    "rows": len(texts),
    "same_encoder_vectors_for_architecture_comparison": True,
    "max_absolute_probability_difference": float(np.abs(actual - expected).max()),
    "prediction_agreement": float(np.mean(actual.argmax(1) == expected.argmax(1))),
    "matches_archived_v2_example_predictions": True,
    "matches_v1_id_and_schema": True,
}
(report / "prediction_agreement.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print(result, flush=True)
