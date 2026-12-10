"""Historical out-of-fold baselines and batch-aware inference replay."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import read_passages
from llmprint.evaluation.smoke import read_oof
from llmprint.features.v2 import neighborhood
from llmprint.inference.augment_v3 import residual, weighted_geometric
from llmprint.inference.context import rerank, topic_vectorizer
from llmprint.inference.deploy_v22 import geometric
from llmprint.inference.smoke import aligned_probabilities

SOURCE = Path("artifacts/v2/oof_predictions")
RELEASE = Path("artifacts/v2_2")
NAMES = ("B", "C", "D", "E", "V3", "V3.1a")


def sha256(path: Path) -> str:
    """Read a digest without loading the entire artifact into memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_champion() -> dict:
    """Verify pins, packaged payloads and recorded Kaggle CPU example output."""
    state = json.loads(Path("reports/kaggle/deployment_state.json").read_text())
    record = {}
    for shard in ("lexical", "neural"):
        root = RELEASE / f"{shard}_release"
        path = root / "manifest.json"
        digest = sha256(path)
        if digest != state["datasets"][shard]["manifest_sha256"]:
            raise ValueError(f"Unexpected champion shard digest: {shard}")
        contents = json.loads(path.read_text())["sha256"]
        for name, expected in contents.items():
            if sha256(root / name) != expected:
                raise ValueError(f"Artifact digest mismatch: {name}")
        record[shard] = {"manifest_sha256": digest, "files_checked": len(contents)}
    test = read_passages(Path("data/raw/test.csv"))
    output = RELEASE / "kaggle_deploy/outputs/B-1/submission.parquet"
    saved = pd.read_parquet(output)
    if list(saved) != ["id", "model"] or not saved.id.equals(test.id):
        raise ValueError("Recorded champion output violates the ID contract")
    if not saved.model.isin(MODEL_LABELS).all():
        raise ValueError("Recorded champion output contains an unknown model")
    record["recorded_kaggle_cpu_example"] = {
        "submission": state["submissions"]["B"]["ref"],
        "rows": len(test),
        "output_sha256": sha256(output),
        "notebook_sha256": state["notebooks"]["B"]["code_sha256"],
    }
    return record


class HistoricalReplay:
    """Replay the historical heads on fold-local, text-only batch neighborhoods."""

    def __init__(self, frame: pd.DataFrame, folds: np.ndarray):
        self.frame, self.folds = frame, folds
        arrays = [
            read_oof(SOURCE / f"{name}.csv", frame, folds)[0]
            for name in ("fused-6af5c19692da", "lexical", "lusr", "contrastive")
        ]
        self.b, self.c = geometric(arrays[:3]), geometric(arrays)
        v3 = Path("artifacts/v3/oof_predictions/b_with_combined.csv")
        external = Path(
            "artifacts/v3_1a/oof_predictions/b_with_combined_external_specialist.csv"
        )
        self.expected = {
            "B": self.b,
            "C": self.c,
            "D": read_oof(
                SOURCE / "rerank_extended_geometric_strength3.csv", frame, folds
            )[0],
            "E": read_oof(SOURCE / "deployment_E_3.csv", frame, folds)[0],
            "V3": read_oof(v3, frame, folds)[0],
            "V3.1a": read_oof(external, frame, folds)[0],
        }
        # Recover the saved row-wise specialist conditional before applying it to a new batch.
        self.mask = np.array([label.startswith("claude-") for label in MODEL_LABELS])
        self.mix = 0.4
        old = self.expected["V3"][:, self.mask]
        new = self.expected["V3.1a"][:, self.mask]
        self.specialist = (new - (1 - self.mix) * old) / (
            self.mix * old.sum(1, keepdims=True)
        )
        if self.specialist.min() < -1e-10 or not np.allclose(self.specialist.sum(1), 1):
            raise ValueError("Invalid recovered Claude specialist probabilities")
        with np.load("artifacts/v2/embeddings/official_lusr.npz") as cache:
            np.testing.assert_array_equal(cache["ids"], frame.id)
            self.vectors = cache["vectors"]

    def fit_fold(self, fold: int) -> None:
        train = self.folds != fold
        self.topic = topic_vectorizer().fit(self.frame.text[train])
        train_graph = neighborhood(self.topic.transform(self.frame.text[train]))
        vectors = self.vectors[train]
        self.head = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=1500)
        ).fit(
            np.column_stack((vectors, residual(vectors, train_graph, 1.0))),
            self.frame.model[train],
        )
        self.active_fold = fold

    def predict(self, rows: np.ndarray, *, singleton: bool = False) -> dict:
        if not np.all(self.folds[rows] == self.active_fold):
            raise ValueError("A replay batch must come from one held-out fold")
        vectors = self.vectors[rows]
        if singleton:
            d, e = self.c[rows], self.b[rows]
            centered = vectors
        else:
            graph = neighborhood(self.topic.transform(self.frame.text.iloc[rows]))
            d, e = rerank(self.c[rows], graph, 3), rerank(self.b[rows], graph, 3)
            centered = residual(vectors, graph, 1.0)
        v3 = weighted_geometric(
            self.b[rows],
            aligned_probabilities(self.head, np.column_stack((vectors, centered))),
            0.25,
        )
        v31a = v3.copy()
        within = v3[:, self.mask]
        v31a[:, self.mask] = (1 - self.mix) * within + self.mix * self.specialist[
            rows
        ] * within.sum(1, keepdims=True)
        return dict(
            zip(NAMES, (self.b[rows], self.c[rows], d, e, v3, v31a), strict=True)
        )
