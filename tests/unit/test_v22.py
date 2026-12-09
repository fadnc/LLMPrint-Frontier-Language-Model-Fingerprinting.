"""Deployment, artifact verification, and global neighbor invariants."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, eye

from llmprint.constants import MODEL_LABELS
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank
from llmprint.inference.deploy_v22 import (
    RECIPE,
    VERSION,
    file_hash,
    geometric,
    verify,
    write_predictions,
)
from llmprint.inference.runtime_v22 import Profile


def test_global_neighbors_across_blocks():
    rng = np.random.default_rng(42)
    x = rng.random((302, 45)).astype("float32")
    x /= np.linalg.norm(x, axis=1)[:, None]
    x[-1] = x[0]
    v = csr_matrix(x)
    result = neighborhood(v)
    reference = (v @ v.T).toarray()
    np.fill_diagonal(reference, -1)
    expected = np.argpartition(reference, len(x) - 15, axis=1)[:, -15:]
    actual = result.indices.reshape(-1, 15)
    np.testing.assert_array_equal(np.sort(expected, axis=1), np.sort(actual, axis=1))
    assert result[0, 301] > 0 and result[301, 0] > 0
    assert np.all(result.diagonal() == 0)


def test_empty_uneven_and_duplicate_neighbors():
    np.testing.assert_array_equal(
        neighborhood(eye(6, format="csr", dtype="float32")).toarray(), 0
    )
    assert neighborhood(csr_matrix((0, 4))).shape == (0, 0)
    x = csr_matrix(np.array([[1, 0]] * 19 + [[0, 1]] * 2 + [[0, 0]], dtype="float32"))
    probabilities = np.random.default_rng(9).dirichlet(
        [4, 1, 0.1], size=len(x.indptr) - 1
    )
    output = rerank(probabilities, neighborhood(x), 3.0)
    np.testing.assert_allclose(output.sum(axis=1), 1.0)
    np.testing.assert_allclose(output[-1], probabilities[-1])
    assert np.isfinite(output).all() and (output > 0).all()


def test_manifest_wrong_version_and_tampered_file(tmp_path):
    model = tmp_path / "prebuilt"
    model.write_text("fitted")
    manifest = {
        "release": VERSION,
        "recipe": RECIPE,
        "shard": "lexical",
        "git_commit": "test",
        "sha256": {model.name: file_hash(model)},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    verify(tmp_path, "lexical", "test", Profile())
    with pytest.raises(ValueError, match="Unexpected artifact"):
        verify(tmp_path, "lexical", "other", Profile())
    model.write_text("tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify(tmp_path, "lexical", "test", Profile())


def test_parquet_round_trip_preserves_ids_and_order(tmp_path):
    frame = pd.DataFrame({"id": ["001", "0010", "03"], "text": ["one", "two", "three"]})
    p = np.full((3, len(MODEL_LABELS)), 0.001)
    p[[0, 1, 2], [2, 1, 0]] = 0.9
    p = geometric([p])
    result = write_predictions(frame, p, tmp_path / "submission.parquet", Profile())
    assert result.model.tolist() == [MODEL_LABELS[i] for i in (2, 1, 0)]
    pd.testing.assert_series_equal(result.id, frame.id)
