"""V2 data and probability safeguards."""

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from llmprint.data.v2 import exact_model, normalized, overlaps
from llmprint.evaluation.v2 import aggregate
from llmprint.features.v2 import StyleNeighborhood, neighborhood
from llmprint.inference.context import rerank
from llmprint.training.v2 import external_rows


def test_external_gate_and_exact_versions():
    assert exact_model("ZHIPU/GLM-5.3-Flash") == "glm-5.3-flash"
    assert exact_model("qwen3.8-max-0902") is None
    frame = pd.DataFrame({"eligibility_status": ["unverified_public_distribution"]})
    with pytest.raises(ValueError, match="Unverified"):
        external_rows(frame, 100, "external_all", {}, 42)
    frame = frame.assign(
        eligibility_status="external_verified", related_to_official_risk=True
    )
    with pytest.raises(ValueError, match="ancestry"):
        external_rows(frame, 100, "external_all", {}, 42)


def test_duplicate_screen():
    first = "An em dash — and a recurring phrase about stars in the desert night."
    assert normalized("  Aa\tＢ ") == "aa b"
    values = [first, first.replace("stars", "star"), "very different shuffled words"]
    assert overlaps(values, [first], 0.75).tolist() == [True, True, False]


def test_neighbor_uses_no_self_edges():
    matrix = csr_matrix(np.asarray([[1, 0], [0.95, 0.05], [0, 1]], dtype=np.float32))
    graph = neighborhood(matrix, k=2)
    assert np.all(graph.diagonal() == 0)
    assert graph[0, 1] > graph[0, 2]
    assert neighborhood(matrix[:1]).nnz == 0
    texts = [
        "Alpha beta, a first passage.",
        "Alpha beta — a second passage.",
        "Alpha beta on the other hand.",
    ]
    model = StyleNeighborhood().fit(texts)
    one = model.transform(texts[:1])
    assert np.isfinite(one).all()
    assert np.all(one[:, one.shape[1] // 3 :] == 0)


def test_ensemble_normalization():
    p = np.array([[0.2, 0.3, 0.5]])
    q = np.array([[0.7, 0.1, 0.2]])
    for method in ("arithmetic", "geometric", "rank"):
        result = aggregate([p, q], method)
        assert result.shape == p.shape
        np.testing.assert_allclose(result.sum(axis=1), 1.0)


def test_reranker_accepts_partial_batches():
    p = np.array([[0.7, 0.2, 0.1], [0.8, 0.1, 0.1]])
    graph = csr_matrix([[0.0, 1.0], [1.0, 0.0]])
    corrected = rerank(p, graph)
    np.testing.assert_allclose(corrected.sum(axis=1), 1)
    assert np.all(corrected > 0)
    assert np.all(corrected[:, 0] < p[:, 0])
    np.testing.assert_allclose(rerank(p[:1], csr_matrix((1, 1))), p[:1])
