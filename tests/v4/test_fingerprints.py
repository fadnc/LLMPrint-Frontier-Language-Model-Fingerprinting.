import numpy as np
from scipy.sparse import csr_matrix

from llmprint.inference.augment_v3 import residual, weighted_geometric
from llmprint.v4.fingerprints import fingerprints


def test_fixed_fingerprints_preserve_structure():
    plain = fingerprints("First. However, this might work.")
    formatted = fingerprints("First.\n\n# However, this might work.")
    assert formatted["style"]["paragraph_count"] == 2
    assert formatted["style"]["markdown_headings"] == 1
    assert plain["discourse"]["however"] > 0
    assert plain["discourse"]["might"] > 0


def test_isolated_rows_keep_raw_embeddings():
    raw = np.arange(6, dtype=float).reshape(2, 3)
    np.testing.assert_array_equal(residual(raw, csr_matrix((2, 2)), 1.0), raw)


def test_geometric_blend_is_row_independent():
    base = np.array([[0.1, 0.9], [0.4, 0.6]])
    extra = np.array([[0.7, 0.3], [0.9, 0.1]])
    combined = weighted_geometric(base, extra, 0.2)
    np.testing.assert_allclose(
        combined[:1], weighted_geometric(base[:1], extra[:1], 0.2)
    )
    np.testing.assert_allclose(combined.sum(1), 1)
