"""Tests for the sequential reader lifecycle and output cache."""

from collections.abc import Sequence

import numpy as np

from llmprint.v8.inference.orchestrator import run_reader
from llmprint.v8.readers.base import BaseReader, ReaderMetadata


class FakeReader(BaseReader):
    """Small deterministic reader used to verify orchestration behavior."""

    def __init__(self, *, fail: bool = False) -> None:
        self.metadata = ReaderMetadata(
            identifier="fake",
            artifact_version="test-v1",
            class_order=("b", "a"),
            device="cpu",
            batch_size=4,
            max_length=10,
            precision="float64",
        )
        self.fail = fail
        self.loaded = False
        self.unloaded = False

    def load(self) -> None:
        self.loaded = True

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if self.fail:
            raise RuntimeError("reader failure")
        return np.tile(np.array([[0.25, 0.75]]), (len(texts), 1))

    def unload(self) -> None:
        self.unloaded = True


def test_run_reader_aligns_and_persists_outputs(tmp_path):
    reader = FakeReader()
    output = tmp_path / "predictions.npz"
    probabilities, metrics = run_reader(reader, ["one", "two"], ("a", "b"), output)

    assert reader.loaded and reader.unloaded
    np.testing.assert_allclose(probabilities, [[0.75, 0.25], [0.75, 0.25]])
    assert metrics["rows"] == 2
    saved = np.load(output)
    np.testing.assert_allclose(saved["probabilities"], probabilities)
    assert saved["labels"].tolist() == ["a", "b"]
    assert saved["rows"].tolist() == [0, 1]


def test_run_reader_unloads_after_prediction_failure(tmp_path):
    reader = FakeReader(fail=True)
    try:
        run_reader(reader, ["one"], ("a", "b"), tmp_path / "unused.npz")
    except RuntimeError as error:
        assert str(error) == "reader failure"
    else:
        raise AssertionError("expected the inference error to propagate")
    assert reader.loaded and reader.unloaded
