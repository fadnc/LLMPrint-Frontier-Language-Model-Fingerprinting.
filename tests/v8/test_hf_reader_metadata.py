"""Offline metadata and checksum checks for the Hugging Face reader."""

import json

import pytest

from llmprint.v8.readers.hf_sequence_classifier import HFSequenceClassifierReader


def _write_config(path):
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"id2label": {"0": "b", "1": "a"}}), encoding="utf-8"
    )


def test_reader_uses_config_class_order(tmp_path):
    model_path = tmp_path / "model"
    _write_config(model_path)
    reader = HFSequenceClassifierReader(
        identifier="test-reader",
        artifact_version="test-v1",
        model_path=model_path,
        batch_size=2,
        max_length=32,
        device="cpu",
    )
    assert reader.metadata.class_order == ("b", "a")


def test_reader_rejects_unexpected_checksum_before_model_load(tmp_path):
    model_path = tmp_path / "model"
    _write_config(model_path)
    (model_path / "weights.safetensors").write_bytes(b"test")
    reader = HFSequenceClassifierReader(
        identifier="test-reader",
        artifact_version="test-v1",
        model_path=model_path,
        batch_size=2,
        max_length=32,
        device="cpu",
        expected_sha256={"weights.safetensors": "0" * 64},
    )
    with pytest.raises(ValueError, match="Unexpected artifact checksum"):
        reader.load()
    assert reader.model is None
