"""Offline Hugging Face sequence-classification reader."""

from __future__ import annotations

import gc
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llmprint.v8.readers.base import BaseReader, ReaderMetadata


class HFSequenceClassifierReader(BaseReader):
    """Load one local classifier, align its classes, and release it on demand."""

    def __init__(
        self,
        *,
        identifier: str,
        artifact_version: str,
        model_path: Path,
        batch_size: int,
        max_length: int,
        device: str = "cuda:0",
        expected_sha256: dict[str, str] | None = None,
        precision: str = "fp16_autocast",
    ) -> None:
        self.model_path = Path(model_path)
        self.batch_size = batch_size
        self.max_length = max_length
        self.expected_sha256 = expected_sha256 or {}
        self.precision = precision
        if batch_size < 1 or max_length < 1:
            raise ValueError("batch_size and max_length must be positive")
        config_path = self.model_path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        id_to_label = config.get("id2label", {})
        class_order = tuple(
            str(id_to_label.get(str(index), id_to_label.get(index, "")))
            for index in range(len(id_to_label))
        )
        if not class_order or any(not label for label in class_order):
            raise ValueError(f"Missing id2label mapping in {config_path}")
        self.metadata = ReaderMetadata(
            identifier=identifier,
            artifact_version=artifact_version,
            class_order=class_order,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            precision=precision,
        )
        self.tokenizer: Any | None = None
        self.model: Any | None = None

    def _sha256(self, path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def load(self) -> None:
        """Verify pinned files, then load model and tokenizer without network access."""
        if self.model is not None:
            raise RuntimeError(f"Reader {self.metadata.identifier} is already loaded")
        for relative_path, expected in self.expected_sha256.items():
            path = self.model_path / relative_path
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = self._sha256(path)
            if actual != expected:
                raise ValueError(
                    f"Unexpected artifact checksum for {relative_path}: {actual}"
                )
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path), dtype=torch.float32, local_files_only=True
        ).to(self.metadata.device)
        self.model.eval()
        loaded_order = tuple(
            str(self.model.config.id2label[index])
            for index in range(self.model.config.num_labels)
        )
        if loaded_order != self.metadata.class_order:
            self.unload()
            raise ValueError("Loaded model class order differs from its config.json")

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Run batched inference and return probabilities in configured class order."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError(f"Reader {self.metadata.identifier} is not loaded")
        import torch

        values = [str(text) for text in texts]
        if not values:
            return np.empty((0, len(self.metadata.class_order)), dtype=np.float32)
        tokenized = self.tokenizer(
            values, truncation=True, max_length=self.max_length, padding=False
        )["input_ids"]
        order = np.argsort([len(tokens) for tokens in tokenized], kind="stable")
        logits = np.empty(
            (len(values), len(self.metadata.class_order)), dtype=np.float32
        )
        cuda_device = str(self.metadata.device).startswith("cuda")
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                indices = order[start : start + self.batch_size]
                batch = self.tokenizer.pad(
                    {"input_ids": [tokenized[int(index)] for index in indices]},
                    return_tensors="pt",
                ).to(self.metadata.device)
                if cuda_device and self.precision == "fp16_autocast":
                    with torch.autocast("cuda", dtype=torch.float16):
                        output = self.model(**batch).logits.float()
                else:
                    output = self.model(**batch).logits.float()
                if not torch.isfinite(output).all():
                    output = self.model(**batch).logits.float()
                if not torch.isfinite(output).all():
                    raise FloatingPointError(
                        f"Reader {self.metadata.identifier} returned non-finite logits"
                    )
                logits[indices] = output.cpu().numpy()
                del batch, output
        shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities.astype(np.float32)

    def unload(self) -> None:
        """Drop model references and clear the CUDA allocator cache."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
