"""Safe loader for the pinned public ATLAS Qwen3-8B adapter artifact."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from llmprint.v9.ensemble import validate_probabilities

ATLAS_BUNDLE_SHA256 = (
    "48f8d7e82bf0b12f9414a314f695216e31b5f4854b5091248d1015b98d9743de"
)
ATLAS_CHECKPOINT_SHA256 = (
    "b2e226b926fe660b6bcee42b0437c8dcd01f5bfbb9fd6f5290338faef45c6c36"
)


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class AtlasReader:
    """Run the reviewed ATLAS package using local, pinned Kaggle inputs only."""

    def __init__(
        self,
        *,
        package_root: Path,
        base_model_root: Path,
        expected_labels: list[str],
        expected_base_revision: str = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        batch_size: int = 1,
    ) -> None:
        self.package_root = Path(package_root)
        self.base_model_root = Path(base_model_root)
        self.expected_labels = list(expected_labels)
        self.expected_base_revision = expected_base_revision
        self.batch_size = batch_size
        self.class_labels: list[str] = []
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.config: dict[str, Any] | None = None
        self.load_seconds: float | None = None

    def _verify_package(self) -> dict[str, Any]:
        """Check package manifests and safe tensor weights before importing code."""
        bundle_path = self.package_root / "atlas_bundle.json"
        checkpoint_path = self.package_root / "checkpoint.json"
        if sha256_file(bundle_path) != ATLAS_BUNDLE_SHA256:
            raise ValueError("Unexpected ATLAS bundle metadata checksum")
        if sha256_file(checkpoint_path) != ATLAS_CHECKPOINT_SHA256:
            raise ValueError("Unexpected ATLAS checkpoint manifest checksum")
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        cfg = bundle["training_config"]
        if set(bundle["labels"]) != set(self.expected_labels):
            raise ValueError("ATLAS and requested taxonomies differ")
        self.class_labels = list(bundle["labels"])
        if cfg["base_revision"] != self.expected_base_revision:
            raise ValueError("Unexpected ATLAS base model revision")
        if checkpoint.get("train_sha256") != (
            "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
        ):
            raise ValueError("ATLAS checkpoint does not identify the official train file")
        if bundle.get("files", {}).get("checkpoint.json") != ATLAS_CHECKPOINT_SHA256:
            raise ValueError("ATLAS bundle and checkpoint manifest disagree")
        for relative, expected in bundle["files"].items():
            path = self.package_root / relative
            if not path.is_file():
                raise FileNotFoundError(f"Missing ATLAS package file: {relative}")
            if sha256_file(path) != expected:
                raise ValueError(f"ATLAS package checksum mismatch: {relative}")
        return cfg

    def load(self) -> None:
        """Verify hashes, then load the packaged implementation and adapter."""
        if self.model is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("ATLAS inference requires CUDA")
        config_path = self.base_model_root / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing Qwen base config: {config_path}")
        base_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            base_cfg.get("model_type") != "qwen3"
            or base_cfg.get("hidden_size") != 4096
            or base_cfg.get("num_hidden_layers") != 36
        ):
            raise ValueError("Mounted base is not the pinned Qwen3-8B architecture")
        cfg = self._verify_package()
        if str(self.package_root) not in sys.path:
            sys.path.insert(0, str(self.package_root))
        package = importlib.import_module("ntl_atlas.model")
        from safetensors.torch import load_file

        started = time.perf_counter()
        model, tokenizer = package.load_model(
            str(self.base_model_root),
            self.class_labels,
            cfg,
            device="auto",
        )
        model.load_trainable(
            load_file(str(self.package_root / "adapters.safetensors"))
        )
        model.eval()
        tokenizer.padding_side = "right"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.model = model
        self.tokenizer = tokenizer
        self.config = cfg
        self.load_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return class-aligned ATLAS probabilities for independent passages."""
        if self.model is None or self.tokenizer is None or self.config is None:
            raise RuntimeError("Call load() before prediction")
        if not texts:
            return np.empty((0, len(self.class_labels)), dtype=np.float64)
        tokenized = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=int(self.config["max_length"]),
        )["input_ids"]
        order = np.argsort([len(tokens) for tokens in tokenized], kind="stable")
        answer = np.zeros(
            (len(tokenized), len(self.class_labels)), dtype=np.float32
        )
        for start in range(0, len(order), self.batch_size):
            indices = order[start : start + self.batch_size]
            batch = self.tokenizer.pad(
                {"input_ids": [tokenized[int(i)] for i in indices]},
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            probabilities, _ = self.model.score(
                batch["input_ids"], batch["attention_mask"], source_chunk=1
            )
            answer[indices] = probabilities.cpu().numpy()
        return validate_probabilities(
            answer, rows=len(texts), classes=len(self.class_labels)
        )

    def unload(self) -> None:
        """Release the model and cached tensors before the next reader."""
        self.tokenizer = None
        self.config = None
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
