"""Load explicit prebuilt V2.2 release shards and predict without fitting."""

import gc
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import softmax
from threadpoolctl import threadpool_info, threadpool_limits

from llmprint.constants import MODEL_LABELS
from llmprint.data.official import read_passages
from llmprint.features.v2 import neighborhood
from llmprint.inference.context import rerank
from llmprint.inference.runtime_v22 import Profile, matrix_info
from llmprint.inference.smoke import validate_submission

VERSION = "llmprint-v2.2-r1"
RECIPE = "rerank_extended_geometric_strength3"
VARIANTS = {
    "A": ("fused", "lexical"),
    "B": ("fused", "lexical", "lusr"),
    "C": ("fused", "lexical", "lusr", "contrastive"),
    "D": ("fused", "lexical", "lusr", "contrastive"),
}
RELEASES = {
    "lexical": "lexical_release",
    "neural": "neural_release",
    "full": "full_release",
}


def file_hash(path: Path) -> str:
    """Hash large release files with bounded reads."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root: Path, shard: str, revision: str, profile: Profile) -> dict:
    """Verify the expected shard identity, recipe, source revision and file bytes."""
    with profile.stage(f"verify_{shard}"):
        path = root / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        expected = (VERSION, shard, revision, RECIPE)
        actual = tuple(
            manifest[k] for k in ("release", "shard", "git_commit", "recipe")
        )
        if actual != expected:
            raise ValueError(
                f"Unexpected artifact at {root}: expected {expected}; found {actual}"
            )
        for relative, digest in manifest["sha256"].items():
            target = (root / relative).resolve()
            if not target.is_relative_to(root.resolve()) or file_hash(target) != digest:
                raise ValueError(f"Artifact digest mismatch: {target}")
        print(f"Artifact manifest {path} SHA-256 {file_hash(path)}", flush=True)
        print(json.dumps(manifest, sort_keys=True), flush=True)
        return manifest


def check_source(root: Path) -> None:
    """Reject imports from an earlier release or installed checkout."""
    for name, module in sorted(sys.modules.items()):
        if name == "llmprint" or name.startswith("llmprint."):
            source = getattr(module, "__file__", None)
            if source is None or not Path(source).resolve().is_relative_to(
                root.resolve()
            ):
                raise ImportError(f"Wrong source for {name}: {source}; expected {root}")
            print(
                f"Source {name} {source} SHA-256 {file_hash(Path(source))}", flush=True
            )


def geometric(arrays: list[np.ndarray]) -> np.ndarray:
    """Use the original V2 geometric probability aggregation."""
    return softmax(np.log(np.clip(arrays, 1e-9, 1)).mean(axis=0), axis=1)


class Encoder:
    """Initialize the original frozen encoder once and time pre-loop operations."""

    def __init__(self, checkpoint: Path, profile: Profile, threads: int):
        with profile.stage("torch_import"):
            import torch

        profile.torch = torch
        with profile.stage("torch_config") as meta:
            torch.set_num_threads(threads)
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
            self.cuda = torch.cuda.is_available()
            profile.cuda = self.cuda
            self.device = torch.device("cuda" if self.cuda else "cpu")
            meta.update(
                device=str(self.device),
                intra=torch.get_num_threads(),
                inter=torch.get_num_interop_threads(),
            )
        with profile.stage("transformers_import"):
            import transformers

        with profile.stage("transformers_auto_classes"):
            auto_tokenizer, auto_model = (
                transformers.AutoTokenizer,
                transformers.AutoModel,
            )
        versions = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        }
        print(f"Encoder runtime {versions}", flush=True)
        with profile.stage("tokenizer_load"):
            self.tokenizer = auto_tokenizer.from_pretrained(
                checkpoint, local_files_only=True
            )
        with profile.stage("checkpoint_load"):
            self.model = auto_model.from_pretrained(
                checkpoint, local_files_only=True
            ).eval()
        with profile.stage("device_transfer"):
            dtype = torch.float16 if self.cuda else torch.float32
            self.model.to(device=self.device, dtype=dtype)
            if self.cuda:
                torch.cuda.synchronize()
        self.torch = torch

    def encode(self, texts: list[str], profile: Profile) -> np.ndarray:
        """Encode one unlabeled batch with bounded GPU batches and original pooling."""
        torch = self.torch
        profile.torch, profile.cuda = torch, self.cuda
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        with profile.stage("lusr_encode", rows=len(texts), batch_size=12) as meta:
            vectors = []
            token_slots = 0
            with torch.inference_mode():
                for start in range(0, len(texts), 12):
                    tokens = self.tokenizer(
                        texts[start : start + 12],
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    ).to(self.device)
                    token_slots += tokens.input_ids.numel()
                    hidden = self.model(**tokens).last_hidden_state.float()
                    mask = tokens.attention_mask.unsqueeze(-1)
                    vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
            matrix = np.concatenate(vectors)
            meta.update(matrix_info(matrix), token_slots=token_slots)
        return matrix


class Deployment:
    """Reuse models and the encoder across warm calls in one process."""

    def __init__(
        self,
        roots: dict[str, Path],
        variant: str,
        revision: str,
        profile: Profile,
        threads: int = 2,
    ):
        self.variant = variant
        self.threads = threads
        self.models = {}
        self.topic = None
        self.encoder = None
        self.checkpoint = None
        shards = ["lexical"]
        if variant != "A":
            shards.append("neural")
        if variant == "D":
            shards.append("full")
        version_key = version("scikit-learn")
        for shard in shards:
            directory = roots[shard]
            manifest = verify(directory, shard, revision, profile)
            slot = manifest["sklearn_slots"].get(version_key)
            if slot is None:
                raise RuntimeError(
                    f"scikit-learn {version_key} unsupported; prebuilt versions: "
                    f"{list(manifest['sklearn_slots'])}"
                )
            with profile.stage(f"load_{shard}") as meta:
                meta.update(
                    runtime={
                        name: version(name)
                        for name in (
                            "scikit-learn",
                            "numpy",
                            "scipy",
                            "joblib",
                            "pandas",
                            "pyarrow",
                            "psutil",
                        )
                    },
                    python=sys.version,
                    build=slot["build"],
                )
                for name, relative in slot["files"].items():
                    if name in VARIANTS[variant]:
                        self.models[name] = joblib.load(directory / relative)
                    elif name == "topic":
                        self.topic = joblib.load(directory / relative)
            if shard == "neural":
                self.checkpoint = directory / "lusr"
        if set(self.models) != set(VARIANTS[variant]) or (
            variant == "D" and self.topic is None
        ):
            raise ValueError("Incomplete deployment model set")
        print(
            f"Release {VERSION} | Git {revision} | recipe {RECIPE} | variant {variant}",
            flush=True,
        )

    def components(self, texts: list[str], profile: Profile) -> dict:
        """Transform and classify once per required component, in bounded blocks."""
        arrays = {}
        with threadpool_limits(limits=self.threads):
            print(f"Thread pools {json.dumps(threadpool_info())}", flush=True)
            vectors = None
            if self.checkpoint is not None:
                if self.encoder is None:
                    self.encoder = Encoder(self.checkpoint, profile, self.threads)
                vectors = self.encoder.encode(texts, profile)
            for name in VARIANTS[self.variant]:
                model = self.models[name]
                if name in {"fused", "lexical"}:
                    arrays[name] = self._lexical(name, model, texts, profile)
                else:
                    with profile.stage(
                        f"{name}_predict", **matrix_info(vectors)
                    ) as meta:
                        arrays[name] = self._aligned(model, vectors)
                        meta["output"] = matrix_info(arrays[name])
        return arrays

    @staticmethod
    def _aligned(model, data) -> np.ndarray:
        positions = {name: i for i, name in enumerate(model.classes_)}
        return model.predict_proba(data)[:, [positions[name] for name in MODEL_LABELS]]

    def _lexical(self, name, pipeline, texts, profile):
        classifier = pipeline.steps[-1][1]
        transform = pipeline[:-1]
        blocks, stats = [], {"rows": len(texts)}
        # Run the V2 pipeline stages explicitly so their transform time is visible.
        from time import perf_counter, process_time

        transform_wall = transform_cpu = predict_wall = predict_cpu = 0.0
        with profile.stage(f"{name}_predict") as meta:
            for index in range(0, len(texts), 128):
                wall, cpu = perf_counter(), process_time()
                x = transform.transform(texts[index : index + 128])
                transform_wall += perf_counter() - wall
                transform_cpu += process_time() - cpu
                stats["max_block"] = matrix_info(x)
                stats["nnz_total"] = stats.get("nnz_total", 0) + x.nnz
                wall, cpu = perf_counter(), process_time()
                blocks.append(self._aligned(classifier, x))
                predict_wall += perf_counter() - wall
                predict_cpu += process_time() - cpu
            result = np.vstack(blocks)
            meta.update(
                stats,
                transform_wall_seconds=transform_wall,
                transform_cpu_seconds=transform_cpu,
                classifier_wall_seconds=predict_wall,
                classifier_cpu_seconds=predict_cpu,
                output=matrix_info(result),
            )
        return result

    def combine(self, arrays, texts: list[str], variant: str, profile: Profile):
        """Select existing components and apply original global graph for D."""
        with profile.stage(f"aggregate_{variant}") as meta:
            probabilities = geometric([arrays[name] for name in VARIANTS[variant]])
            meta.update(matrix_info(probabilities))
        if variant == "D":
            with threadpool_limits(limits=self.threads):
                with profile.stage("topic_transform") as meta:
                    topic = csr_matrix(self.topic.transform(texts))
                    meta.update(matrix_info(topic))
                with profile.stage("global_neighbors") as meta:
                    graph = neighborhood(topic)
                    meta.update(
                        matrix_info(graph),
                        effective_nnz=int(graph.count_nonzero()),
                        similarity_block_rows=128,
                        similarity_block_columns=len(texts),
                    )
                with profile.stage("soft_rerank") as meta:
                    probabilities = rerank(probabilities, graph, 3.0)
                    meta.update(matrix_info(probabilities))
        if (
            probabilities.shape != (len(texts), len(MODEL_LABELS))
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1)
        ):
            raise ValueError("Invalid class probability matrix")
        return probabilities


def write_predictions(
    test: pd.DataFrame, probabilities, output: Path, profile: Profile
):
    """Preserve the V1 string-ID contract and verify exact Parquet readback."""
    with profile.stage("write_and_readback", rows=len(test)):
        if len(probabilities) != len(test):
            raise ValueError("Prediction count differs from test CSV")
        result = pd.DataFrame(
            {"id": test.id, "model": np.asarray(MODEL_LABELS)[probabilities.argmax(1)]}
        )
        validate_submission(result, test)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(output, index=False)
        restored = pd.read_parquet(output)
        validate_submission(restored, test)
        pd.testing.assert_frame_equal(restored, result)
        pd.testing.assert_series_equal(restored.id, test.id)
    print(f"Validated {len(result)} predictions | {output}", flush=True)
    return result


def production(roots, variant, revision, data: Path, output: Path, threads=2):
    """Execute the production entrypoint. Training data is never loaded."""
    profile = Profile(
        output.parent / "runtime_profile.csv", profile="production", variant=variant
    )
    with profile.stage("read_test"):
        test = read_passages(data / "test.csv")
        texts = test.text.tolist()
    deploy = Deployment(roots, variant, revision, profile, threads)
    check_source(roots["lexical"] / "src")
    probabilities = deploy.combine(
        deploy.components(texts, profile), texts, variant, profile
    )
    result = write_predictions(test, probabilities, output, profile)
    gc.collect()
    return result
