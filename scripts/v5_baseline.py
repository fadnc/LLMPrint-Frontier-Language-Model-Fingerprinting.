"""Measure where V4 can improve, using archived prompt-disjoint predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from v4_checkpoint1 import interval, metrics

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER
from llmprint.evaluation.smoke import read_oof
from llmprint.training.v2 import load_data

OUTPUT = Path("reports/v5")
ARTIFACT = Path("artifacts/v5/predictions")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_release() -> dict:
    state = json.loads(Path("reports/kaggle/deployment_state.json").read_text())
    roots = {
        "lexical": Path("artifacts/v2_2/lexical_release"),
        "neural": Path("artifacts/v2_2/neural_release"),
        "v4head": Path("artifacts/v4/release"),
        "claudehead": Path("artifacts/v3_1a/release"),
    }
    result = {}
    for name, root in roots.items():
        manifest = root / "manifest.json"
        pin = digest(manifest)
        if pin != state["datasets"][name]["manifest_sha256"]:
            raise ValueError(f"{name} manifest differs from Kaggle release")
        specification = json.loads(manifest.read_text())
        entries = specification.get("sha256", specification.get("files", {})).copy()
        entries.update(
            {
                model["file"]: model["sha256"]
                for model in specification.get("models", {}).values()
            }
        )
        if not entries:
            raise ValueError(f"No files recorded for {name}")
        for path, checksum in entries.items():
            if digest(root / path) != checksum:
                raise ValueError(f"{name} payload mismatch for {path}")
        result[name] = {"manifest_sha256": pin, "files_checked": len(entries)}
    return result


def run() -> None:
    config = yaml.safe_load(Path("configs/v5/evaluation.yaml").read_text())
    archive = json.loads(Path("reports/v4/execution_manifest.json").read_text())
    release = verify_release()
    train_hash = digest(Path("data/raw/train.csv"))
    if train_hash != archive["train_sha256"]:
        raise ValueError("Official train file differs from V4")
    frame, folds = load_data()
    names = np.asarray(MODEL_LABELS)
    if names.tolist() != archive["class_order"]:
        raise ValueError("Class ordering differs from V4")
    y = pd.Index(names).get_indexer(frame.model)
    groups = frame.prompt_id.to_numpy()
    for fold in np.unique(folds):
        held = folds == fold
        if len(np.unique(y[held])) != len(names) or set(groups[held]) & set(
            groups[~held]
        ):
            raise ValueError(f"Invalid archived fold: {fold}")

    source = Path("artifacts/v4/predictions")
    b_path = source / "champion_b_oof.csv"
    if digest(b_path) != archive["champion_oof_sha256"]:
        raise ValueError("Archived B probabilities differ from V4")
    base, _ = read_oof(b_path, frame, folds)
    luar, _ = read_oof(source / "B_plus_luar.csv", frame, folds)
    claude, _ = read_oof(
        Path("artifacts/v3_1a/oof_predictions/b_control_external_specialist.csv"),
        frame,
        folds,
    )
    providers = np.asarray([MODEL_TO_PROVIDER[label] for label in names])
    claude_indices = providers == "Anthropic"
    np.testing.assert_allclose(
        claude[:, ~claude_indices], base[:, ~claude_indices], atol=1e-12
    )
    np.testing.assert_allclose(
        claude[:, claude_indices].sum(1), base[:, claude_indices].sum(1), atol=1e-12
    )
    p = (luar + claude) / 2
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-12)
    ranked = np.argsort(-p, axis=1, kind="stable")
    pred = ranked[:, 0]
    oracle = []
    for k in config["top_k"]:
        found = (ranked[:, :k] == y[:, None]).any(1)
        oracle.append(
            {
                "scenario": f"perfect_reranking_top_{k}",
                "accuracy": found.mean(),
                "balanced_accuracy": np.mean(
                    [found[y == c].mean() for c in range(len(names))]
                ),
            }
        )
    within = providers[y] == providers[pred]
    constrained = [
        ("known_true_provider_rerank", providers[ranked] == providers[y, None]),
    ]
    for name, allowed in constrained:
        found = ranked[np.arange(len(y)), allowed.argmax(1)] == y
        oracle.append(
            {
                "scenario": name,
                "accuracy": found.mean(),
                "balanced_accuracy": np.mean(
                    [found[y == c].mean() for c in range(len(names))]
                ),
            }
        )
    oracle.append(
        {
            "scenario": "perfect_specialists_with_correct_top1_provider",
            "accuracy": within.mean(),
            "balanced_accuracy": np.mean(
                [within[y == c].mean() for c in range(len(names))]
            ),
        }
    )
    counts = confusion_matrix(y, pred, labels=np.arange(len(names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=np.arange(len(names)), zero_division=0
    )
    per_class = pd.DataFrame(
        {
            "model": names,
            "provider": providers,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    for k in config["top_k"]:
        hit = (ranked[:, :k] == y[:, None]).any(1)
        per_class[f"top_{k}_recall"] = [hit[y == c].mean() for c in range(len(names))]
    alternative = np.where(pred == y, ranked[:, 1], pred)
    margin = p[np.arange(len(y)), y] - p[np.arange(len(y)), alternative]
    per_class["mean_true_probability"] = [
        p[y == c, c].mean() for c in range(len(names))
    ]
    per_class["mean_true_margin"] = [margin[y == c].mean() for c in range(len(names))]
    per_class["within_provider_errors"] = [
        ((y == c) & (pred != c) & within).sum() for c in range(len(names))
    ]
    per_class["cross_provider_errors"] = [
        ((y == c) & ~within).sum() for c in range(len(names))
    ]
    edges = [
        {
            "true": names[i],
            "predicted": names[j],
            "count": counts[i, j],
            "within_provider": providers[i] == providers[j],
            "pair_support": support[i] + support[j],
            "balanced_accuracy_recovery_pp": 100
            * counts[i, j]
            / (len(names) * support[i]),
            "folds": len(np.unique(folds[(y == i) & (pred == j)])),
        }
        for i in range(len(names))
        for j in range(len(names))
        if i != j and counts[i, j]
    ]
    pd.DataFrame(edges).sort_values(
        "balanced_accuracy_recovery_pp", ascending=False
    ).to_csv(OUTPUT / "confusion_pairs.csv", index=False)
    pd.DataFrame(counts, index=names, columns=names).to_csv(
        OUTPUT / "confusion_matrix.csv"
    )
    per_class.to_csv(OUTPUT / "per_class_metrics.csv", index=False)
    pd.DataFrame(oracle).to_csv(OUTPUT / "oracle_analysis.csv", index=False)

    topics = (
        pd.read_csv("reports/v4/topic_assignments.csv")
        .set_index("prompt_id")
        .topic_cluster
    )
    breakouts = {
        "length": pd.cut(
            frame.text.str.split().str.len(), config["word_boundaries"], right=False
        ),
        "topic": frame.prompt_id.map(topics),
    }
    records = []
    for family, series in breakouts.items():
        for value in series.unique():
            mask = series.eq(value).to_numpy()
            for model, probs in (("B", base), ("V4", p)):
                result = metrics(y[mask], probs[mask])
                records.append(
                    {
                        "environment": family,
                        "stratum": value,
                        "model": model,
                        "rows": mask.sum(),
                        **result,
                    }
                )
    pd.DataFrame(records).to_csv(OUTPUT / "robustness_results.csv", index=False)
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(p, columns=names)
    out.insert(0, "prediction", names[pred])
    out.insert(0, "fold", folds)
    out.insert(0, "id", frame.id)
    out_path = ARTIFACT / "champion_v4_oof.csv"
    out.to_csv(out_path, index=False)
    replay = {
        "train_sha256": train_hash,
        "artifact_pins": release,
        "rows": len(y),
        "prompts": len(np.unique(groups)),
        "class_order": names.tolist(),
        "champion_oof_sha256": digest(out_path),
        "B": metrics(y, base),
        "V4": metrics(y, p),
        "paired_interval": interval(
            y, pred, base.argmax(1), groups, config["bootstrap_draws"]
        ),
        "public_submission": archive["candidate_deployment"]["submission"],
    }
    (OUTPUT / "execution_manifest.json").write_text(
        json.dumps(replay, indent=2, default=lambda array: array.tolist()) + "\n"
    )
    print(json.dumps(replay, indent=2, default=lambda array: array.tolist()))


if __name__ == "__main__":
    run()
