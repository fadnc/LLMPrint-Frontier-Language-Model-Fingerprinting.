"""Test lightweight external projections with matched batch controls."""

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F
from v6_baseline import CORPUS, REPORT, ROOT, data, partitions
from v6_train import classifier, read, represent, stats
from v31a_claude_specialist import CLAUDE

from llmprint.constants import MODEL_LABELS


def matched_batches(external):
    paired = external.groupby("prompt_ancestry_id").filter(
        lambda group: group.model.nunique() == len(CLAUDE)
    )
    groups = [
        group.drop_duplicates("model").index.to_numpy()
        for _, group in paired.groupby("prompt_ancestry_id")
    ]
    rng = np.random.default_rng(117)
    if not groups:
        raise ValueError("No complete matched groups")
    choose = rng.permutation(len(groups))[:800]
    return np.stack([groups[i] for i in choose])


def update(projection, head, x, y, batches, epochs, contrastive=False):
    optimizer = torch.optim.AdamW(
        list(projection.parameters()) + list(head.parameters()),
        lr=0.001,
        weight_decay=0.03,
    )
    for _ in range(epochs):
        for rows in batches:
            z = projection(x[rows])
            label = y[rows]
            loss = F.cross_entropy(head(z), label)
            if contrastive:
                sim = F.normalize(z, dim=1) @ F.normalize(z, dim=1).T / 0.15
                diagonal = torch.eye(len(rows), dtype=torch.bool)
                positives = label[:, None].eq(label[None, :]) & ~diagonal
                denominator = sim.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
                valid = positives.any(1)
                if valid.any():
                    loss = (
                        loss
                        + 0.10
                        * (
                            denominator
                            - (sim * positives).sum(1) / positives.sum(1).clamp_min(1)
                        )[valid].mean()
                    )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def projected(train, val, y, ext, ey, external, arm, fold):
    torch.manual_seed(117 + int(fold))
    rng = np.random.default_rng(117 + int(fold))
    scaler = StandardScaler().fit(train)
    x = torch.from_numpy(scaler.transform(train)).float()
    v = torch.from_numpy(scaler.transform(val)).float()
    yy = torch.tensor(y)
    projection = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(), nn.Dropout(0.2))
    if arm != "official_projection":
        sx = torch.from_numpy(scaler.transform(ext)).float()
        sy = torch.tensor(ey)
        groups = matched_batches(external)
        if arm == "source_balanced_projection":
            sources = external.dataset_id.to_numpy()[groups[:, 0]]
            unique, counts = np.unique(sources, return_counts=True)
            sw = dict(zip(unique, counts, strict=True))
            probability = np.array([1 / sw[value] for value in sources])
            groups = groups[
                rng.choice(
                    len(groups),
                    size=len(groups),
                    replace=True,
                    p=probability / probability.sum(),
                )
            ]
        batches = [groups[s : s + 12].ravel() for s in range(0, len(groups), 12)]
        update(
            projection,
            nn.Linear(64, 5),
            sx,
            sy,
            batches,
            4,
            arm == "contrastive_projection",
        )
    order = rng.permutation(len(x))
    final = nn.Linear(64, len(MODEL_LABELS))
    update(
        projection,
        final,
        x,
        yy,
        [order[i : i + 64] for i in range(0, len(order), 64)],
        12,
    )
    projection.eval()
    with torch.inference_mode():
        return final(projection(v)).softmax(1).numpy()


def run(fresh_pilot: bool = False) -> None:
    """Run all prespecified pilots or extend the matched CE arm to fresh folds."""
    start = perf_counter()
    torch.set_num_threads(2)
    official, y, original, *_ = data()
    ext = pd.read_parquet(CORPUS / "publisher_attested.parquet")
    xi = represent(read("official"), [6, 12])
    xe = represent(read("external"), [6, 12])
    ey = pd.Index(CLAUDE).get_indexer(ext.model)
    source = ext.loc[ey >= 0].reset_index(drop=True)
    external = xe[ey >= 0]
    source_y = ey[ey >= 0]
    output = REPORT / "adaptation_results.csv"
    rows = (
        pd.read_csv(output, dtype={"environment": str}).to_dict("records")
        if fresh_pilot
        else []
    )
    environments = {"103", "271"} if fresh_pilot else {"original", "topic"}
    arms = (
        ("matched_ce_projection",)
        if fresh_pilot
        else (
            "frozen_linear",
            "official_projection",
            "matched_ce_projection",
            "contrastive_projection",
            "source_balanced_projection",
        )
    )
    with threadpool_limits(limits=2):
        for env, folds, _ in partitions(official, original):
            if env not in environments:
                continue
            base = pd.read_csv(ROOT / "predictions" / f"v5_{env}.csv")[
                list(MODEL_LABELS)
            ].to_numpy()
            for arm in arms:
                p = np.empty_like(base)
                for fold in np.unique(folds):
                    held = folds == fold
                    if arm == "frozen_linear":
                        p[held] = classifier(xi[~held], y[~held], xi[held])
                    else:
                        p[held] = projected(
                            xi[~held],
                            xi[held],
                            y[~held],
                            external,
                            source_y,
                            source,
                            arm,
                            fold,
                        )
                rows.extend(
                    [
                        stats("proj_" + arm, env, y, p, base, official),
                        stats(
                            "proj_" + arm + "_blend",
                            env,
                            y,
                            0.8 * base + 0.2 * p,
                            base,
                            official,
                        ),
                    ]
                )
                print(
                    env,
                    arm,
                    rows[-2]["balanced_accuracy"],
                    rows[-1]["balanced_accuracy"],
                    flush=True,
                )
            pd.DataFrame(rows).to_csv(output, index=False)
        if fresh_pilot:
            return
        held_rows = []
        for source_name in sorted(source.dataset_id.unique()):
            valid = source.dataset_id.eq(source_name).to_numpy()
            groups = source.prompt_ancestry_id[valid]
            train = ~valid & ~source.prompt_ancestry_id.isin(groups).to_numpy()
            prediction = classifier(
                external[train], source_y[train], external[valid], balanced=True
            )
            held_rows.append(
                {
                    "held_source": source_name,
                    "train_rows": int(train.sum()),
                    "held_rows": int(valid.sum()),
                    "conditional_ba": balanced_accuracy_score(
                        source_y[valid], prediction.argmax(1)
                    ),
                }
            )
        pd.DataFrame(held_rows).to_csv(REPORT / "source_transfer.csv", index=False)
    (REPORT / "adaptation_runtime.json").write_text(
        json.dumps({"wall_seconds": perf_counter() - start}, indent=2)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fresh-pilot", action="store_true")
    run(cli.parse_args().fresh_pilot)
