"""Shallow prompt-aware supervised contrastive head for frozen style embeddings."""

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER, PROVIDERS


class StyleHead:
    """Learn cross-prompt class neighborhoods and export a NumPy prediction head."""

    def __init__(self, config: dict, seed: int, contrastive: bool = True):
        self.config = config
        self.seed = seed
        self.contrastive = contrastive
        self.classes_ = np.asarray(MODEL_LABELS)

    def fit(self, vectors: np.ndarray, labels: np.ndarray, groups: np.ndarray):
        """Fit a prompt-blocked MLP using only the supplied training rows."""
        import torch
        from torch import nn
        from torch.nn import functional as f

        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        rng = np.random.default_rng(self.seed)
        self.scaler_ = StandardScaler().fit(vectors)
        x = torch.from_numpy(self.scaler_.transform(vectors).astype(np.float32))
        y = torch.tensor([MODEL_LABELS.index(label) for label in labels])
        p = torch.tensor(
            [PROVIDERS.index(MODEL_TO_PROVIDER[label]) for label in labels]
        )
        g_codes, group_index = np.unique(groups, return_inverse=True)
        group_rows = [np.flatnonzero(group_index == i) for i in range(len(g_codes))]
        g = torch.from_numpy(group_index)
        projection = nn.Sequential(
            nn.Dropout(0.12), nn.Linear(x.shape[1], 128), nn.GELU()
        )
        classifier = nn.Linear(128, len(MODEL_LABELS))
        provider = nn.Linear(128, len(PROVIDERS))
        params = (
            list(projection.parameters())
            + list(classifier.parameters())
            + list(provider.parameters())
        )
        optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=0.03)
        cfg = self.config
        self.history_ = []
        for _ in range(cfg["epochs"]):
            order = rng.permutation(len(g_codes))
            losses = []
            for start in range(0, len(order), cfg["batch_prompts"]):
                rows = np.concatenate(
                    [group_rows[i] for i in order[start : start + cfg["batch_prompts"]]]
                )
                hidden = projection(x[rows])
                loss = f.cross_entropy(classifier(hidden), y[rows])
                if self.contrastive:
                    norm = f.normalize(hidden)
                    scores = (norm @ norm.T) / cfg["temperature"]
                    different = ~torch.eye(len(rows), dtype=torch.bool)
                    positive = (y[rows, None] == y[rows][None, :]) & (
                        g[rows, None] != g[rows][None, :]
                    )
                    candidates = positive.any(dim=1)
                    if candidates.any():
                        denominator = scores.masked_fill(
                            ~different, -torch.inf
                        ).logsumexp(1)
                        positive_avg = (scores * positive).sum(1) / positive.sum(
                            1
                        ).clamp_min(1)
                        loss = (
                            loss
                            + cfg["contrastive_weight"]
                            * (denominator - positive_avg)[candidates].mean()
                        )
                    loss = loss + 0.15 * f.cross_entropy(provider(hidden), p[rows])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 2.0)
                optimizer.step()
                losses.append(loss.detach().item())
            self.history_.append(float(np.mean(losses)))
        self.shared_ = tuple(
            p.detach().numpy().copy() for p in projection[1].parameters()
        )
        self.head_ = tuple(p.detach().numpy().copy() for p in classifier.parameters())
        return self

    def predict_proba(self, vectors: np.ndarray) -> np.ndarray:
        """Predict with the exported head using only NumPy and SciPy."""
        from scipy.special import ndtr

        u = self.scaler_.transform(vectors) @ self.shared_[0].T + self.shared_[1]
        h = u * ndtr(u)
        return softmax(h @ self.head_[0].T + self.head_[1], axis=1)
