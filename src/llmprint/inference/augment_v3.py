"""Offline augmentation of the verified B release with a topic-residual head."""

import numpy as np
from threadpoolctl import threadpool_limits

from llmprint.features.v2 import neighborhood
from llmprint.inference.deploy_v22 import Encoder
from llmprint.inference.smoke import aligned_probabilities


def residual(features, graph, strength):
    """Subtract the weighted topic centroid, preserving isolated rows."""
    return features - strength * (graph @ features)


def weighted_geometric(base, candidate, weight):
    """Blend two aligned distributions in log space."""
    result = np.exp(
        (1 - weight) * np.log(np.clip(base, 1e-12, 1))
        + weight * np.log(np.clip(candidate, 1e-12, 1))
    )
    return result / result.sum(axis=1, keepdims=True)


class CachedPassEncoder(Encoder):
    """Expose the same embedding pass to the B classifiers and the new head."""

    vectors = None

    def encode(self, texts, profile):
        self.vectors = super().encode(texts, profile)
        return self.vectors


def predict(deploy, texts, bundle, settings, profile):
    """Compute B and the topic-residual head using one encoder pass."""
    deploy.encoder = CachedPassEncoder(deploy.checkpoint, profile, deploy.threads)
    components = deploy.components(texts, profile)
    base = deploy.combine(components, texts, "B", profile)
    vectors = deploy.encoder.vectors
    with threadpool_limits(limits=deploy.threads), profile.stage("topic_residual_head"):
        graph = neighborhood(bundle["topic"].transform(texts))
        centered = residual(vectors, graph, settings["residual_strength"])
        head = aligned_probabilities(
            bundle["head"], np.column_stack((vectors, centered))
        )
    return weighted_geometric(base, head, settings["new_head_weight"])
