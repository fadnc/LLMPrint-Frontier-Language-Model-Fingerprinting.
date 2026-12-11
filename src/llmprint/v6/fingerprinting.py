"""Independent inference features for the frozen LUSR Claude specialist."""

import numpy as np
from scipy.special import expit

from llmprint.constants import MODEL_LABELS
from llmprint.inference.deploy_v22 import Encoder
from llmprint.inference.runtime_v22 import Profile


def correct_google(corrected: np.ndarray, features: np.ndarray, weights) -> np.ndarray:
    """Apply the optional independent two-class Gemini head after Claude fusion."""
    if "google_coef" not in weights:
        return corrected
    columns = [
        MODEL_LABELS.index(label) for label in ("gemini-3.6-flash", "gemini-3.8-flash")
    ]
    late = expit(
        features[:, :768] @ weights["google_coef"] + weights["google_intercept"]
    )
    specialist = np.column_stack([1 - late, late])
    current = corrected[:, columns]
    corrected[:, columns] = 0.70 * current + 0.30 * specialist * current.sum(
        1, keepdims=True
    )
    return corrected


class FingerprintEncoder(Encoder):
    """Record intermediate and late features while serving the pinned encoder API."""

    def encode(self, texts: list[str], profile: Profile) -> np.ndarray:
        """Return the pinned final representation and retain pooled specialist features."""
        torch = self.torch
        result = []
        fingerprints = []
        profile.torch, profile.cuda = torch, self.cuda
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        with (
            profile.stage("lusr_multilayer_encode", rows=len(texts), batch_size=16),
            torch.inference_mode(),
        ):
            for start in range(0, len(texts), 16):
                tokens = self.tokenizer(
                    texts[start : start + 16],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self.device)
                mask = tokens.attention_mask.unsqueeze(-1)
                states = self.model(**tokens, output_hidden_states=True).hidden_states
                pooled = [
                    ((states[i].float() * mask).sum(1) / mask.sum(1)).cpu().numpy()
                    for i in (6, 12)
                ]
                result.append(pooled[-1])
                fingerprints.append(
                    np.concatenate(pooled, axis=1).astype(np.float16).astype(np.float32)
                )
        self.fingerprints = np.concatenate(fingerprints)
        self.final_vectors = np.concatenate(result)
        return self.final_vectors
