"""Evaluate one complementary, disjoint provider-specialist ensemble."""

import numpy as np
import pandas as pd
from v4_checkpoint1 import interval
from v6_baseline import REPORT, ROOT, data
from v6_train import stats

from llmprint.constants import MODEL_LABELS, MODEL_TO_PROVIDER


def main() -> None:
    """Compare the fixed joint correction with V5 and Claude-only on the same rows."""
    official, y, *_ = data()
    claude = [
        i
        for i, label in enumerate(MODEL_LABELS)
        if MODEL_TO_PROVIDER[label] == "Anthropic"
    ]
    google = [
        MODEL_LABELS.index(label) for label in ("gemini-3.6-flash", "gemini-3.8-flash")
    ]
    rows = []
    for env in ("original", "topic", "103", "271"):
        p = pd.read_csv(ROOT / "predictions" / f"v5_{env}.csv", dtype={"id": str})
        np.testing.assert_array_equal(p.id, official.id)
        base = p[list(MODEL_LABELS)].to_numpy()
        d = np.load(ROOT / "predictions" / f"{env}_factor_D.npy")
        g = np.load(ROOT / "predictions" / f"{env}_google_official_6.npy")
        joint = base.copy()
        joint[:, claude] = d[:, claude]
        joint[:, google] = g[:, google]
        np.testing.assert_allclose(joint.sum(1), 1)
        row = stats("claude_google", env, y, joint, base, official)
        row["versus_claude_low"], row["versus_claude_high"] = interval(
            y, joint.argmax(1), d.argmax(1), official.prompt_id.to_numpy(), 1000
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(REPORT / "ensemble_results.csv", index=False)


if __name__ == "__main__":
    main()
