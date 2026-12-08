"""Inventory local inputs and verify public metadata before harmonization."""

from pathlib import Path

import requests

from llmprint.data.v2 import PUBLIC, harmonize

if __name__ == "__main__":
    url = f"https://www.kaggle.com/api/v1/datasets/view/{PUBLIC}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    record = response.json()
    canonical = requests.get(
        f"https://www.kaggle.com/api/v1/datasets/download/{PUBLIC}/train.csv",
        timeout=90,
    )
    canonical.raise_for_status()
    verified = (
        record.get("id") == 14129793
        and record.get("isPrivate") is False
        and "CC BY 4.0" in record.get("licenseName", "")
        and canonical.content
        == Path("data/external/extras-anonymous/train.csv").read_bytes()
    )
    print(harmonize(Path("data"), Path("reports/v2"), verified))
