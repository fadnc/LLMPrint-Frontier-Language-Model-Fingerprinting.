"""Create and verify shared grouped folds."""

from pathlib import Path

from llmprint.data.official import save_folds

if __name__ == "__main__":
    save_folds(Path("data/raw/train.csv"), Path("reports/tables"))
