"""Run exploratory analysis of official passages."""

from pathlib import Path

from llmprint.evaluation.eda import explore

if __name__ == "__main__":
    print(explore(Path("data/raw")).head())
