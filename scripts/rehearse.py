"""Execute an audit, EDA, or submission notebook locally in a fresh kernel."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    """Save the executed notebook under ignored artifacts for inspection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    scratch = root / ".dist" / "notebook-runtime"
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(scratch)
    os.environ["JUPYTER_DATA_DIR"] = str(scratch)
    os.environ["IPYTHONDIR"] = str(scratch)
    os.environ["MPLCONFIGDIR"] = str(scratch)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    notebook = nbformat.read(args.notebook, as_version=4)
    executed = NotebookClient(notebook, timeout=300).execute(cwd=str(root))
    output = root / "artifacts" / "metrics" / f"{args.notebook.stem}.executed.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(executed, output)
    print(output)


if __name__ == "__main__":
    main()
