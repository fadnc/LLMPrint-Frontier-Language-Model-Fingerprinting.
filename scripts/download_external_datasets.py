"""Fetch the audited priority artifacts using the official Kaggle CLI."""

import argparse
import subprocess

from llmprint.v6.sources import (
    ARX,
    GOOGLE,
    KILUPY,
    MATCHED,
    POOL,
    PROXY,
    ROOT,
    SEYIT,
    SYNTH,
    config,
)

FILE_SELECTION = {
    POOL: (
        "sources.csv",
        "source_protocol.csv",
        "ntl_open_pool.parquet",
        "prompts.parquet",
        "gemini37_unverified.parquet",
    ),
    MATCHED: ("passages.csv", "README.md"),
    PROXY: (None,),
    SYNTH: (None,),
    SEYIT: (None,),
    ARX: (None,),
    GOOGLE: ("google_gen_v1.csv",),
    KILUPY: ("ntl_claude_family_passages.parquet", "README.md", "prompts.csv"),
    "pjmathematician/ntl-train-prompts-reconstructed": (None,),
}


def run(metadata_only):
    registry = config("dataset_registry")
    for source in registry["priority"] + registry["originals"]:
        name = source.replace("/", "__")
        meta = ROOT / "metadata" / name
        meta.mkdir(parents=True, exist_ok=True)
        commands = {
            "files.csv": ["files", source, "--page-size", "200", "-v"],
            "metadata.log": ["metadata", source, "-p", str(meta)],
        }
        for filename, options in commands.items():
            path = meta / filename
            if not path.exists():
                result = subprocess.run(
                    ["kaggle", "datasets", *options],
                    capture_output=True,
                    check=False,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                path.write_text(
                    result.stdout if not result.returncode else result.stderr,
                    encoding="utf-8",
                )
        if metadata_only:
            continue
        for filename in FILE_SELECTION.get(source, ()):
            directory = ROOT / "raw/kaggle" / name
            destination = directory / (filename or source.split("/")[-1] + ".zip")
            partial = destination.with_name(destination.name + ".kaggle-partial")
            if (
                destination.is_file()
                and destination.stat().st_size
                and not partial.exists()
            ):
                continue
            command = [
                "kaggle",
                "datasets",
                "download",
                "-d",
                source,
                "-p",
                str(directory),
                "-q",
            ]
            if filename:
                command.extend(["-f", filename])
            subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    run(parser.parse_args().metadata_only)
