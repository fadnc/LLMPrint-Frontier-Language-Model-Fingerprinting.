import ast
import csv
import hashlib
import io
import json
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("artifacts/v2_2")
RUN = ROOT / "kaggle_deploy"
REPORT = Path("reports/kaggle")
STATE = REPORT / "deployment_state.json"
CONFIG = json.loads(Path("configs/kaggle/deployment.json").read_text())
OWNER, COMP = CONFIG["owner"], CONFIG["competition"]
SIZES = {3, 100, 1000, 2699, 4000, 6000}


def kaggle(*args, cwd=None):
    """Invoke the official CLI without persisting authentication configuration."""
    result = subprocess.run(
        ["kaggle", *args],
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(redact(result.stderr + result.stdout).strip())
    return result.stdout.strip()


def redact(message):
    return re.sub(
        r"(?i)((?:authorization|token|api[_ -]?key)[\"']?\s*[:=]\s*)"
        r"[\"']?(?:(?:bearer|basic)\s+)?[^\s,\"'}]+",
        r"\1[redacted]",
        message,
    )


def save(state):
    REPORT.mkdir(parents=True, exist_ok=True)
    pending = STATE.with_suffix(".tmp")
    pending.write_text(json.dumps(state, indent=2), encoding="utf-8")
    pending.replace(STATE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(UTC).isoformat()


def check_zip(path, manifest_bytes, manifest):
    with ZipFile(path) as archive:
        if archive.read("manifest.json") != manifest_bytes:
            raise ValueError(f"Manifest mismatch in {path}")
        for name, sha in manifest["sha256"].items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError(f"File digest mismatch for {name}")


def payload(shard):
    root = ROOT / f"{shard}_release"
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    stage = RUN / "datasets" / shard
    stage.mkdir(parents=True, exist_ok=True)
    archive = stage / f"{shard}_release.zip"
    for name, sha in manifest["sha256"].items():
        file = (root / name).resolve()
        if (
            not file.is_relative_to(root.resolve())
            or file.suffix
            not in {".py", ".json", ".joblib", ".txt", ".safetensors", ".md"}
            or set(file.parts).intersection({"external", ".kaggle", "credentials"})
        ):
            raise ValueError(f"Unexpected artifact {name}")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Local digest mismatch for {name}")
    if not archive.exists():
        with ZipFile(archive, "w") as target:
            target.write(root / "manifest.json", "manifest.json")
            for name in manifest["sha256"]:
                target.write(root / name, name)
    check_zip(archive, raw, manifest)
    slug = f"llmprint-v22-{shard}"
    (stage / "dataset-metadata.json").write_text(
        json.dumps(
            {"id": f"{OWNER}/{slug}", "title": slug, "licenses": [{"name": "other"}]}
        )
    )
    return stage, raw, manifest


def datasets(state):
    owned = kaggle("datasets", "list", "--mine", "-s", "llmprint-v22")
    for shard in ("lexical", "full", "neural"):
        stage, raw, manifest = payload(shard)
        ref = f"{OWNER}/llmprint-v22-{shard}"
        if ref not in owned:
            state["datasets"][shard] = {"ref": ref, "status": "UPLOADING"}
            save(state)
            print(kaggle("datasets", "create", "-q", cwd=stage), flush=True)
        while True:
            current = json.loads(
                kaggle(
                    "datasets",
                    "status",
                    ref,
                    "--format",
                    "json(status,current_version_number)",
                )
            )
            if current["status"].lower() == "ready":
                break
            if current["status"].lower() not in {"pending", "processing", "creating"}:
                raise RuntimeError(f"Dataset {ref} returned status {current['status']}")
            time.sleep(CONFIG["poll_seconds"])
        output = RUN / "verified" / shard
        output.mkdir(parents=True, exist_ok=True)
        kaggle("datasets", "metadata", ref, "-p", str(output))
        info = json.loads((output / "dataset-metadata.json").read_text())["info"]
        if info.get("isPrivate") is not True:
            raise RuntimeError(f"Expected private dataset {ref}")
        # Lexical was uploaded as expanded files by the account owner.
        files = kaggle("datasets", "files", ref, "--page-size", "200", "-v")
        packed = f"{shard}_release.zip" in files
        if packed:
            filename = f"{shard}_release.zip"
            kaggle("datasets", "download", ref, "-f", filename, "-p", str(output), "-q")
            remote = output / filename
        else:
            remote = output / f"llmprint-v22-{shard}.zip"
            previous = state["datasets"].get(shard, {})
            if (
                not remote.is_file()
                or previous.get("version") != current["current_version_number"]
                or previous.get("verified_download_bytes") != remote.stat().st_size
                or previous.get("manifest_sha256") != digest(raw)
            ):
                kaggle("datasets", "download", ref, "-p", str(output), "-q")
        check_zip(remote, raw, manifest)
        state["datasets"][shard] = {
            "ref": ref,
            "url": f"https://www.kaggle.com/datasets/{ref}",
            "id": info["datasetId"],
            "version": current["current_version_number"],
            "status": "DATASET_READY",
            "private": True,
            "packed": packed,
            "manifest_sha256": digest(raw),
            "files": len(manifest["sha256"]) + 1,
            "verified_download_bytes": remote.stat().st_size,
        }
        save(state)
        print(f"Verified {ref}", flush=True)


def notebook(kind, state, force_cpu=False):
    import nbformat

    settings = CONFIG["notebooks"][kind]
    target = RUN / "notebooks" / kind
    target.mkdir(parents=True, exist_ok=True)
    source = Path("kaggle") / settings["source"]
    document = nbformat.read(source, as_version=4)
    document.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    bindings = {shard: state["datasets"][shard] for shard in settings["shards"]}
    setup = """import shutil
from zipfile import ZipFile
if ON_KAGGLE:
    targets = {}
    for shard, (ref, packed) in DEPLOY_ATTACHMENTS.items():
        owner, slug = ref.split("/")
        candidates = [Path("/kaggle/input/datasets") / owner / slug,
                      Path("/kaggle/input") / slug]
        marker = shard + "_release.zip" if packed else "manifest.json"
        mounted = next((p for p in candidates if (p / marker).is_file()), None)
        if mounted is None:
            raise FileNotFoundError(f"Expected attachment {ref}: {candidates}, marker {marker}")
        if packed:
            destination = output / "v22_inputs" / shard
            destination.mkdir(parents=True, exist_ok=True)
            with ZipFile(mounted / marker) as archive:
                for item in archive.infolist():
                    if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                        raise ValueError(f"Invalid archive path {item.filename}")
                archive.extractall(destination)
            mounted = destination
        targets[shard] = mounted
    roots = targets
"""
    cell = document.cells[1]
    cell.source = cell.source.replace(
        "for key, root in roots.items():",
        f"DEPLOY_ATTACHMENTS = { {k: (v['ref'], v['packed']) for k, v in bindings.items()}!r}\n"
        + setup
        + "\nfor key, root in roots.items():",
    )
    ast.parse(cell.source)
    nbformat.write(document, target / source.name)
    ref = (
        state["notebooks"]
        .get(kind, {})
        .get("ref", f"{OWNER}/llmprint-v22-{kind.lower()}")
    )
    (target / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": ref,
                "title": ref.split("/", 1)[1].replace("-", " ").title(),
                "code_file": source.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": kind != "A" and not force_cpu,
                "enable_internet": False,
                "dataset_sources": [v["ref"] for v in bindings.values()],
                "competition_sources": [COMP],
                "kernel_sources": [],
            },
            indent=2,
        )
    )
    return target, ref


def poll(*args, terminal):
    delay = CONFIG["poll_seconds"]
    while True:
        try:
            status = kaggle(*args)
        except RuntimeError as error:
            if not re.search(
                r"\b(?:429|502|503|504)\b|timed out|ConnectionResetError",
                str(error),
                re.IGNORECASE,
            ):
                raise
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if terminal(status):
            return status
        delay = CONFIG["poll_seconds"]
        time.sleep(CONFIG["poll_seconds"])


def remote_notebook(kind, state, retry=False, force_cpu=False):
    record = state["notebooks"].setdefault(kind, {})
    old_source = RUN / "notebooks" / kind / CONFIG["notebooks"][kind]["source"]
    old_digest = record.get("code_sha256")
    if old_digest is None and old_source.is_file():
        old_digest = digest(old_source.read_bytes())
    target, ref = notebook(kind, state, force_cpu)
    code_digest = digest((target / CONFIG["notebooks"][kind]["source"]).read_bytes())
    if retry:
        if "ERROR" not in record.get("status", "") or code_digest == old_digest:
            raise RuntimeError(
                "Retry requires an observed failure and a changed notebook"
            )
        if record.get("retries", 0) >= 2:
            raise RuntimeError("Notebook retry budget exhausted")
        record.setdefault("prior_runs", []).append(
            {
                k: record[k]
                for k in ("ref", "version", "status", "outputs")
                if k in record
            }
        )
        record["retries"] = record.get("retries", 0) + 1
        record.pop("version", None)
    if not record or retry or record.get("status") == "CPU_FALLBACK_READY":
        record.update(ref=ref, status="PUSH_PENDING")
        record["started_at"] = now()
        save(state)
        args = ["kernels", "push", "-p", str(target.resolve())]
        if kind != "A" and not force_cpu:
            args.extend(["--accelerator", "NvidiaTeslaT4"])
        response = kaggle(*args)
        print(response, flush=True)
        version = re.search(r"\bversion\s+(\d+)", response, re.IGNORECASE)
        remote = re.search(
            r"https://www\.kaggle\.com/(?:code/)?([\w-]+/[\w-]+)", response
        )
        if not version or not remote:
            raise RuntimeError(
                f"Could not identify version from push response: {response}"
            )
        record.update(
            ref=remote[1],
            version=int(version[1]),
            status="NOTEBOOK_RUNNING",
            code_sha256=code_digest,
            accelerator="CPU" if force_cpu or kind == "A" else "T4",
            dataset_versions={
                shard: state["datasets"][shard]["version"]
                for shard in CONFIG["notebooks"][kind]["shards"]
            },
        )
        save(state)
    if "version" not in record:
        raise RuntimeError(
            f"Reconcile interrupted notebook push for {ref} before retrying"
        )
    ref = f"{record['ref']}/{record['version']}"
    outcome = poll(
        "kernels",
        "status",
        ref,
        terminal=lambda s: any(t in s for t in ("COMPLETE", "ERROR", "CANCEL")),
    )
    output = RUN / "outputs" / f"{kind}-{record['version']}"
    output.mkdir(parents=True, exist_ok=True)
    try:
        (output / "execution.log").write_text(
            kaggle("kernels", "logs", ref), encoding="utf-8"
        )
    finally:
        record.update(status=outcome, outputs=output.as_posix(), checked_at=now())
        save(state)
    if "COMPLETE" not in outcome:
        raise RuntimeError(outcome)
    kaggle(
        "kernels",
        "output",
        ref,
        "-p",
        str(output),
        "--page-size",
        "200",
        "--file-pattern",
        r"scalability_(profile|results)\.csv$"
        if kind == "debug"
        else r"(^|/)submission\.parquet$",
    )
    if kind == "debug":
        rows = {
            (int(r["rows"]), r["variant"])
            for r in csv.DictReader(
                (output / "v22_diagnostics/scalability_results.csv").open()
            )
            if int(r["valid_rows"]) == int(r["rows"])
        }
        assert rows == {(n, variant) for n in SIZES for variant in "ABCD"}, rows
    else:
        import pandas as pd

        from llmprint.constants import MODEL_LABELS

        test = pd.read_csv("data/raw/test.csv", dtype={"id": str})
        actual = pd.read_parquet(output / "submission.parquet")
        assert list(actual) == ["id", "model"] and actual.id.equals(test.id)
        assert actual.id.is_unique and actual.model.isin(MODEL_LABELS).all()
    return record


def submission_quota(state, wait=False):
    """Read Kaggle's live allowance without making a submission."""
    while True:
        result = poll(
            "competitions", "submission-limits", COMP, terminal=lambda _: True
        )
        match = re.search(r"Remaining today:\s*(\d+)", result)
        if not match:
            raise RuntimeError(
                "Kaggle did not report the remaining submission allowance"
            )
        remaining = int(match[1])
        state["quota"] = {"remaining": remaining, "checked_at": now()}
        save(state)
        print(result, flush=True)
        if remaining or not wait:
            return remaining
        time.sleep(300)


def submit(kind, record, state, wait_for_quota=False):
    release_name = record.get("release_name", f"LLMPrint V2.2 pinned {kind}")
    label = f"{release_name} notebook v{record['version']}"
    submissions = state["submissions"]
    if kind not in submissions:
        if (
            kind == "D"
            and record.get("accelerator") == "CPU"
            and (
                not state.get("diagnostics", {})
                .get("D_cpu", {})
                .get("full_size_verified")
            )
        ):
            raise RuntimeError(
                "Complete D's full-size CPU verification before submitting"
            )
        if not submission_quota(state, wait=wait_for_quota):
            raise RuntimeError("Kaggle submission quota is exhausted")
        submissions[kind] = {"description": label, "status": "SUBMIT_PENDING"}
        save(state)
        print(
            kaggle(
                "competitions",
                "submit",
                COMP,
                "-k",
                record["ref"],
                "-v",
                str(record["version"]),
                "-f",
                "submission.parquet",
                "-m",
                label,
            ),
            flush=True,
        )

    def scored(response):
        items = list(csv.DictReader(io.StringIO(response)))
        row = next((r for r in items if r["description"] == label), None)
        if row:
            submissions[kind] = row
            if row["publicScore"] and float(row["publicScore"]) > float(
                state.get("champion", {}).get("publicScore", 0)
            ):
                state["champion"] = {
                    "variant": kind,
                    "publicScore": row["publicScore"],
                    "submission_id": row["ref"],
                    "notebook": record.get("ref"),
                    "version": record["version"],
                }
            save(state)
            if row["publicScore"]:
                print(
                    f"{kind}: {row['publicScore']} (submission {row['ref']})",
                    flush=True,
                )
                return True
            if any(
                t in row["status"] for t in ("COMPLETE", "ERROR", "FAILED", "CANCEL")
            ):
                raise RuntimeError(f"Submission terminated without score: {row}")
        return False

    poll("competitions", "submissions", COMP, "-v", terminal=scored)


def submit_prepared_rollout(state, not_before=None):
    """Wait for quota and replay only the pinned, example-validated D/E versions."""
    if not state["submissions"].get("C", {}).get("publicScore"):
        raise RuntimeError("C must score before the prepared rollout")
    d = state["notebooks"]["D"]
    e = state["experiments"]["E"]
    if "COMPLETE" not in d["status"] or not d.get("output_sha256"):
        raise RuntimeError("D is missing a verified Kaggle example")
    if not e.get("remote_validated_rows") or not e.get("remote_output_sha256"):
        raise RuntimeError("E is missing a verified Kaggle example")
    ref, version = e["remote_notebook"].rsplit("/", 1)
    if not_before is not None:
        print(f"First submission window opens at {not_before.isoformat()}", flush=True)
        while (remaining := (not_before - datetime.now(UTC)).total_seconds()) > 0:
            time.sleep(min(remaining, 60))
    for kind, notebook in (("D", d), ("E", {"ref": ref, "version": int(version)})):
        pinned = f"{notebook['ref']}/{notebook['version']}"
        if "COMPLETE" not in kaggle("kernels", "status", pinned):
            raise RuntimeError(f"Pinned notebook has not completed: {pinned}")
        submit(kind, notebook, state, wait_for_quota=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--release", choices=["v2_2"], default="v2_2")
    parser.add_argument("--variant", choices="ABCD")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument(
        "--submit-prepared-de",
        action="store_true",
        help="Wait for quota and submit verified D, then E if D scores",
    )
    parser.add_argument("--not-before", type=datetime.fromisoformat)
    parser.add_argument(
        "--quota", action="store_true", help="Check the live Kaggle allowance"
    )
    parser.add_argument(
        "--wait-for-quota",
        action="store_true",
        help="Poll the live allowance in the foreground",
    )
    parser.add_argument("--retry-notebook", choices=["debug", *"ABCD"])
    parser.add_argument(
        "--cpu-b", action="store_true", help="Use the CPU fallback for B"
    )
    parser.add_argument(
        "--cpu-variant", choices="BCD", help="Run a neural variant on CPU"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate the target notebook without submitting it",
    )
    args = parser.parse_args()
    if args.not_before and (
        not args.submit_prepared_de or args.not_before.utcoffset() is None
    ):
        parser.error("--not-before requires --submit-prepared-de and a UTC offset")
    if args.prepare_only and not args.variant:
        parser.error("--prepare-only requires --variant")
    state = (
        json.loads(STATE.read_text())
        if STATE.exists()
        else {"datasets": {}, "notebooks": {}, "submissions": {}}
    )
    if args.status:
        print(json.dumps(state, indent=2))
        return
    if args.dry_run:
        for shard in ("lexical", "neural", "full"):
            payload(shard)
        return
    config = kaggle("config", "view")
    if not re.search(rf"(?m)^[ \t]*(?:- )?username: {re.escape(OWNER)}[ \t]*$", config):
        raise RuntimeError("Unexpected authenticated Kaggle account")
    try:
        if args.quota:
            submission_quota(state, wait=args.wait_for_quota)
            return
        state.pop("last_error", None)
        if args.submit_prepared_de:
            submit_prepared_rollout(state, not_before=args.not_before)
            return
        cpu_variant = args.cpu_variant or ("B" if args.cpu_b else None)
        if cpu_variant:
            existing = state["notebooks"].get(cpu_variant, {})
            if existing.get("accelerator") != "CPU":
                if cpu_variant in state["submissions"]:
                    raise RuntimeError(f"{cpu_variant} already entered submission")
                if existing and "QUEUED" not in kaggle(
                    "kernels", "status", f"{existing['ref']}/{existing['version']}"
                ):
                    raise RuntimeError(
                        f"The GPU {cpu_variant} version is no longer queued"
                    )
                state["notebooks"][cpu_variant] = {
                    "ref": f"{OWNER}/llmprint-v22-{cpu_variant.lower()}-cpu",
                    "status": "CPU_FALLBACK_READY",
                    "accelerator": "CPU",
                    "prior_runs": [existing] if existing else [],
                }
                save(state)
        datasets(state)
        remote_notebook("debug", state, retry=args.retry_notebook == "debug")
        if args.prepare_only:
            for prerequisite in "ABCD"[: "ABCD".index(args.variant)]:
                if not state["submissions"].get(prerequisite, {}).get("publicScore"):
                    raise RuntimeError(
                        f"{prerequisite} must score before preparing {args.variant}"
                    )
            remote_notebook(
                args.variant,
                state,
                retry=args.retry_notebook == args.variant,
                force_cpu=state["notebooks"].get(args.variant, {}).get("accelerator")
                == "CPU",
            )
            return
        if not args.diagnostic:
            for kind in "ABCD"[
                : ("ABCD".index(args.variant) + 1) if args.variant else 4
            ]:
                record = remote_notebook(
                    kind,
                    state,
                    retry=args.retry_notebook == kind,
                    force_cpu=state["notebooks"].get(kind, {}).get("accelerator")
                    == "CPU",
                )
                submit(kind, record, state, wait_for_quota=args.wait_for_quota)
    except Exception as error:
        state["last_error"] = str(error)
        save(state)
        raise


if __name__ == "__main__":
    main()
