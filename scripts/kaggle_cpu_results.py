"""Collect finished CPU rehearsals and compare D with the saved GPU outputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from kaggle_deploy import REPORT, RUN, STATE, digest, kaggle, now, save

CPU_REF = "fad1928/llmprint-v22-d-cpu-rehearsal/1"
E_REF = "fad1928/llmprint-v22-e-cpu/1"
D_REFERENCE = RUN / "outputs/debug-gpu-parity/v22_diagnostics"
REMOTE = RUN / "outputs/d-cpu-rehearsal"
LOCAL = RUN / "d-cpu-local"


def read_scale(folder, source, threads, status):
    """Return measured rows, with explicit pending status for missing results."""
    path = folder / "cpu_scalability_results.csv"
    profile = folder / "cpu_scalability_profile.csv"
    stages = pd.read_csv(profile) if profile.is_file() else pd.DataFrame()
    complete = {}
    if path.is_file():
        frame = pd.read_csv(path)
        complete = frame.loc[frame.variant == "D"].set_index("rows").to_dict("index")
    records = []
    for size in (4000, 6000):
        row = {"environment": source, "threads": threads, "variant": "D", "rows": size}
        cpu_output = folder / f"rehearsal_D_{size}.parquet"
        found = complete.get(size)
        if found:
            row.update(
                status="validated",
                valid_rows=found["valid_rows"],
                inference_seconds=found["estimated_variant_seconds"],
                cold_load_seconds=found["cold_load_seconds"],
                peak_rss_bytes=int(found["peak_rss_bytes"]),
            )
        else:
            row["status"] = status
            if not stages.empty:
                batch = stages.loc[stages.batch_rows == size]
                if not batch.empty:
                    row["last_completed_stage"] = batch.iloc[-1].stage
                    if (
                        cpu_output.is_file()
                        and batch.iloc[-1].stage == "write_and_readback"
                    ):
                        duration = batch.loc[
                            batch.stage.isin(
                                [
                                    "shared_components_total",
                                    "aggregate_D",
                                    "topic_transform",
                                    "global_neighbors",
                                    "soft_rerank",
                                ]
                            ),
                            "wall_seconds",
                        ].sum()
                        labels = pd.read_parquet(cpu_output)
                        row.update(
                            status="validated",
                            valid_rows=len(labels),
                            inference_seconds=duration,
                            cold_load_seconds=stages.loc[
                                stages.stage == "cold_load_total", "wall_seconds"
                            ].iloc[0],
                            peak_rss_bytes=int(batch.peak_rss_bytes.max()),
                        )
        pairs = [
            cpu_output,
            D_REFERENCE / f"rehearsal_D_{size}.parquet",
        ]
        if all(file.is_file() for file in pairs):
            cpu, gpu = map(pd.read_parquet, pairs)
            pd.testing.assert_series_equal(cpu.id, gpu.id)
            row["gpu_label_agreement"] = float(cpu.model.eq(gpu.model).mean())
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote", action="store_true", help="Check Kaggle and fetch completed outputs"
    )
    args = parser.parse_args()
    state = json.loads(STATE.read_text())
    diagnostic = state["diagnostics"]["D_cpu"]
    staged_rehearsal = RUN / "notebooks/D-cpu-rehearsal/submission_v2d_full.ipynb"
    if staged_rehearsal.is_file():
        diagnostic["uploaded_notebook_sha256"] = digest(staged_rehearsal.read_bytes())
    if args.remote:
        diagnostic.update(status=kaggle("kernels", "status", CPU_REF), checked_at=now())
        if "COMPLETE" in diagnostic["status"]:
            REMOTE.mkdir(parents=True, exist_ok=True)
            kaggle(
                "kernels",
                "output",
                CPU_REF,
                "-p",
                str(REMOTE),
                "--page-size",
                "200",
                "--file-pattern",
                r"cpu_scalability_(profile|results)\.csv$|rehearsal_D_(4000|6000)\.parquet$",
            )
        e = state["experiments"]["E"]
        e["remote_status"] = kaggle("kernels", "status", E_REF)
        e["remote_notebook"] = E_REF
        if "COMPLETE" in e["remote_status"]:
            e_out = RUN / "outputs/e-cpu"
            e_out.mkdir(parents=True, exist_ok=True)
            kaggle(
                "kernels",
                "output",
                E_REF,
                "-p",
                str(e_out),
                "--file-pattern",
                r"submission\.parquet$",
            )
            test = pd.read_csv("data/raw/test.csv", dtype={"id": str})
            result = pd.read_parquet(e_out / "submission.parquet")
            from llmprint.constants import MODEL_LABELS

            assert list(result) == ["id", "model"] and result.id.equals(test.id)
            assert result.id.is_unique and result.model.isin(MODEL_LABELS).all()
            e["remote_validated_rows"] = len(result)
            e["remote_output_sha256"] = digest(
                (e_out / "submission.parquet").read_bytes()
            )
    e = state["experiments"]["E"]
    e["sha256"] = digest(Path(e["notebook"]).read_bytes())
    staged_e = RUN / "notebooks/E/submission_v2e_reranked_lusr.ipynb"
    if staged_e.is_file():
        e["uploaded_notebook_sha256"] = digest(staged_e.read_bytes())
    local_e = Path("artifacts/v2_2/notebook_runs/E/submission.parquet")
    if local_e.is_file():
        e["local_output_sha256"] = digest(local_e.read_bytes())
        remote_e = RUN / "outputs/e-cpu/submission.parquet"
        if remote_e.is_file():
            pd.testing.assert_frame_equal(
                pd.read_parquet(local_e), pd.read_parquet(remote_e)
            )
            e["local_remote_example_agreement"] = True

    parity = RUN / "parity"
    cpu, gpu = (np.load(parity / f"{device}.npy") for device in ("cpu", "cuda"))
    assert cpu.shape == gpu.shape and np.isfinite(cpu).all() and np.isfinite(gpu).all()
    delta = np.abs(cpu - gpu)
    parity_record = {
        "rows": len(cpu),
        "label_agreement": float((cpu.argmax(1) == gpu.argmax(1)).mean()),
        "max_absolute_probability_error": float(delta.max()),
        "mean_absolute_probability_error": float(delta.mean()),
        "p99_absolute_probability_error": float(np.quantile(delta, 0.99)),
    }
    state["diagnostics"]["D_device_parity"] = parity_record
    records = read_scale(
        REMOTE / "cpu_rehearsal", "kaggle_cpu", 2, diagnostic["status"]
    )
    local_records = read_scale(LOCAL, "local_cpu", 4, "in_progress")
    verification_records = (
        records if "COMPLETE" in diagnostic["status"] else local_records
    )
    diagnostic["verification_environment"] = verification_records[0]["environment"]
    diagnostic["full_size_verified"] = (
        parity_record["label_agreement"] == 1.0
        and parity_record["max_absolute_probability_error"] <= 0.005
        and "COMPLETE" in state["notebooks"]["D"]["status"]
        and all(
            row.get("valid_rows") == row["rows"]
            and row["inference_seconds"] + row["cold_load_seconds"] < 9 * 3600
            and row.get("gpu_label_agreement", 0) >= 0.99
            for row in verification_records
        )
    )
    records.extend(local_records)
    production = RUN / "outputs/D-1"
    production_profile = production / "runtime_profile.csv"
    production_output = production / "submission.parquet"
    if production_profile.is_file() and production_output.is_file():
        profile = pd.read_csv(production_profile)
        example_count = len(pd.read_parquet(production_output))
        state["notebooks"]["D"]["output_sha256"] = digest(
            production_output.read_bytes()
        )
        records.append(
            {
                "environment": "kaggle_cpu_production_example",
                "threads": 2,
                "variant": "D",
                "rows": example_count,
                "status": "validated",
                "valid_rows": example_count,
                "inference_seconds": profile.wall_seconds.sum(),
                "peak_rss_bytes": int(profile.peak_rss_bytes.max()),
            }
        )
    earlier = RUN / "cpu-local/cpu_rehearsal_results.csv"
    if earlier.is_file():
        b = pd.read_csv(earlier).query("variant == 'B' and rows == 4000").iloc[0]
        records.append(
            {
                "environment": "local_cpu",
                "threads": 2,
                "variant": "B",
                "rows": 4000,
                "status": "validated",
                "valid_rows": int(b.valid_rows),
                "inference_seconds": b.estimated_variant_seconds,
                "cold_load_seconds": b.cold_load_seconds,
                "peak_rss_bytes": int(b.peak_rss_bytes),
            }
        )
    output = REPORT / "cpu_scalability.csv"
    fields = list(dict.fromkeys(key for record in records for key in record))
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    diagnostic["results"] = output.as_posix()
    save(state)
    print(json.dumps(parity_record, indent=2))
    print(output.read_text())


if __name__ == "__main__":
    main()
