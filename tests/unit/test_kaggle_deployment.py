"""Verify release ZIP integrity before using remote artifacts."""

import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


def load():
    spec = importlib.util.spec_from_file_location(
        "kaggle_deploy", Path("scripts/kaggle_deploy.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_remote_zip_digest(tmp_path):
    deployment = load()
    archive = tmp_path / "release.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("manifest.json", b"manifest")
        bundle.writestr("model.joblib", b"model")
    manifest = {"sha256": {"model.joblib": hashlib.sha256(b"model").hexdigest()}}
    deployment.check_zip(archive, b"manifest", manifest)
    with pytest.raises(ValueError, match="Manifest mismatch"):
        deployment.check_zip(archive, b"other", manifest)
    manifest["sha256"]["model.joblib"] = "bad"
    with pytest.raises(ValueError, match="File digest mismatch"):
        deployment.check_zip(archive, b"manifest", manifest)


def test_lexical_metadata_has_only_cpu_inputs(tmp_path, monkeypatch):
    deployment = load()
    monkeypatch.setattr(deployment, "RUN", tmp_path)
    stage, ref = deployment.notebook(
        "A",
        {
            "notebooks": {},
            "datasets": {
                "lexical": {"ref": "fad1928/llmprint-v22-lexical", "packed": False}
            },
        },
    )
    metadata = json.loads((stage / "kernel-metadata.json").read_text())
    assert metadata["id"] == ref
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is metadata["enable_gpu"] is False
    assert metadata["dataset_sources"] == ["fad1928/llmprint-v22-lexical"]
    assert metadata["competition_sources"] == ["name-that-llm"]


def test_resume_reconciles_submission_without_resubmitting(tmp_path, monkeypatch):
    deployment = load()
    monkeypatch.setattr(deployment, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(deployment, "REPORT", tmp_path)

    def command(*args):
        assert args[:2] == ("competitions", "submissions")
        return (
            "ref,description,status,publicScore\n"
            "123,LLMPrint V2.2 pinned A notebook v1,SubmissionStatus.COMPLETE,0.37\n"
        )

    monkeypatch.setattr(deployment, "kaggle", command)
    state = {"submissions": {"A": {"status": "SUBMIT_PENDING"}}}
    deployment.submit("A", {"version": 1}, state)
    assert json.loads(deployment.STATE.read_text())["submissions"]["A"]["ref"] == "123"


def test_poll_retries_rate_limits(monkeypatch):
    deployment = load()
    responses = iter(
        [
            RuntimeError("429 Too Many Requests"),
            RuntimeError("ConnectionResetError(10054, 'Connection closed')"),
            "COMPLETE",
        ]
    )
    sleeps = []

    def status(*args):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(deployment, "kaggle", status)
    monkeypatch.setattr(deployment.time, "sleep", sleeps.append)
    assert deployment.poll("kernels", "status", terminal=lambda s: s == "COMPLETE")
    delay = deployment.CONFIG["poll_seconds"]
    assert sleeps == [delay, delay * 2]


def test_sensitive_error_fields_are_redacted():
    deployment = load()
    result = deployment.redact(
        'Authorization: Bearer test-value\n{"api_key":"test-key"}\nstatus: 401'
    )
    assert "test-value" not in result
    assert "test-key" not in result
    assert "status: 401" in result


def test_exhausted_quota_prevents_submission(tmp_path, monkeypatch):
    deployment = load()
    monkeypatch.setattr(deployment, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(deployment, "REPORT", tmp_path)

    def command(*args):
        assert args[:2] == ("competitions", "submission-limits")
        return "Submissions today: 5\nLifetime submissions: 6\nRemaining today: 0"

    monkeypatch.setattr(deployment, "kaggle", command)
    state = {"submissions": {}}
    with pytest.raises(RuntimeError, match="quota is exhausted"):
        deployment.submit("D", {"version": 1}, state)
    assert state["submissions"] == {}
    assert state["quota"]["remaining"] == 0


def test_prepared_rollout_stops_before_e_on_d_failure(monkeypatch):
    deployment = load()
    state = {
        "submissions": {"C": {"publicScore": "0.387"}},
        "notebooks": {
            "D": {
                "ref": "owner/d",
                "version": 1,
                "status": "COMPLETE",
                "output_sha256": "d",
            }
        },
        "experiments": {
            "E": {
                "remote_notebook": "owner/e/1",
                "remote_validated_rows": 3,
                "remote_output_sha256": "e",
            }
        },
    }
    checked = []

    def status(*args):
        checked.append(args[-1])
        return "COMPLETE"

    def fail(kind, record, saved_state, wait_for_quota=False):
        assert kind == "D" and wait_for_quota
        raise RuntimeError("D failed")

    monkeypatch.setattr(deployment, "kaggle", status)
    monkeypatch.setattr(deployment, "submit", fail)
    with pytest.raises(RuntimeError, match="D failed"):
        deployment.submit_prepared_rollout(state)
    assert checked == ["owner/d/1"]
