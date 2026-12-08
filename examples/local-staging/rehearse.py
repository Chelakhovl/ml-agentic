#!/usr/bin/env python3
"""Rehearse a real model cutover and rollback on a loopback scoring endpoint."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from agentic_mlops.azure_jobs import score
from agentic_mlops.contracts.deployment import (
    DeploymentBackend,
    DeploymentInput,
    DeploymentTarget,
    ExportFormat,
)
from agentic_mlops.tools.deployer import ModelDeployer

ENDPOINT = "local-staging-rehearsal"
BASELINE = "yolo11n.pt"
CANDIDATE = "yolo11n-cls.pt"
IMAGE = "bus.jpg"
BUS_ID = 5
MIN_BUS_CONFIDENCE = 0.65
FIXTURES = {
    BASELINE: (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    CANDIDATE: (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-cls.pt",
        "c62d41bf9625777760018bf914d2e6cd472420ccd01706d97a61cb6c82502bd7",
    ),
    IMAGE: (
        "https://raw.githubusercontent.com/ultralytics/assets/f87be446817321d32d1b6c0d4fec6d0ae1792f71/im/bus.jpg",
        "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63",
    ),
}
MAX_FIXTURE_BYTES = 20 * 1024 * 1024


class RehearsalError(RuntimeError):
    """A rehearsal cannot establish that the expected service is live."""


class GoldenMismatch(RehearsalError):
    """The expected model served successfully but failed the golden detection."""


class Scorer(Protocol):
    def activate(self, weights: Path) -> None: ...

    def predict(self, image: Path) -> list[dict]: ...


@dataclass(frozen=True)
class Release:
    number: int
    weights: Path
    model_sha256: str

    def identity(self) -> dict:
        return {"release": self.number, "model_sha256": self.model_sha256}


def digest(path: Path) -> str:
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def atomic_write(path: Path, payload: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)


def pinned_inputs(directory: Path, *, download: bool) -> dict[str, Path]:
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected) in FIXTURES.items():
        path = directory / name
        if not path.exists() and download:
            with urlopen(url, timeout=60) as source:
                payload = source.read(MAX_FIXTURE_BYTES + 1)
            if len(payload) > MAX_FIXTURE_BYTES or hashlib.sha256(payload).hexdigest() != expected:
                raise RehearsalError(f"Downloaded fixture {name} failed its pinned SHA-256 check.")
            atomic_write(path, payload)
        if not path.is_file() or digest(path) != expected:
            raise RehearsalError(f"Local fixture {name} is missing or has the wrong SHA-256.")
        paths[name] = path
    return paths


class RepositoryScorer:
    """Use the same init/run used by the managed serving container."""

    def activate(self, weights: Path) -> None:
        os.environ["AZUREML_MODEL_DIR"] = str(weights.parent)
        score.init()
        if score.model is None or Path(score.model.ckpt_path).resolve() != weights.resolve():
            raise RehearsalError("The scorer did not load the verified artifact.")

    def predict(self, image: Path) -> list[dict]:
        response = score.run(
            json.dumps(
                {
                    "image_base64": base64.b64encode(image.read_bytes()).decode("ascii"),
                    "image_id": IMAGE,
                    "conf": 0.25,
                }
            )
        )
        if (
            not isinstance(response, dict)
            or response.get("error")
            or not isinstance(response.get("detections"), list)
        ):
            raise RehearsalError("The repository scorer returned a prediction error.")
        return response["detections"]


class LoopbackScoring:
    def __init__(self, scorer: Scorer, golden: Path):
        self.release: Release | None = None
        self.golden = golden
        self.image_sha256 = digest(golden)
        self.lock = threading.Lock()
        self.scorer = scorer

    def activate(self, release: Release) -> None:
        with self.lock:
            if digest(release.weights) != release.model_sha256:
                raise RehearsalError("The staged artifact does not match its release digest.")
            self.scorer.activate(release.weights)
            self.release = release

    def health(self) -> dict:
        with self.lock:
            if self.release is None:
                raise RehearsalError("No active scoring release.")
            return self.release.identity()

    def predict(self) -> dict:
        with self.lock:
            if self.release is None:
                raise RehearsalError("No active scoring release.")
            if digest(self.golden) != self.image_sha256:
                raise RehearsalError("The golden fixture changed.")
            return {
                **self.release.identity(),
                "image_sha256": self.image_sha256,
                "detections": self.scorer.predict(self.golden),
            }


@contextmanager
def local_service(service: LoopbackScoring):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            pass

        def reply(self, status, data):
            raw = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            if self.path != "/health":
                self.reply(404, {"error": "Unknown route."})
                return
            try:
                self.reply(200, service.health())
            except RehearsalError:
                self.reply(503, {"error": "No active scoring release."})

        def do_POST(self):  # noqa: N802
            if self.path != "/score":
                self.reply(404, {"error": "Unknown route."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("Invalid request length.")
                if json.loads(self.rfile.read(length)) != {"fixture": IMAGE}:
                    raise ValueError("This endpoint only accepts the pinned golden fixture.")
            except (UnicodeError, ValueError):
                self.reply(400, {"error": "Invalid golden fixture request."})
                return
            try:
                self.reply(200, service.predict())
            except (RehearsalError, ValueError):
                self.reply(502, {"error": "Scoring failed."})

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()
            thread.join()


def request_json(base: str, path: str, body: dict | None = None) -> dict:
    payload = json.dumps(body).encode() if body is not None else None
    request = Request(base + path, data=payload, headers={"Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
            result = json.loads(response.read())
    except (URLError, TimeoutError, ValueError) as exc:
        raise RehearsalError("The local scoring HTTP request failed.") from exc
    if not isinstance(result, dict):
        raise RehearsalError("The scoring response is not a JSON object.")
    return result


def require_golden(base: str, release: Release, image_sha256: str) -> dict:
    health = request_json(base, "/health")
    prediction = request_json(base, "/score", {"fixture": IMAGE})
    expected = release.identity()
    for response in (health, prediction):
        if any(response.get(key) != val for key, val in expected.items()):
            raise RehearsalError("The live release failed its identity check.")
    if prediction.get("image_sha256") != image_sha256:
        raise RehearsalError("The live response used a different golden fixture.")
    detections = prediction.get("detections")
    if not isinstance(detections, list):
        raise RehearsalError("The scoring response did not produce a detection list.")
    if not any(
        item.get("class_id") == BUS_ID and item.get("confidence", 0) >= MIN_BUS_CONFIDENCE
        for item in detections
        if isinstance(item, dict)
    ):
        raise GoldenMismatch(f"Expected bus class {BUS_ID} at confidence ≥ {MIN_BUS_CONFIDENCE}.")
    return prediction


def create_release(root: Path, fixture: Path, expected_sha: str, version_number: int) -> Release:
    outcome = ModelDeployer().deploy(
        DeploymentInput(
            model_path=str(fixture),
            model_name="staging-rehearsal",
            model_version=version_number,
            deployment_dir=str(root),
            endpoint_name=ENDPOINT,
            backend=DeploymentBackend.LOCAL,
            target=DeploymentTarget.STAGING,
            export_format=ExportFormat.PT,
        )
    )
    if not (outcome.success and outcome.release and outcome.exported_model_path):
        raise RehearsalError("The local staging backend could not create a release.")
    weights = Path(outcome.exported_model_path)
    if digest(weights) != expected_sha:
        raise RehearsalError("The exported model is not the pinned checkpoint.")
    return Release(outcome.release, weights, expected_sha)


def rehearse(root: Path, inputs: dict[str, Path], scorer: Scorer) -> dict:
    root.mkdir(parents=True, exist_ok=False)
    image_sha = FIXTURES[IMAGE][1]
    output = {
        "checked_at": datetime.now(UTC).isoformat(),
        "scope": "loopback local staging; no Azure or production deployment",
        "fixture_sha256": image_sha,
        "contract": {"class_id": BUS_ID, "minimum_confidence": MIN_BUS_CONFIDENCE},
        "success": False,
    }
    try:
        baseline = create_release(root, inputs[BASELINE], FIXTURES[BASELINE][1], 1)
        pointer = root / ENDPOINT / "current.json"
        previous_pointer = pointer.read_bytes()
        service = LoopbackScoring(scorer, inputs[IMAGE])
        service.activate(baseline)
        with local_service(service) as url:
            output["baseline"] = require_golden(url, baseline, image_sha)
            try:
                candidate = create_release(root, inputs[CANDIDATE], FIXTURES[CANDIDATE][1], 2)
                service.activate(candidate)
                output["candidate"] = request_json(url, "/score", {"fixture": IMAGE})
                try:
                    require_golden(url, candidate, image_sha)
                except GoldenMismatch as exc:
                    output["candidate_rejected_reason"] = str(exc)
                else:
                    raise RehearsalError("The deliberately incompatible candidate passed scoring.")
            finally:
                atomic_write(pointer, previous_pointer)
                service.activate(baseline)
                output["restored"] = require_golden(url, baseline, image_sha)
                if pointer.read_bytes() != previous_pointer:
                    raise RehearsalError("The original release pointer did not survive rollback.")
                if output["baseline"] != output["restored"]:
                    raise RehearsalError("Restored scoring differs from the baseline response.")
        output["success"] = True
        return output
    except (OSError, RehearsalError, RuntimeError) as exc:
        output["error"] = str(exc)
        raise
    finally:
        atomic_write(root / "staging_report.json", json.dumps(output, indent=2).encode() + b"\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="Must not already exist.")
    parser.add_argument(
        "--download-fixtures", action="store_true", help="Fetch public pinned assets."
    )
    args = parser.parse_args()
    try:
        inputs = pinned_inputs(args.fixtures.resolve(), download=args.download_fixtures)
        root = args.work_dir.resolve()
        if root.exists():
            raise RehearsalError("Choose a new work directory for this rehearsal.")
        os.environ.update(
            APPLICATIONINSIGHTS_CONNECTION_STRING="",
            AZUREML_ENDPOINT_NAME=ENDPOINT,
            YOLO_OFFLINE="true",
            YOLO_AUTOINSTALL="false",
            YOLO_CONFIG_DIR=str(args.fixtures.resolve()),
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
        )
        report = rehearse(root, inputs, RepositoryScorer())
        dependencies = {"python": platform.python_version()}
        for package in ("ultralytics", "torch"):
            dependencies[package] = version(package)
        report["dependencies"] = dependencies
        atomic_write(root / "staging_report.json", json.dumps(report, indent=2).encode() + b"\n")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Staging rehearsal failed: {exc}", file=sys.stderr)
        return 1
    print(f"Golden scoring and rollback verified: {root / 'staging_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
