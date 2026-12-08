"""Shared Azure SDK job plumbing and worker-side runtime checks.

The worker scripts and this module are shipped together as Azure's code snapshot, so
keep dependencies used only by the SDK client inside their functions.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import shlex
import shutil
import threading
import time
from hashlib import file_digest
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit
from uuid import uuid4

import yaml

LOG = logging.getLogger(__name__)
_TERMINAL = {"Completed", "Failed", "Canceled", "Cancelled", "NotResponding"}
_PORT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PRESET = re.compile(r"(?:yolov8|yolo11|yolo26)[nslmx]\.pt")


class AzureJobStopped(RuntimeError):
    """The caller must not use any job outputs after the wait was stopped."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


def _background(func):
    result: queue.Queue = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            result.put((True, func()))
        except Exception as exc:
            result.put((False, exc))

    threading.Thread(target=run, daemon=True).start()
    return result


def wait_for_job(jobs, name: str, *, seconds: float, stream: bool, should_cancel=None):
    """Poll to a deadline; SDK log streaming never controls the workflow lifetime."""
    deadline = time.monotonic() + seconds
    if stream:

        def stream_logs() -> None:
            try:
                jobs.stream(name)
            except Exception as error:
                LOG.warning("Azure logs could not be streamed for %s: %s", name, error)

        _background(stream_logs)
    reason = "TimedOut"
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            if should_cancel is not None and should_cancel():
                reason = "CancelRequested"
                break
            pending = _background(lambda: jobs.get(name))
            while (remaining := deadline - time.monotonic()) > 0:
                if should_cancel is not None and should_cancel():
                    reason = "CancelRequested"
                    break
                try:
                    ok, current = pending.get(timeout=min(remaining, 1.0))
                except queue.Empty:
                    continue
                if not ok:
                    raise current
                if current.status in _TERMINAL and time.monotonic() <= deadline:
                    return current
                LOG.info("Azure job %s status: %s", name, current.status)
                break
            if reason == "CancelRequested":
                break
            # Sleep in short increments when the caller supplied a cancel signal.
            interval = 5.0 if should_cancel is None else 1.0
            if (remaining := deadline - time.monotonic()) > 0:
                time.sleep(min(interval, remaining))
    except (Exception, KeyboardInterrupt):
        request_cancel(jobs, name)
        raise
    acknowledged = request_cancel(jobs, name)
    suffix = "cancellation requested" if acknowledged else "cancellation not confirmed"
    raise AzureJobStopped(reason, f"Azure job {name!r}: {reason}; {suffix}.")


def request_cancel(jobs, name: str) -> bool:
    """Request SDK v2 cancellation, not an indefinite wait on the returned LRO."""
    try:
        ok, result = _background(lambda: jobs.begin_cancel(name)).get(timeout=3.0)
        if ok:
            return True
        LOG.warning("Could not request cancellation of Azure job %s: %s", name, result)
    except queue.Empty:
        LOG.warning("Azure cancellation API did not respond for job %s", name)
    return False


def output_port(name: str) -> str:
    if not isinstance(name, str) or not _PORT.fullmatch(name) or name == "artifacts":
        raise ValueError(f"Invalid Azure named output: {name!r}")
    return name


def download_output(jobs, job_name: str, name: str, root: Path) -> Path:
    """Download exactly one output into a fresh run-specific SDK scope."""
    name = output_port(name)
    scratch = root / f"_azure_download_{uuid4().hex}"
    scratch.mkdir()
    try:
        jobs.download(job_name, output_name=name, download_path=str(scratch))
        paths = [p for p in (scratch / "named-outputs" / name, scratch / name) if p.is_dir()]
        if len(paths) != 1 or paths[0].is_symlink():
            raise ValueError(f"Azure job {job_name!r} did not return one named output {name!r}.")
        return paths[0]
    except Exception:
        shutil.rmtree(scratch, ignore_errors=True)
        raise


def copy_outputs(
    source: Path, target: Path, required: tuple[str, ...], optional: tuple[str, ...]
) -> dict[str, dict[str, str]]:
    """Copy only files emitted at the named output root; never reuse previous attempts."""
    for name in required:
        f = source / name
        if f.is_symlink() or not f.is_file() or not f.stat().st_size:
            raise ValueError(f"{name} not found in current Azure output or empty")
    copied = {}
    for name in (*required, *optional):
        f = source / name
        if f.is_symlink() or not f.is_file():
            continue
        out = target / name
        # Replace, don't open and follow a preexisting symlink at the destination.
        tmp = target / f".artifact_{uuid4().hex}"
        try:
            shutil.copy2(f, tmp)
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
        copied[name] = {"path": str(out), "sha256": hash_file(out)}
    return copied


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require_versioned_asset(value: str) -> str:
    """Accept explicit workspace or registry versions, not aliases or datastore paths."""
    segment = r"[a-zA-Z0-9_.-]+"
    short = re.fullmatch(rf"azureml:{segment}:({segment})", value)
    full = re.fullmatch(
        rf"azureml://(?:subscriptions/{segment}/resourcegroups/{segment}/workspaces/{segment}"
        rf"|registries/{segment})/(?:data|models)/{segment}/versions/({segment})",
        value,
        flags=re.IGNORECASE,
    )
    match = short or full
    if not match or match[1].lower() in {"latest", ".", ".."}:
        raise ValueError("Azure inputs must use an explicitly versioned data or model asset.")
    return value


def file_input(value: str) -> str:
    if value.startswith("azureml:"):
        return require_versioned_asset(value)
    if not Path(value).is_file():
        raise ValueError("Azure job file input must be a local file or versioned Azure asset.")
    return value


def staged_dataset(configured: str | None, supplied: str) -> str:
    if configured:
        require_versioned_asset(configured)
    if supplied.startswith("azureml:"):
        require_versioned_asset(supplied)
        if configured and configured != supplied:
            raise ValueError("Configured Azure data asset conflicts with the pinned input asset.")
    elif urlsplit(supplied).netloc:
        raise ValueError("Azure dataset must be a local folder or versioned Azure data asset.")
    return configured or supplied


def ensure_submission_ready(downloads: bool, should_cancel) -> None:
    if not downloads:
        raise ValueError("Azure output download is disabled; job was not submitted.")
    if should_cancel is not None and should_cancel():
        raise AzureJobStopped("CancelRequested", "Cancellation requested before Azure submission.")


def seed_model(model: str):
    """Use a known Ultralytics preset or transfer a trusted checkpoint as a URI_FILE."""
    if Path(model).is_file() or model.startswith("azureml:"):
        from azure.ai.ml import Input
        from azure.ai.ml.constants import AssetTypes

        return '"${{inputs.seed_weights}}"', Input(type=AssetTypes.URI_FILE, path=file_input(model))
    if _PRESET.fullmatch(model):
        return shlex.quote(model), None
    raise ValueError("Azure model must be a supported YOLO preset, a local file or azureml URI.")


def azure_device(device: str) -> str:
    # Accept the established Ultralytics aliases only for GPU zero.
    if device in {"cuda", "cuda:0", "0"}:
        return "cuda"
    if device == "cpu":
        return device
    raise ValueError(f"Unsupported Azure device {device!r}; use cpu or cuda.")


def runtime_device(device: str) -> str:
    if azure_device(device) == "cpu":
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but Torch cannot see a usable CUDA device.")
    # Visibility alone isn't enough: validate driver/toolkit/device compatibility.
    torch.empty(1, device="cuda:0")
    torch.cuda.synchronize(0)
    return "0"


def verify_actual_device(device: str, actual) -> str:
    resolved = str(actual).split(":", maxsplit=1)[0].lower()
    if resolved != azure_device(device):
        raise RuntimeError(f"Requested {device!r} execution, runtime selected {str(actual)!r}.")
    return str(actual)


def runtime_data_yaml(dataset_path: str, source_path: str, output: Path) -> Path:
    """Resolve all split paths inside the mounted dataset, including an explicit test split."""
    root = Path(dataset_path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Azure dataset mount is not a directory.")
    src = yaml.safe_load(Path(source_path).read_text(encoding="utf-8"))
    if not isinstance(src, dict) or not src.get("names"):
        raise ValueError("Azure dataset YAML must define ordered class names.")
    runtime = {"path": str(root), "names": src["names"]}
    if "nc" in src:
        runtime["nc"] = src["nc"]
    for split in ("train", "val", "test"):
        raw = src.get(split, f"images/{split}" if split != "test" else None)
        if raw is None and split == "test":
            continue
        items = raw if isinstance(raw, list) else [raw]
        paths = []
        for item in items:
            if (
                not isinstance(item, str)
                or not item
                or Path(item).is_absolute()
                or PureWindowsPath(item).drive
                or "\\" in item
            ):
                raise ValueError(f"Azure dataset {split} requires a relative directory.")
            path = (root / item).resolve()
            if not path.is_relative_to(root) or not path.is_dir():
                raise ValueError(f"Azure dataset {split} is not a directory inside the mount.")
            paths.append(str(path))
        if not paths:
            raise ValueError(f"Azure dataset {split} is empty.")
        runtime[split] = paths if isinstance(raw, list) else paths[0]
    dest = output / "runtime_data.yaml"
    dest.write_text(yaml.safe_dump(runtime, allow_unicode=True), encoding="utf-8")
    return dest


def write_runtime_receipt(
    output: Path,
    requested: str,
    actual: str,
    weights: Path,
    data: dict,
) -> None:
    receipt = {
        "schema_version": 1,
        "requested_device": azure_device(requested),
        "actual_device": actual,
        "weights_sha256": hash_file(weights),
        **data,
    }
    (output / "azure_runtime.json").write_text(json.dumps(receipt), encoding="utf-8")


def worker_receipt(source: Path, expected_device: str, expected_hash: str | None) -> dict:
    receipt = source / "azure_runtime.json"
    if not receipt.is_file() or receipt.is_symlink():
        raise ValueError("Fresh Azure output did not include a runtime receipt.")
    data = json.loads(receipt.read_text(encoding="utf-8"))
    if (
        data.get("schema_version") != 1
        or data.get("requested_device") != azure_device(expected_device)
        or not re.fullmatch(r"[0-9a-f]{64}", data.get("weights_sha256") or "")
        or (expected_hash is not None and data.get("weights_sha256") != expected_hash)
    ):
        raise ValueError("Azure runtime receipt does not match this job's device/checkpoint.")
    verify_actual_device(expected_device, data.get("actual_device"))
    return data


def digest_args(inp, *, weights: str | None = None) -> str:
    expected = {
        "dataset": getattr(inp, "dataset_sha256", None),
        "data-yaml": getattr(inp, "data_yaml_sha256", None),
        "weights": hash_file(Path(weights)) if weights and Path(weights).is_file() else None,
    }
    if not expected["data-yaml"] and Path(inp.data_yaml_path).is_file():
        expected["data-yaml"] = hash_file(Path(inp.data_yaml_path))
    return "".join(f" --{name}-sha256 {value}" for name, value in expected.items() if value)


def verify_data(
    dataset_path: str, yaml_path: str, expected_dataset: str | None, expected_yaml: str | None
) -> dict:
    if expected_yaml and hash_file(Path(yaml_path)) != expected_yaml:
        raise ValueError("Mounted data.yaml does not match the submitted digest.")
    if expected_dataset and dataset_digest(Path(dataset_path)) != expected_dataset:
        raise ValueError("Mounted dataset does not match the submitted dataset digest.")
    return {"dataset_sha256": expected_dataset, "data_yaml_sha256": expected_yaml}


def dataset_digest(root: Path) -> str:
    from hashlib import sha256

    digest = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Pinned Azure datasets cannot contain symlinks or special files.")
        if path.is_dir():
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hash_file(path).encode("utf-8"))
    return digest.hexdigest()


def verify_receipt_data(receipt: dict, inp) -> None:
    for k in ("dataset_sha256", "data_yaml_sha256"):
        expected = getattr(inp, k, None)
        if expected is not None and receipt.get(k) != expected:
            raise ValueError(f"Fresh Azure output does not prove the pinned {k}.")
