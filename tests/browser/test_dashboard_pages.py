"""Cross-page browser checks for the dashboard shell, responsive layouts, and recovery."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
import yaml

from agentic_mlops.contracts.orchestrator import OrchestratorInput
from agentic_mlops.web.app import create_app

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BROWSER_E2E") != "1", reason="Set RUN_BROWSER_E2E=1 for Chromium tests."
)
PASSWORD = "local-dashboard-fixtures-only"
JOB = "web-11111111111111111111111111111111"
DATE = "2026-01-01T10:00:00+00:00"
PAGES = [
    "/",
    "/training",
    f"/training/{JOB}",
    "/workflows/new",
    "/workflows/compare?a=run-first&b=run-review",
    "/workflows/prune",
    "/workflows/run-first",
    "/approve/run-review",
    "/registry",
    "/registry/compare",
    "/registry/rank",
    "/registry/model-a",
    "/datasets",
    "/datasets/demo-set",
    "/datasets/demo-set/quality",
    "/datasets/demo-set/diff",
    "/monitoring",
    "/monitoring/run-first/monitoring",
    "/monitoring/hard-samples",
    "/costs",
]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def build_app(tmp_path, *, populated=True):
    runs, assets, datasets = (tmp_path / n for n in ("runs", "models", "datasets"))
    catalog = tmp_path / "catalog.yaml"
    (tmp_path / "images").mkdir()
    for filename in ("data.yaml", "train.yaml", "policy.yaml"):
        (tmp_path / filename).write_text("{}")
    catalog.write_text(
        yaml.safe_dump(
            {
                "Demo inspection": {
                    "dataset_path": "images",
                    "data_yaml": "data.yaml",
                    "training_config": "train.yaml",
                    "promotion_policy": "policy.yaml",
                }
            }
        )
    )
    app = create_app(
        runs_dir=str(runs),
        registry_dir=str(assets),
        datasets_dir=str(datasets),
        dashboard_password=PASSWORD,
        training_catalog=str(catalog),
    )
    if not populated:
        return app
    for identifier, status in [("run-first", "completed"), ("run-review", "pending_approval")]:
        root = runs / identifier
        write(
            root / "state.json",
            {
                "workflow_id": identifier,
                "status": status,
                "current_state": "MODEL_APPROVAL_REQUIRED"
                if status != "completed"
                else "COMPLETED",
                "steps": ["dataset_validation", "training", "evaluation", "approval"],
                "completed_steps": ["dataset_validation", "training", "evaluation"],
                "step_status": {"training": "COMPLETED", "evaluation": "COMPLETED"},
                "step_outputs": {"evaluation": {"success": True, "recommendation": "promote"}},
                "started_at": DATE,
                "updated_at": DATE,
            },
        )
        (root / "audit_log.jsonl").write_text(
            json.dumps({"event": "workflow_started", "timestamp": DATE}) + "\n"
        )
    write(
        runs / "run-first/artifacts/monitoring/monitoring_report.json",
        {
            "success": True,
            "status": "completed",
            "endpoint_name": "test-endpoint",
            "total_predictions": 100,
            "generated_at": DATE,
            "drift_detected": False,
            "recommended_action": "no_action",
            "hard_samples": [],
            "metrics": {"avg_confidence": 0.86, "p95_latency_ms": 44},
            "class_distribution": {"scratch": 0.6, "dent": 0.4},
        },
    )
    write(
        runs / "run-first/artifacts/monitoring/hard_samples_manifest.json",
        [{"image_id": "image-01", "reason": "low_confidence"}],
    )
    write(
        runs / "run-first/artifacts/cost_report.json",
        {
            "workflow_id": "run-first",
            "total_cost_usd": 0.7,
            "steps": [],
            "generated_at": DATE,
        },
    )
    for name, score in [("model-a", 0.84), ("model-b", 0.87)]:
        folder = assets / name
        meta = {"model_name": name, "version": 1, "registered_at": DATE, "map50": score}
        write(folder / "latest.json", meta)
        write(folder / "versions/1/registration_output.json", {**meta, "sha256": "abcdef123"})
        write(
            folder / "versions/1/lineage.json",
            {
                **meta,
                "map50_95": 0.7,
                "precision": 0.85,
                "recall": 0.8,
            },
        )
    dst = datasets / "demo-set"
    for v in (1, 2):
        info = {
            "dataset_name": "demo-set",
            "version": v,
            "registered_at": DATE,
            "hash": f"{v}abcd",
            "validation_status": "passed",
            "classes": ["scratch", "dent"],
            "total_images": 120,
        }
        write(dst / f"versions/{v}/lineage.json", info)
    write(dst / "latest.json", info)
    app.state.training_queue.submit(
        "Demo inspection",
        OrchestratorInput(workflow_id=JOB, runs_dir=str(runs)),
        actor="fixture-operator",
    )
    return app


@contextmanager
def serve(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server.started
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def launch(playwright):
    return playwright.chromium.launch(
        executable_path=os.environ.get("E2E_BROWSER_EXECUTABLE"), headless=True
    )


def test_all_dashboard_views_share_a_responsive_shell(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    screenshots = os.environ.get("DASHBOARD_SCREENSHOTS")
    with serve(build_app(tmp_path)) as base, sync_playwright() as p, launch(p) as browser:
        context = browser.new_context(
            http_credentials={"username": "admin", "password": PASSWORD},
            viewport={"width": 1440, "height": 900},
            color_scheme="light",
        )
        page = context.new_page()
        errors = []
        requests = []
        page.on("pageerror", lambda error: errors.append((page.url, str(error))))
        page.on("request", lambda request: requests.append(request.url))
        for width, height, theme in [(1440, 900, "light"), (360, 800, "light"), (768, 900, "dark")]:
            page.set_viewport_size({"width": width, "height": height})
            page.emulate_media(color_scheme=theme)
            for path in PAGES:
                response = page.goto(base + path)
                assert response.status == 200, path
                expect(page.get_by_role("main")).to_be_visible()
                assert page.locator("main h1").count() == 1, (path, page.title())
                sizes = page.evaluate("() => [document.documentElement.scrollWidth, innerWidth]")
                assert sizes[0] <= sizes[1] + 1, (path, width, sizes)
                if screenshots and path in {"/", "/training", "/datasets"}:
                    name = path.strip("/") or "dashboard"
                    page.screenshot(path=str(Path(screenshots) / f"{name}-{width}.png"))
        assert not errors
        assert all(address.startswith(base + "/") for address in requests), requests

        page.set_viewport_size({"width": 360, "height": 800})
        page.emulate_media(color_scheme="light")
        page.goto(base + "/training")
        menu = page.get_by_role("button", name="Open navigation")
        menu.click()
        expect(menu).to_have_attribute("aria-expanded", "true")
        expect(page.get_by_role("navigation", name="Workspace navigation")).to_be_visible()
        expect(page.get_by_role("button", name="Close navigation")).to_be_focused()
        page.keyboard.press("Escape")
        expect(menu).to_have_attribute("aria-expanded", "false")
        expect(menu).to_be_focused()

        color = page.get_by_role("button", name="Dark theme")
        color.click()
        expect(color).to_have_attribute("aria-pressed", "true")
        page.reload()
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        expect(color).to_have_attribute("aria-pressed", "true")

        page.goto(base + "/workflows/new")
        page.get_by_role("radio", name="Show a command for real training").check()
        page.locator('form[action="/workflows/new"] button[type="submit"]').click()
        page.evaluate("() => { navigator.clipboard.writeText = async () => { throw Error(); }; }")
        page.get_by_role("button", name="Copy", exact=True).click()
        expect(page.get_by_role("button", name="Copy manually")).to_be_visible()
        selected = page.evaluate("String(window.getSelection())")
        assert selected.startswith("agentic-mlops run-workflow")
        assert "Copy manually" not in selected

        assert page.goto(base + "/workflows/not-found").status == 404
        expect(page.get_by_role("link", name="Back to dashboard")).to_be_visible()
        response = page.request.get(
            base + "/api/workflows/not-found/status", headers={"Accept": "text/html"}
        )
        assert response.status == 404
        assert response.headers["content-type"].startswith("application/json")


def test_empty_workspace_renders_clear_recovery_with_scripts_off(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    with serve(build_app(tmp_path, populated=False)) as base, sync_playwright() as p:
        with launch(p) as browser:
            context = browser.new_context(
                java_script_enabled=False,
                viewport={"width": 360, "height": 800},
                http_credentials={"username": "admin", "password": PASSWORD},
            )
            page = context.new_page()
            for path in ("/", "/datasets", "/registry", "/monitoring", "/training", "/costs"):
                assert page.goto(base + path).status == 200
                expect(page.get_by_role("navigation", name="Workspace navigation")).to_be_visible()
                expect(page.get_by_role("main")).to_be_visible()
                assert "No " in page.locator("main").inner_text()
