"""Checks that workflow pages still work without client-side enhancements."""

from fastapi.testclient import TestClient

from agentic_mlops.web.app import create_app


def test_dry_run_mode_and_command_are_native_form_values(tmp_path):
    client = TestClient(create_app(runs_dir=str(tmp_path)))
    form = client.get("/workflows/new")
    assert form.status_code == 200
    assert 'type="radio" name="dry_run" value="true" checked' in form.text
    assert 'type="radio" name="dry_run" value="false"' in form.text
    assert '<label for="workflow-id">' in form.text

    command = client.post(
        "/workflows/new",
        data={"workflow_id": "run-long-with-spaces", "dry_run": "false"},
    )
    assert command.status_code == 200
    assert "Run this command to start the workflow" in command.text
    assert not list(tmp_path.iterdir())


def test_prune_preview_accepts_an_empty_unused_form_field(tmp_path):
    client = TestClient(create_app(runs_dir=str(tmp_path)))
    preview = client.get("/workflows/prune?keep_last=5&older_than_days=")
    assert preview.status_code == 200
    assert "Preview (dry run)" in preview.text
    invalid = client.get("/workflows/prune?keep_last=nope&older_than_days=")
    assert invalid.status_code == 200
    assert 'role="alert"' in invalid.text
    assert "must be whole numbers" in invalid.text
