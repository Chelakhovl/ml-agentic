"""Two browser sessions exercise the opt-in local marketplace."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from test_dashboard_pages import launch, serve

from agentic_mlops.web.hub_app import create_hub_app

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_BROWSER_E2E") != "1", reason="Set RUN_BROWSER_E2E=1 for Chromium tests."
)
INVITE = "not-a-real-invitation-012345"
PASSWORD = "local-test-only-passphrase"
NAME = "Team inspection demo"
WEIGHTS = b"opaque-test-file"


def test_members_publish_share_and_review_on_mobile(tmp_path):
    from playwright.sync_api import expect, sync_playwright

    app = create_hub_app(tmp_path / "hub", INVITE)
    with serve(app) as base, sync_playwright() as p, launch(p) as browser:
        tabs = {}
        for name in ("alice", "bob"):
            browser_context = browser.new_context(
                viewport={"width": 390, "height": 844},
                accept_downloads=True,
            )
            page = browser_context.new_page()
            page.goto(base + "/register")
            page.get_by_label("Username").fill(name)
            page.get_by_label("Password", exact=True).fill(PASSWORD)
            page.get_by_label("Invite code").fill(INVITE)
            page.get_by_role("button", name="Create account").click()
            expect(page.get_by_role("heading", name="My models")).to_be_visible()
            tabs[name] = page

        alice, bob = tabs["alice"], tabs["bob"]
        alice.goto(base + "/models/new")
        for label, value in [
            ("Model name", NAME),
            ("Version", "0.1"),
            ("Description", "Inspection notes"),
            ("Evaluation results", "mAP50 0.8"),
            ("License or usage terms", "Internal evaluation"),
        ]:
            alice.get_by_label(label).fill(value)
        alice.get_by_label("Model file").set_input_files(
            {"name": "fixture.pt", "mimeType": "application/octet-stream", "buffer": WEIGHTS}
        )
        alice.get_by_role("button", name="Upload private draft").click()
        alice.wait_for_url(re.compile(r"/models/[a-f0-9]{32}$"))
        link = alice.url
        assert bob.goto(link).status == 404
        bob.goto(base + "/")
        expect(bob.get_by_role("link", name=NAME, exact=True)).to_have_count(0)

        alice.get_by_role("button", name="Publish to hub").click()
        expect(alice.get_by_role("button", name="Unpublish model")).to_be_visible()
        bob.goto(base + "/")
        bob.get_by_role("link", name=NAME, exact=True).click()
        expect(bob.get_by_role("heading", name=NAME)).to_be_visible()
        with bob.expect_download() as event:
            bob.get_by_role("link", name="Download model file").click()
        download = event.value
        assert download.suggested_filename == "fixture.pt"
        assert Path(download.path()).read_bytes() == WEIGHTS

        bob.get_by_label("Your rating").select_option("5")
        bob.get_by_role("button", name="Submit rating").click()
        expect(bob.get_by_role("button", name="Update rating")).to_be_visible()
        bob.get_by_label("Add a comment").fill("Useful results for the team.")
        bob.get_by_role("button", name="Post comment").click()
        expect(bob.get_by_text("Useful results for the team.", exact=True)).to_be_visible()
        alice.reload()
        expect(alice.get_by_text("Useful results for the team.", exact=True)).to_be_visible()
        expect(alice.get_by_role("button", name="Delete my comment")).to_have_count(0)
        assert bob.evaluate("document.documentElement.scrollWidth <= innerWidth")
        shot = os.environ.get("HUB_SCREENSHOT")
        if shot:
            bob.set_viewport_size({"width": 1440, "height": 960})
            bob.goto(base + "/")
            bob.screenshot(path=shot)
        alice.get_by_role("button", name="Unpublish model").click()
        expect(alice.get_by_role("button", name="Publish to hub")).to_be_visible()
        assert bob.goto(link + "/download").status == 404
