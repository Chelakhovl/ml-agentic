"""Exercise the web dashboard from a clean wheel installation."""

from pathlib import Path
from sysconfig import get_path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from agentic_mlops.web import app as dashboard_app


def main() -> None:
    installed_app = Path(dashboard_app.__file__).resolve()
    site_packages = Path(get_path("purelib")).resolve()
    if not installed_app.is_relative_to(site_packages):
        raise SystemExit(f"Expected the installed dashboard, imported {installed_app}")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        app = dashboard_app.create_app(
            runs_dir=str(root / "runs"),
            registry_dir=str(root / "registry"),
            datasets_dir=str(root / "datasets"),
        )
        pages = {
            "/": "<h1>Dashboard</h1>",
            "/datasets": "<h1>Dataset Registry</h1>",
            "/costs": "<h1>Compute Costs</h1>",
        }
        with TestClient(app, follow_redirects=False) as client:
            for route, heading in pages.items():
                response = client.get(route)
                response.raise_for_status()
                if response.status_code != 200 or heading not in response.text:
                    raise SystemExit(f"{route}: expected HTTP 200 and {heading}")
                print(f"{route}: HTTP {response.status_code}, template rendered")


if __name__ == "__main__":
    main()
