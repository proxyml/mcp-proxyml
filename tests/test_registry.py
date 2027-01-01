"""server.json must agree with the package, or the MCP registry refuses it or lists the wrong release."""
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
SERVER = json.loads((ROOT / "server.json").read_text())


def test_versions_and_name_match_the_package():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    (package,) = SERVER["packages"]
    assert SERVER["version"] == package["version"] == project["version"]
    assert package["identifier"] == project["name"]


def test_the_readme_proves_ownership():
    assert f"<!-- mcp-name: {SERVER['name']} -->" in (ROOT / "README.md").read_text()


def test_the_description_fits():
    assert len(SERVER["description"]) <= 100
