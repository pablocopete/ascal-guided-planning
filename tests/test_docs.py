"""The hand-written documentation stays in step with the code."""

import dataclasses
import re

import pytest

from ascal_guided_planning import DHAStarConfig, DMPVConfig, DMPVExperimental
from ascal_guided_planning.cli import _CONFIGS

from conftest import REPO

DOCS = REPO / "docs"


@pytest.mark.parametrize("cls, page", [
    (DMPVConfig, "algorithms/dmpv.md"),
    (DMPVExperimental, "algorithms/dmpv.md"),
    (DHAStarConfig, "algorithms/dh-astar.md"),
])
def test_every_option_is_documented(cls, page):
    text = (DOCS / page).read_text()
    missing = [f.name for f in dataclasses.fields(cls) if f"`{f.name}`" not in text]
    assert not missing, f"{page} does not document {missing}"


def test_every_option_has_a_docstring():
    for cls in (*_CONFIGS.values(), DMPVExperimental):
        doc = cls.__doc__.split("Attributes:", 1)[1]
        for f in dataclasses.fields(cls):
            assert re.search(rf"^\s+{f.name}: ", doc, re.M), f"{cls.__name__}.{f.name}"


def test_nav_pages_exist():
    nav = re.findall(r":\s+([\w/.-]+\.md)\s*$", (REPO / "mkdocs.yml").read_text(), re.M)
    assert nav and all((DOCS / p).exists() for p in nav)


def test_version_is_the_same_everywhere():
    """pyproject.toml, the package, CITATION.cff and the newest changelog entry agree."""
    import ascal_guided_planning

    v = ascal_guided_planning.__version__
    assert re.search(rf'^version = "{re.escape(v)}"$', (REPO / "pyproject.toml").read_text(), re.M)
    assert re.search(rf'^version: "{re.escape(v)}"$', (REPO / "CITATION.cff").read_text(), re.M)
    first = re.search(r"^## \[([^\]]+)\]", (REPO / "CHANGELOG.md").read_text(), re.M)
    assert first and first.group(1) == v
