"""
tests/test_showcase.py: the demo page shows what the demo prints today, and
everything it links to is there.
"""

import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "showcase" / "index.html"


class _Page(HTMLParser):
    """The text of every <pre> block, every href and src, and every id."""

    def __init__(self) -> None:
        super().__init__()
        self.pre: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.ids: set[str] = set()
        self._in_pre = False

    def handle_starttag(self, tag, attrs):
        self.links += [(name, value or "") for name, value in attrs if name in ("href", "src")]
        self.ids |= {value or "" for name, value in attrs if name == "id"}
        if tag == "pre":
            self._in_pre = True
            self.pre.append("")

    def handle_endtag(self, tag):
        if tag == "pre":
            self._in_pre = False

    def handle_data(self, data):
        if self._in_pre:
            self.pre[-1] += data


@pytest.fixture(scope="module")
def page() -> _Page:
    parsed = _Page()
    parsed.feed(PAGE.read_text(encoding="utf-8"))
    return parsed


def _measured(output: str) -> str:
    """The output without its last line, which holds the path and the run time."""
    return re.sub(r"\nMix: .*", "", output).strip()


def test_every_link_and_picture_on_the_page_is_there(page):
    assert page.links
    for name, target in page.links:
        if re.match(r"(https?:)?//", target):
            assert name == "href", f"{target} would load from the internet"
        elif target.startswith("#"):
            assert target[1:] in page.ids, target
        elif not target.startswith("data:"):
            assert (PAGE.parent / target).is_file(), target


@pytest.mark.dj_analysis
@pytest.mark.skipif(sys.platform != "darwin",
                    reason="the numbers on the page were measured on a Mac; another system may round them differently")
def test_the_page_shows_what_the_demo_prints(page, tmp_path):
    (shown,) = [block for block in page.pre if "Checks on the finished file" in block]
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "demo.py"), "--out", str(tmp_path)],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert _measured(shown) == _measured(run.stdout)
    # The comparison is strict enough to see one changed digit
    assert _measured(shown.replace("-14.1 LUFS", "-14.2 LUFS")) != _measured(run.stdout)
