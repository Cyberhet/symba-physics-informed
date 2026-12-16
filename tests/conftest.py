import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

from symba.data import parse_line  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "sample_rows.txt"


@pytest.fixture(scope="session")
def rows():
    lines = [l for l in FIXTURE.read_text().splitlines() if l.strip()]
    theories = ["QED", "QED", "QED", "QCD"]
    return [parse_line(l, t, "fixture.txt", i) for i, (l, t) in enumerate(zip(lines, theories))]
