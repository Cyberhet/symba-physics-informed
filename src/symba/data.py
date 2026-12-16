"""Loading the raw SYMBA files into structured records.

Each line of a raw file has four fields separated by " : ":

    interaction : feynman diagram : amplitude : squared amplitude

The amplitude is the model input, the squared amplitude is the target.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

FIELD_SEP = " : "

# Bosons are massless in this dataset (photon A, gluon G).
MASSLESS = {"A", "G"}


@dataclass(frozen=True)
class Record:
    theory: str  # "QED" or "QCD"
    source_file: str
    line_no: int
    interaction: str
    diagram: str
    amplitude: str
    squared: str
    legs: tuple[str, ...] = field(default=())  # particle name for p_1..p_4

    @property
    def uid(self) -> str:
        return f"{self.source_file}:{self.line_no}"


_LEG_RE = re.compile(r"(?:^|\s)(?:AntiPart\s+)?([A-Za-z]+)_")


def parse_legs(interaction: str) -> tuple[str, ...]:
    """Return the particle name of each external leg, in p_1..p_4 order.

    "Interaction:  e_eps_60(X)^(*)  AntiPart e_eta_138(X)  to  mu_... mu_..."
    gives ("e", "e", "mu", "mu"). The order of the legs in the interaction
    string matches the momentum labels p_1..p_4 used in the amplitude.
    """
    body = interaction.split(":", 1)[1] if ":" in interaction else interaction
    body = body.replace(" to ", "  ")
    legs = tuple(m.group(1) for m in _LEG_RE.finditer(" " + body))
    return legs


def parse_line(line: str, theory: str, source_file: str, line_no: int) -> Record:
    parts = line.rstrip("\n").split(FIELD_SEP)
    if len(parts) != 4:
        raise ValueError(f"{source_file}:{line_no}: expected 4 fields, got {len(parts)}")
    interaction, diagram, amplitude, squared = (p.strip() for p in parts)
    return Record(
        theory=theory,
        source_file=source_file,
        line_no=line_no,
        interaction=interaction,
        diagram=diagram,
        amplitude=amplitude,
        squared=squared,
        legs=parse_legs(interaction),
    )


def theory_of(path: Path) -> str:
    name = path.name.upper()
    for t in ("QED", "QCD"):
        if name.startswith(t):
            return t
    raise ValueError(f"cannot infer theory from file name {path.name}")


def load_file(path: Path) -> list[Record]:
    theory = theory_of(path)
    records = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                records.append(parse_line(line, theory, path.name, i))
    return records


def load_dir(raw_dir: str | Path, theory: str | None = None, pattern: str = "*2-to-2*.txt") -> list[Record]:
    """Load every raw file in a directory, sorted by name for determinism."""
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern} in {raw_dir}")
    out: list[Record] = []
    for f in files:
        if theory is None or theory_of(f) == theory:
            out.extend(load_file(f))
    return out
