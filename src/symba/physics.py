"""Numerical physics checks for squared amplitudes.

Conventions of the dataset (verified on known processes, see tests):
* p_1, p_2 are incoming, p_3, p_4 outgoing, metric (+,-,-,-);
* ``s_ij`` is the dot product p_i . p_j (so (p_1+p_2)^2 = m_1^2 + m_2^2 + 2 s_12);
* ``reg_prop`` regulates propagators and is set to 0 for evaluation.

Two uses:

1. **Numerical equivalence** (evaluation metric). Two expressions are equal if
   they agree at random physical phase-space points. This counts a correct
   answer written in another form as correct.
2. **Truth-free physics checks** (decoding). Without knowing the right answer,
   a candidate |M|^2 must be
   - real,
   - non-negative at every physical point,
   - dimensionless: unchanged when all momenta and masses are scaled by lambda
     (a 2->2 squared amplitude has mass dimension 0 in 4D),
   - of the right coupling order: twice the order of the input amplitude.
   Candidates that fail are ranked down in beam search.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sympy as sp

MASSLESS = {"A", "G"}
COUPLINGS = ("e", "g")


@dataclass
class PhaseSpacePoint:
    momenta: np.ndarray  # shape (4, 4): p_1..p_4, components (E, px, py, pz)
    masses: dict[str, float]  # symbol name -> value, e.g. {"m_e": 0.3}

    def dot(self, i: int, j: int) -> float:
        a, b = self.momenta[i - 1], self.momenta[j - 1]
        return float(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3])


def _kallen(a: float, b: float, c: float) -> float:
    return a * a + b * b + c * c - 2 * a * b - 2 * a * c - 2 * b * c


def leg_masses(legs: tuple[str, ...], mass_values: dict[str, float]) -> list[float]:
    return [0.0 if leg in MASSLESS else mass_values[f"m_{leg}"] for leg in legs]


def sample_point(legs: tuple[str, ...], mass_symbols: set[str], rng: np.random.Generator) -> PhaseSpacePoint:
    """A random physical 2->2 point in the centre-of-mass frame."""
    names = set(mass_symbols) | {f"m_{leg}" for leg in legs if leg not in MASSLESS}
    masses = {n: float(rng.uniform(0.1, 1.0)) for n in sorted(names)}
    m = leg_masses(legs, masses)
    threshold = max(m[0] + m[1], m[2] + m[3])
    sqrt_s = threshold * float(rng.uniform(1.3, 4.0)) + 0.5
    s = sqrt_s ** 2

    def two_body(ma: float, mb: float, direction: np.ndarray):
        p = math.sqrt(max(_kallen(s, ma * ma, mb * mb), 0.0)) / (2 * sqrt_s)
        ea, eb = math.sqrt(p * p + ma * ma), math.sqrt(p * p + mb * mb)
        return np.r_[ea, p * direction], np.r_[eb, -p * direction]

    p1, p2 = two_body(m[0], m[1], np.array([0.0, 0.0, 1.0]))
    cos_t = float(rng.uniform(-0.95, 0.95))
    phi = float(rng.uniform(0, 2 * math.pi))
    sin_t = math.sqrt(1 - cos_t * cos_t)
    p3, p4 = two_body(m[2], m[3], np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), cos_t]))
    return PhaseSpacePoint(np.stack([p1, p2, p3, p4]), masses)


def substitutions(point: PhaseSpacePoint, couplings: dict[str, float], scale: float = 1.0) -> dict[str, float]:
    vals: dict[str, float] = {"reg_prop": 0.0}
    for i in range(1, 5):
        for j in range(i + 1, 5):
            vals[f"s_{i}{j}"] = point.dot(i, j) * scale * scale
    for name, v in point.masses.items():
        vals[name] = v * scale
    vals.update(couplings)
    return vals


class Evaluator:
    """Fast repeated numerical evaluation of one SymPy expression."""

    def __init__(self, expr: sp.Expr):
        self.expr = expr
        self.symbols = sorted(expr.free_symbols, key=lambda s: s.name)
        self.names = [s.name for s in self.symbols]
        self._f = sp.lambdify(self.symbols, expr, modules="numpy")

    @property
    def mass_symbols(self) -> set[str]:
        return {n for n in self.names if n.startswith("m_")}

    def __call__(self, values: dict[str, float]) -> complex:
        try:
            args = [values[n] for n in self.names]
        except KeyError as exc:  # a symbol the point does not define
            raise UnknownSymbol(str(exc)) from None
        try:
            with np.errstate(all="ignore"):
                return complex(self._f(*args))
        except (OverflowError, ZeroDivisionError, ValueError, TypeError):
            return complex(float("nan"), float("nan"))


class UnknownSymbol(KeyError):
    pass


def _points(legs, mass_symbols, n, seed):
    rng = np.random.default_rng(seed)
    return [sample_point(legs, mass_symbols, rng) for _ in range(n)]


def numerically_equal(pred: sp.Expr, truth: sp.Expr, legs: tuple[str, ...], n_points: int = 12,
                      rtol: float = 1e-6, seed: int = 0) -> bool:
    """True when pred and truth agree at random physical points (and couplings)."""
    try:
        fp, ft = Evaluator(pred), Evaluator(truth)
    except Exception:
        return False
    if set(fp.names) - set(ft.names) - {"reg_prop"}:
        return False  # prediction uses a symbol the truth does not (e.g. a wrong mass)
    rng = np.random.default_rng(seed + 1)
    used = 0
    for pt in _points(legs, fp.mass_symbols | ft.mass_symbols, n_points, seed):
        couplings = {c: float(rng.uniform(0.3, 1.5)) for c in COUPLINGS}
        vals = substitutions(pt, couplings)
        try:
            a, b = fp(vals), ft(vals)
        except UnknownSymbol:
            return False
        if not (np.isfinite(b.real) and np.isfinite(b.imag)) or abs(b) < 1e-12:
            continue
        if not (np.isfinite(a.real) and np.isfinite(a.imag)):
            return False
        if abs(a - b) > rtol * max(abs(b), 1e-12):
            return False
        used += 1
    return used > 0


def coupling_order(amplitude: str) -> dict[str, int]:
    """Coupling order of the input amplitude, e.g. {'e': 2}.

    Every row is a tree-level 2->2 amplitude, which is second order in the
    coupling of its theory (two 3-point vertices, or one 4-gluon vertex
    ~ g^2). MARTY writes it either as ``e^2`` or as ``g*(i*g*...)``, so we only
    detect WHICH coupling appears and use order 2. A coupling that never
    appears must not appear in the squared amplitude either.
    """
    import re

    out: dict[str, int] = {}
    for c in COUPLINGS:
        # standalone symbol: not part of a name (m_e, e_{...}, gamma, ...)
        if re.search(rf"(?<![A-Za-z0-9_%\\]){c}(?![A-Za-z0-9_{{(])", amplitude):
            out[c] = 2
    return out


def n_external_gluons(legs: tuple[str, ...]) -> int:
    return sum(leg == "G" for leg in legs)


@dataclass
class CheckResult:
    real: bool
    nonnegative: bool
    dimensionless: bool
    coupling: bool
    evaluable: bool = True

    @property
    def n_failed(self) -> int:
        if not self.evaluable:
            return 5
        return sum(not x for x in (self.real, self.nonnegative, self.dimensionless, self.coupling))

    @property
    def passed(self) -> bool:
        return self.n_failed == 0


def physics_checks(pred: sp.Expr, legs: tuple[str, ...], amp_coupling: dict[str, int],
                   n_points: int = 8, seed: int = 0, tol: float = 1e-7) -> CheckResult:
    """Truth-free checks of a candidate |M|^2 (see module docstring)."""
    try:
        f = Evaluator(pred)
    except Exception:
        return CheckResult(False, False, False, False, evaluable=False)

    real = nonneg = dimless = coupling_ok = True
    any_point = False
    rng = np.random.default_rng(seed + 7)
    for pt in _points(legs, f.mass_symbols, n_points, seed):
        couplings = {c: float(rng.uniform(0.3, 1.5)) for c in COUPLINGS}
        vals = substitutions(pt, couplings)
        try:
            v = f(vals)
        except UnknownSymbol:
            return CheckResult(False, False, False, False, evaluable=False)
        if not (np.isfinite(v.real) and np.isfinite(v.imag)):
            continue
        any_point = True
        size = max(abs(v), 1e-12)
        if abs(v.imag) > tol * size:
            real = False
        # Positivity is only guaranteed for physical (gauge-invariant) quantities.
        # Rows with >= 2 external gluons hold single-diagram pieces summed with
        # -g_{mu nu} polarisation sums (no ghost subtraction); these include
        # unphysical polarisations and can be negative, so we do not test them.
        if v.real < -tol * size and n_external_gluons(legs) < 2:
            nonneg = False
        # dimension: scale momenta and masses by lambda = 2.7
        v_scaled = f(substitutions(pt, couplings, scale=2.7))
        if abs(v_scaled - v) > 1e-6 * size:
            dimless = False
        # coupling order: |M|^2 ~ c^(2k) when the amplitude ~ c^k
        for c in COUPLINGS:  # a coupling absent from the input must be absent here
            k = amp_coupling.get(c, 0)
            vals_c = dict(vals)
            vals_c[c] = couplings[c] * 2.0
            if abs(f(vals_c) - v * 2.0 ** (2 * k)) > 1e-6 * size * 2.0 ** (2 * k):
                coupling_ok = False
    if not any_point:
        return CheckResult(False, False, False, False, evaluable=False)
    return CheckResult(real, nonneg, dimless, coupling_ok)
