"""Differential tests: whole unit operations against another Peng-Robinson code.

Opt-in *oracle* tests (marker: ``oracle``). Each one takes a finished unit and checks
its outlets with the equation of state from the ``thermo`` package: the fugacities of
both phases on every stage of a column, and the material and energy balances around it.
The two codes share only the critical constants, the interaction parameters, and the
ideal-gas heat capacity, which SciPy integrates here.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from fugacio.sim import (
    ColumnFeed,
    SideDraw,
    StageDuty,
    Stream,
    compressor,
    flash_drum,
    package_for,
    recovery,
    rigorous_column,
    valve,
)
from fugacio.thermo.components import get
from fugacio.thermo.ideal import cp_ig, ideal_gas_coeffs

HAVE_THERMO = find_spec("thermo") is not None

pytestmark = [
    pytest.mark.oracle,
    pytest.mark.skipif(not HAVE_THERMO, reason="thermo not installed"),
]

LIGHT = ("methane", "ethane", "propane", "n-butane")
R = 8.31446261815324


class Reference:
    """Peng-Robinson properties of one mixture from the ``thermo`` package."""

    def __init__(self, names: tuple[str, ...]) -> None:
        records = [get(name) for name in names]
        self.tcs = [float(c.tc) for c in records]
        self.pcs = [float(c.pc) for c in records]
        self.omegas = [float(c.omega) for c in records]
        self.package = package_for(names)
        self.kijs = np.asarray(self.package.kij).tolist()
        self.cp = [ideal_gas_coeffs([c]) for c in records]

    def _phase(self, t: float, p: float, z: Any) -> Any:
        from thermo.eos_mix import PRMIX

        return PRMIX(
            Tcs=self.tcs,
            Pcs=self.pcs,
            omegas=self.omegas,
            kijs=self.kijs,
            zs=[float(v) for v in z],
            T=float(t),
            P=float(p),
        )

    def _departure(self, name: str, t: float, p: float, z: Any, phase: str) -> float:
        # A fluid with one root has only that root's properties.
        eos = self._phase(t, p, z)
        other = "l" if phase == "g" else "g"
        value = getattr(eos, f"{name}_dep_{phase}", None)
        return float(getattr(eos, f"{name}_dep_{other}") if value is None else value)

    def ln_phi(self, t: float, p: float, z: Any, phase: str) -> np.ndarray:
        eos = self._phase(t, p, z)
        eos.fugacities()
        return np.asarray(getattr(eos, f"lnphis_{phase}"))

    def enthalpy(self, t: float, p: float, z: Any, phase: str) -> float:
        from scipy.integrate import quad

        ideal = sum(
            float(share) * quad(lambda u, c=c: float(cp_ig(u, *c)[0]), 298.15, float(t))[0]
            for share, c in zip(z, self.cp, strict=True)
        )
        return ideal + self._departure("H", t, p, z, phase)

    def entropy(self, t: float, p: float, z: Any, phase: str) -> float:
        from scipy.integrate import quad

        z = np.asarray(z)
        heating = sum(
            float(share) * quad(lambda u, c=c: float(cp_ig(u, *c)[0]) / u, 298.15, float(t))[0]
            for share, c in zip(z, self.cp, strict=True)
        )
        mixing = -R * float(np.sum(z * np.log(z))) - R * np.log(float(p) / 101325.0)
        return heating + mixing + self._departure("S", t, p, z, phase)

    def flow(self, stream: Stream) -> float:
        """Enthalpy flow of a stream (W), phase by phase."""
        n = np.asarray(stream.n)
        split = self.package.flash_pt(stream.t, stream.p, jnp.asarray(n / n.sum()))
        beta = float(split.beta)
        return float(n.sum()) * sum(
            share * self.enthalpy(stream.t, stream.p, np.asarray(z), phase)
            for share, z, phase in ((beta, split.y, "g"), (1.0 - beta, split.x, "l"))
            if share > 0.0
        )


@pytest.mark.parametrize("condenser", ["partial", "total"])
def test_every_stage_of_a_column_matches_another_equation_of_state(condenser: str) -> None:
    names = LIGHT if condenser == "partial" else LIGHT[1:]
    fractions = [0.05, 0.35, 0.35, 0.25] if condenser == "partial" else [0.02, 0.50, 0.48]
    feed = Stream.from_fractions(names, jnp.array(fractions), 100.0, 320.0, 20e5)
    light = names.index("ethane" if condenser == "partial" else "propane")
    column = rigorous_column(
        [ColumnFeed(feed, 7)],
        14,
        p_top=17e5,
        p_bottom=18e5,
        condenser=condenser,
        specs=[
            recovery(light, "distillate", 0.95),
            recovery(light + 1, "bottoms", 0.95),
        ],
        side_draws=[SideDraw(10, "vapor", rate=2.0)],
        stage_duties=[StageDuty(5, -5e4)],
    )
    reference = Reference(names)
    x, y = np.asarray(column.x), np.asarray(column.y)
    t, p = np.asarray(column.t), np.asarray(column.p)
    liquid, vapor = np.asarray(column.liquid_flow), np.asarray(column.vapor_flow)

    first = 0 if condenser == "partial" else 1
    for j in range(first, len(t)):
        ratio = reference.ln_phi(t[j], p[j], x[j], "l") - reference.ln_phi(t[j], p[j], y[j], "g")
        np.testing.assert_allclose(np.log(y[j] / x[j]), ratio, atol=1e-5)

    # Enthalpy balance around each stage below the condenser, with its duty.
    h_l = np.array([reference.enthalpy(*s, "l") for s in zip(t, p, x, strict=True)])
    h_v = np.array([reference.enthalpy(*s, "g") for s in zip(t[1:], p[1:], y[1:], strict=True)])
    h_v = np.concatenate([[0.0], h_v])
    down = np.asarray(jnp.sum(column.stage_liquid, axis=1))
    up = np.asarray(jnp.sum(column.stage_vapor, axis=1))
    scale = float(np.max(up * np.abs(h_v)))
    for j in range(1, len(t)):
        gain = down[j - 1] * h_l[j - 1] - liquid[j] * h_l[j] - vapor[j] * h_v[j]
        if j + 1 < len(t):
            gain += up[j + 1] * h_v[j + 1]
        gain += reference.flow(feed) if j == 6 else 0.0
        gain += float(column.stage_duties[j])
        gain += float(column.reboiler_duty) if j + 1 == len(t) else 0.0
        assert abs(gain) < 2e-5 * scale, f"stage {j + 1}"

    products = sum(reference.flow(s) for s in column.outlets)
    assert products - reference.flow(feed) == pytest.approx(float(column.heat), abs=2e-5 * scale)


def test_an_isentropic_compressor_keeps_the_entropy_of_another_equation_of_state() -> None:
    fractions = jnp.array([0.7, 0.2, 0.08, 0.02])
    feed = Stream.from_fractions(LIGHT, fractions, 10.0, 310.0, 20e5)
    reference, z = Reference(LIGHT), np.asarray(fractions)
    ideal = compressor(feed, 60e5, efficiency=1.0)
    before = reference.entropy(310.0, 20e5, z, "g")
    after = reference.entropy(ideal.outlet.t, 60e5, z, "g")
    assert after == pytest.approx(before, abs=1e-3)

    real = compressor(feed, 60e5, efficiency=0.75)
    gain = reference.flow(real.outlet) - reference.flow(feed)
    assert float(real.work) == pytest.approx(gain, rel=1e-5)
    assert float(real.work) == pytest.approx(float(ideal.work) / 0.75, rel=1e-9)


def test_a_valve_and_a_flash_match_another_equation_of_state() -> None:
    feed = Stream.from_fractions(LIGHT, jnp.array([0.1, 0.3, 0.4, 0.2]), 10.0, 300.0, 60e5)
    reference = Reference(LIGHT)
    wet = valve(feed, 12e5)
    assert 0.05 < float(jnp.sum(wet.vapor_n)) / 10.0 < 0.95
    heat = 10.0 * 1e4
    assert reference.flow(wet) == pytest.approx(reference.flow(feed), abs=1e-5 * heat)

    vapor, liquid = flash_drum(wet, t=wet.t, p=wet.p)
    x = np.asarray(liquid.n / jnp.sum(liquid.n))
    y = np.asarray(vapor.n / jnp.sum(vapor.n))
    ratio = reference.ln_phi(wet.t, wet.p, x, "l") - reference.ln_phi(wet.t, wet.p, y, "g")
    np.testing.assert_allclose(np.log(y / x), ratio, atol=1e-5)
