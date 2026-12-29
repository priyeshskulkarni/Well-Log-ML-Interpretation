"""Core petrophysical equations: Larionov Vsh, Density-Neutron porosity, Archie Sw, and Net Pay."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class LogSample:
    depth_m: float
    gr_api: float     # Gamma Ray (API)
    rhob_gcc: float   # Bulk density (g/cc)
    nphi_v: float     # Neutron porosity (v/v)
    rt_ohmm: float    # True formation resistivity (ohm-m)
    dt_usft: float    # Sonic transit time (us/ft)


@dataclass(frozen=True)
class PetrophysicsResult:
    depth_m: float
    vsh_larionov: float
    phi_density: float
    phi_effective: float
    sw_archie: float
    is_net_pay: bool


def larionov_vsh(gr_api: float, gr_clean: float = 20.0, gr_shale: float = 125.0, older_rock: bool = False) -> float:
    """Compute shale volume (Vsh) using Larionov non-linear correction."""
    igr = max(0.0, min(1.0, (gr_api - gr_clean) / max(1e-6, gr_shale - gr_clean)))
    if older_rock:
        vsh = 0.33 * ((2.0 ** (2.0 * igr)) - 1.0)
    else:
        vsh = 0.083 * ((2.0 ** (3.7 * igr)) - 1.0)
    return max(0.0, min(1.0, vsh))


def evaluate_interval(
    s: LogSample,
    rho_matrix: float = 2.65,
    rho_fluid: float = 1.0,
    rw_ohmm: float = 0.08,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
) -> PetrophysicsResult:
    """Compute petrophysical properties and net hydrocarbon pay flag for a log sample."""
    vsh = larionov_vsh(s.gr_api)
    phi_d = max(0.0, min(0.45, (rho_matrix - s.rhob_gcc) / max(1e-6, rho_matrix - rho_fluid)))
    phi_total = math.sqrt(max(0.0, (phi_d ** 2 + max(0.0, s.nphi_v) ** 2) / 2.0))
    phi_eff = max(0.005, phi_total * (1.0 - 0.65 * vsh))
    sw_raw = ((a * rw_ohmm) / ((phi_eff ** m) * max(0.2, s.rt_ohmm))) ** (1.0 / n)
    sw = max(0.05, min(1.0, sw_raw))
    net_pay = (vsh <= 0.35) and (phi_eff >= 0.10) and (sw <= 0.50)
    return PetrophysicsResult(
        depth_m=round(s.depth_m, 2),
        vsh_larionov=round(vsh, 4),
        phi_density=round(phi_d, 4),
        phi_effective=round(phi_eff, 4),
        sw_archie=round(sw, 4),
        is_net_pay=net_pay,
    )


FACIES_PROFILES = {
    "Hydrocarbon_Pay_Sand": (28.0, 2.26, 0.22, 42.0, 82.0),
    "Wet_Sandstone":        (32.0, 2.30, 0.24,  2.2, 84.0),
    "Shale":                (112.0, 2.52, 0.34, 3.0, 96.0),
    "Limestone":            (22.0, 2.64, 0.07, 65.0, 54.0),
    "Dolomite":             (26.0, 2.78, 0.09, 55.0, 48.0),
}
FACIES_STDS = (7.0, 0.035, 0.025, 0.18, 3.2)  # rt std applied in log-space


def generate_synthetic_well(n_intervals: int = 350, seed: int = 42) -> list[tuple[LogSample, str]]:
    """Generate realistic multi-facies synthetic well-log sequences."""
    rng = random.Random(seed)
    names = list(FACIES_PROFILES.keys())
    rows: list[tuple[LogSample, str]] = []
    for i in range(n_intervals):
        facies = names[(i // 12 + rng.randint(0, 1)) % len(names)]
        gr0, rhob0, nphi0, rt0, dt0 = FACIES_PROFILES[facies]
        gr = max(5.0, rng.gauss(gr0, FACIES_STDS[0]))
        rhob = max(1.9, min(2.95, rng.gauss(rhob0, FACIES_STDS[1])))
        nphi = max(0.01, min(0.45, rng.gauss(nphi0, FACIES_STDS[2])))
        rt = max(0.4, rt0 * math.exp(rng.gauss(0.0, FACIES_STDS[3])))
        dt = max(40.0, rng.gauss(dt0, FACIES_STDS[4]))
        rows.append((LogSample(1800.0 + i * 0.5, gr, rhob, nphi, rt, dt), facies))
    return rows
