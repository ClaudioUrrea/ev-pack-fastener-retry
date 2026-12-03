"""Parameters, ranges and sources (Table 2 of the article).

Three groups, kept apart by construction (lesson R2-1 of the previous review):
  * EPISTEMIC: uncertain physical parameters; the only inputs of the Sobol analysis.
  * DESIGN: chosen by the cell designer and costed (sigma, psi, t_insp, kappa, rho, lam).
  * SCENARIO: reported as axes, never optimized nor sampled (t_oh, eta).
All epistemic inputs are independent by construction (A.4): p_D = u_D p_N, p_S = u_S p_D,
d_D = m_D d_N, d_S = m_S d_D, theta_pack ~ Beta(mean, concentration).
"""
import numpy as np

# ---------------------------------------------------------------- epistemic (Sobol inputs)
# name: (low, high, nominal, source)
EPISTEMIC = {
    'mu_theta': (0.02, 0.50, 0.15, 'declared; no published prevalence per pack (Gbadebo 2026: some fasteners oxidized or damaged)'),
    'nu':       (2.0, 50.0, 10.0, 'declared Beta concentration (pack-to-pack heterogeneity)'),
    'fS':       (0.10, 0.60, 0.30, 'declared share of seized among non-nominal joints'),
    'pN':       (0.95, 0.99, 0.97, 'Tan 2025 (97/100); Chang 2025 (97.8 %); Allen 2026 (97 %)'),
    'uD':       (0.40, 0.95, 0.70, 'declared; Gbadebo 2026 ~90 % on a pack with oxidized/damaged fasteners (indication)'),
    'uS':       (0.05, 0.60, 0.25, 'declared; Mangold 2023 (break-loose torque with corrosion); Xiao 2026 (co-rotation)'),
    'e':        (0.02, 0.30, 0.08, 'Qu 2024 Fig. 12 Methods 1 and 3; Tan 2025 (3/100 by position)'),
    'dN':       (0.001, 0.02, 0.005, 'declared; no published damage rate (Grollitsch 2025; Villagrossi 2023 qualitative)'),
    'mD':       (1.0, 5.0, 2.0, 'declared'),
    'mS':       (1.0, 5.0, 3.0, 'declared'),
    'ca':       (6.0, 34.0, 20.0, 'Qu 2024 Fig. 14 (20-34 s); Hathaway 2025 Table 1 (6-18.5 s); Gbadebo 2026 (7.1 s)'),
    'tman_q':   (0.0, 1.0, 0.5, 'quantile of the class range of manual removal time (comonotone across classes)'),
    'mh':       (2.0, 5.0, 3.0, 'declared multiplier of manual time for a seized joint (no published value)'),
}
EPI_NAMES = list(EPISTEMIC)

# coefficient of variation of a single attempt duration (Gamma); fixed, declared
CA_CV = 0.20

# ---------------------------------------------------------------- reference pack (PHEV, Qu 2024; Hathaway 2025)
# counts: Qu 2024 Sec. 4 (35 M5 cover + 4 M6 case = 39; 28 M6x95 module bolts; 14 nuts) -> 81 (text states 82)
# manual time range per class (s): Rosenberg 2022 (~4 s, 3-6), Hathaway 2025 Table 1 (cover 12 s; module stacks 23.5 s),
# Qu 2024 Fig. 14 (6.9-14.2 s), Rosenberg 2022 (clips/connectors 4-14 s)
CLASSES = {
    'cover_screw':      {'n': 39, 'tman': (3.0, 12.0)},
    'module_bolt':      {'n': 28, 'tman': (6.9, 23.5)},
    'busbar_fastener':  {'n': 14, 'tman': (4.0, 14.2)},
}
# HV connectors: no sourced count for the reference pack -> 0 (open item)

# ---------------------------------------------------------------- design (costed, chosen)
DESIGN_NOMINAL = {'sigma': 0.80, 'psi': 0.90, 't_insp': 2.0, 'kappa': 0.5, 'rho': 0.5, 'lam': 10.0}
DESIGN_GRID = {
    'sigma': [0.6, 0.8, 0.95], 'psi': [0.7, 0.9, 0.98], 't_insp': [0.0, 1.0, 2.0, 5.0],
    'kappa': [0.25, 0.5, 1.0], 'rho': [0.3, 0.5, 0.7], 'lam': [0.0, 1.0, 5.0, 10.0, 20.0, 50.0],
}
# ---------------------------------------------------------------- scenarios (axes, not sampled)
T_OH = [30.0, 90.0, 300.0]          # escalation overhead (s): handover / protective stop / HV safe access
ETA = [None, 0.8, 0.95]              # signature discriminability; None = no signature recorded
SCEN_NOMINAL = {'t_oh': 90.0, 'eta': 0.95}

K_CAP = 30      # hard cap on attempts per joint (forced escalation)
SEEDS = {'tune': range(1, 101), 'eval': range(1001, 1101), 'confirm': range(2001, 2101)}


def nominal():
    return {k: v[2] for k, v in EPISTEMIC.items()}


def from_unit(U):
    """Map a (n, 13) array in [0,1] to epistemic parameter dict of arrays (uniform on each range)."""
    U = np.atleast_2d(U)
    return {k: lo + U[:, i] * (hi - lo) for i, (k, (lo, hi, _, _)) in enumerate(EPISTEMIC.items())}


def draw(seed, n=1):
    """Epistemic parameter draw(s) for one seed (uniform, independent)."""
    rng = np.random.default_rng(seed)
    return from_unit(rng.random((n, len(EPI_NAMES))))


def as_arrays(P):
    """Broadcast a dict of scalars or arrays to 1-D float arrays of equal length."""
    n = max(np.size(v) for v in P.values())
    return {k: np.broadcast_to(np.asarray(v, float).reshape(-1), (n,)).copy() if np.size(v) in (1, n)
            else np.asarray(v, float) for k, v in P.items()}, n
