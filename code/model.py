"""Joint-level model: hidden condition, failure signatures, inspection, damage, belief and policies.

States s = 0 nominal (N), 1 degraded (D), 2 seized (S).
Attempt with strategy a (0 = uninformed U, 1 = informed I):
    engagement failure   prob e_s          (H4: e_s = e for all s; transient)
    success              prob (1-e_s) p_s^a
    torque stall         prob (1-e_s)(1-p_s^a)   -> damage with prob d_s
    p^U = (p_N, u_D p_N, u_S u_D p_N);  p^I_s = p^U_s + rho (1 - p^U_s) for s in {D, S}, p^I_N = p_N
    duration ~ Gamma(mean c_a, cv CA_CV) for U, scaled by (1 + kappa) for I.
Observation of a failure:
    eta is None : only 'failure' is observed                       (no signature)
    eta in (0,1]: 'EF' or 'TS', each true type read correctly with prob eta.
Escalation cost (s-eq): H_s = t_oh + t_man * (m_h if s = S else 1).  Damage cost C_d = lam * (t_oh + t_man).

The belief after a history depends only on the vector of observation counts n (exchangeable likelihoods),
so every policy is a map  node n -> {stop, U, I}  on the lattice {n : |n| <= K}.  The evaluator below is
exact (no sampling): forward probability masses per hidden state, layer by layer.
"""
import itertools
import numpy as np
from params import CA_CV, K_CAP

STOP, U, I = -1, 0, 1


# ------------------------------------------------------------------------------------------------ primitives
def joint_primitives(P, cls_tman, t_oh, eta, design, e_state=None):
    """Arrays (n,3) of per-state primitives for one joint class.

    P: dict of epistemic arrays (n,); cls_tman: (lo, hi); design: dict of scalars or arrays.
    e_state: optional (n,3) array overriding e (robustness: violates H4).
    """
    n = len(P['pN'])
    pN = P['pN']
    pU = np.stack([pN, P['uD'] * pN, P['uS'] * P['uD'] * pN], 1)
    rho = np.broadcast_to(np.asarray(design['rho'], float), (n,))[:, None]
    pI = pU.copy()
    pI[:, 1:] = pU[:, 1:] + rho * (1 - pU[:, 1:])
    e = np.repeat(P['e'][:, None], 3, 1) if e_state is None else np.asarray(e_state, float)
    d = np.stack([P['dN'], P['mD'] * P['dN'], P['mS'] * P['mD'] * P['dN']], 1)
    d = np.minimum(d, 1.0)
    tman = cls_tman[0] + P['tman_q'] * (cls_tman[1] - cls_tman[0])
    toh = np.broadcast_to(np.asarray(t_oh, float), (n,))
    H = np.stack([toh + tman, toh + tman, toh + P['mh'] * tman], 1)
    lam = np.broadcast_to(np.asarray(design['lam'], float), (n,))
    Cd = lam * (toh + tman)
    kappa = np.broadcast_to(np.asarray(design['kappa'], float), (n,))
    mu = np.stack([P['ca'], (1 + kappa) * P['ca']], 1)              # mean duration per strategy
    var = (CA_CV * mu) ** 2
    q = np.stack([(1 - e) * pU, (1 - e) * pI], 0)                    # (2,n,3) success
    r = np.stack([(1 - e) * (1 - pU), (1 - e) * (1 - pI)], 0)        # (2,n,3) torque stall
    ee = np.stack([e, e], 0)                                         # (2,n,3) engagement failure
    return dict(q=q, r=r, e=ee, d=d, H=H, Cd=Cd, mu=mu, var=var, eta=eta, n=n, tman=tman)


def prior_state(theta, fS):
    theta = np.asarray(theta, float)
    return np.stack([1 - theta, theta * (1 - fS), theta * fS], -1)


def inspection_lik(sigma, psi, n):
    """P(outcome | s) for outcomes (cleared, flagged); shape (n,2,3)."""
    sg = np.broadcast_to(np.asarray(sigma, float), (n,))
    ps = np.broadcast_to(np.asarray(psi, float), (n,))
    flag = np.stack([1 - ps, sg, sg], 1)
    return np.stack([1 - flag, flag], 1)


# ------------------------------------------------------------------------------------------------ lattice
class Lattice:
    """Observation types t = (strategy a, observation y). Nodes = count vectors with |n| <= K."""

    def __init__(self, strategies, eta, K=K_CAP):
        ys = ['F'] if eta is None else ['EF', 'TS']
        self.types = [(a, y) for a in strategies for y in ys]
        self.m = len(self.types)
        self.K = K
        self.layers = []
        for d in range(K + 1):
            nodes = [c for c in _compositions(d, self.m)]
            self.layers.append(nodes)
        self.index = [{c: i for i, c in enumerate(L)} for L in self.layers]
        self.strategies = strategies

    def strat_counts(self, node):
        cU = sum(c for c, (a, _) in zip(node, self.types) if a == U)
        cI = sum(c for c, (a, _) in zip(node, self.types) if a == I)
        return cU, cI

    def child(self, d, i, t):
        node = list(self.layers[d][i]); node[t] += 1
        return self.index[d + 1][tuple(node)]


def _compositions(total, m):
    if m == 1:
        yield (total,)
        return
    for k in range(total, -1, -1):
        for rest in _compositions(total - k, m - 1):
            yield (k,) + rest


def obs_lik(prim, eta, depth=None, wear=None):
    """Observation likelihoods per strategy: dict y -> (Lobs, Lef_part, Lts_part), each (2,n,3).

    wear: optional per-attempt multiplicative decay of p (robustness (i)); applied at attempt index depth.
    """
    q, r, e = prim['q'], prim['r'], prim['e']
    if wear is not None and depth is not None:
        f = (1 - wear) ** depth
        p = q / (1 - e)
        p = p * f
        q = (1 - e) * p
        r = (1 - e) * (1 - p)
    if eta is None:
        return {'F': (e + r, e, r)}, q, r
    return {'EF': (eta * e + (1 - eta) * r, eta * e, (1 - eta) * r),
            'TS': (eta * r + (1 - eta) * e, (1 - eta) * e, eta * r)}, q, r


# ------------------------------------------------------------------------------------------------ beliefs
def belief(lat, node, b0, logL):
    """Normalized belief at a node from counts: b proportional to b0 * prod_t L_t^{n_t}. logL: list (n,3)."""
    lb = np.log(np.maximum(b0, 1e-300))
    for c, t in zip(node, range(lat.m)):
        if c:
            lb = lb + c * logL[t]
    lb -= lb.max(1, keepdims=True)
    b = np.exp(lb)
    return b / b.sum(1, keepdims=True)


def _logL(lat, prim, eta, Lsp=None):
    L, _, _ = obs_lik(prim, eta) if Lsp is None else Lsp
    return [np.log(np.maximum(L[y][0][a], 1e-300)) for (a, y) in lat.types]


# ------------------------------------------------------------------------------------------------ policies
def policy_fixed(lat, k, strategy, n):
    """Fixed retry limit: k attempts with one strategy, then escalate."""
    return lambda d, node, b: np.full(n, strategy if d < k else STOP)


def policy_first_stall(lat, kmax, n):
    """Escalate at the first observed torque stall (Xiao 2026); engagement failures retried up to kmax attempts."""
    ts = [i for i, (a, y) in enumerate(lat.types) if y == 'TS']
    def f(d, node, b):
        stalled = any(node[i] > 0 for i in ts)
        return np.full(n, STOP if (stalled or d >= kmax) else U)
    return f


def osla_gain(prim, b, a, decide_Cd=True):
    """One-step look-ahead net gain of attempting with strategy a minus its cost; >0 means attempt."""
    Cd = prim['Cd'][:, None] if decide_Cd else 0.0
    g = prim['q'][a] * prim['H'] - prim['r'][a] * prim['d'] * Cd
    return (b * g).sum(1) - prim['mu'][:, a]


def policy_osla(prim, strategy, decide_Cd=True):
    def f(d, node, b):
        go = osla_gain(prim, b, strategy, decide_Cd) > 0
        return np.where(go, strategy, STOP)
    return f


def solve_dp(lat, prim, b0, eta, decide_Cd=True):
    """Exact backward induction on the lattice (Algorithm 1). Returns action table and root value.

    Value = expected (attempt time + escalation cost + C_d * damage) from a node, under belief b0 and
    the counts at that node.  Allows switching between the strategies contained in lat.strategies.
    """
    n = prim['n']
    Lsp = obs_lik(prim, eta)
    logL = _logL(lat, prim, eta, Lsp)
    L = Lsp[0]
    Cd = prim['Cd'][:, None] if decide_Cd else 0.0
    V_next = None
    actions = [None] * (lat.K + 1)
    for d in range(lat.K, -1, -1):
        nodes = lat.layers[d]
        Vd = np.empty((len(nodes), n)); Ad = np.empty((len(nodes), n), int)
        for i, node in enumerate(nodes):
            b = belief(lat, node, b0, logL)
            best = (b * prim['H']).sum(1)
            act = np.full(n, STOP)
            if d < lat.K:
                for a in lat.strategies:
                    c = prim['mu'][:, a] + (b * prim['r'][a] * prim['d'] * Cd).sum(1)
                    for t, (aa, y) in enumerate(lat.types):
                        if aa != a:
                            continue
                        Py = (b * L[y][0][a]).sum(1)
                        c = c + Py * V_next[lat.child(d, i, t)]
                    better = c < best - 1e-12
                    best = np.where(better, c, best); act = np.where(better, a, act)
            Vd[i] = best; Ad[i] = act
        actions[d] = Ad
        V_next = Vd
    return actions, V_next[0]


# ------------------------------------------------------------------------------------------------ evaluator
def evaluate(lat, prim, b0, policy, eta_belief, true_prim=None, eta_true='same', wear=None, events=False):
    """Exact per-state evaluation of a policy for one inspection outcome.

    prim / eta_belief: model the policy believes (beliefs at nodes); true_prim / eta_true: model that
    generates outcomes (robustness); wear: true per-attempt decay of p.  Lattice observation types must
    have the same structure under both etas (both None, or both numeric).
    Returns dict of (n,3) arrays conditional on the hidden state: P_esc, EX, EX2 (time excl. inspection),
    Estall (true stalls), G = E[(1-d)^stalls], EA (attempts); optional terminal events.
    """
    tp = prim if true_prim is None else true_prim
    et = eta_belief if eta_true == 'same' else eta_true
    n = prim['n']
    logL = _logL(lat, prim, eta_belief)
    out = {k: np.zeros((n, 3)) for k in ('P_esc', 'EX', 'EX2', 'Estall', 'G', 'EA')}
    ev = []
    mass = [np.ones((n, 3))]; massw = [np.ones((n, 3))]
    mu, var, H, d = tp['mu'], tp['var'], tp['H'], tp['d']
    for dep in range(lat.K + 1):
        nodes = lat.layers[dep]
        Lsp, q, r = obs_lik(tp, et, depth=dep, wear=wear)
        last = dep == lat.K
        nxt = [] if last else [np.zeros((n, 3)) for _ in lat.layers[dep + 1]]
        nxtw = [] if last else [np.zeros((n, 3)) for _ in lat.layers[dep + 1]]
        for i, node in enumerate(nodes):
            M, Mw = mass[i], massw[i]
            if not M.any():
                continue
            b = belief(lat, node, b0, logL)
            act = np.full(n, STOP) if last else np.asarray(policy(dep, node, b))
            cU, cI = lat.strat_counts(node)
            st = (act == STOP)[:, None]
            m_t = cU * mu[:, 0:1] + cI * mu[:, 1:2] + H
            v_t = cU * var[:, 0:1] + cI * var[:, 1:2]
            pr = M * st
            out['P_esc'] += pr; out['EX'] += pr * m_t; out['EX2'] += pr * (v_t + m_t ** 2)
            out['EA'] += pr * (cU + cI); out['G'] += Mw * st
            if events:
                ev.append((cU, cI, 1, pr))
            for a in lat.strategies:
                go = (act == a)[:, None]
                if not go.any():
                    continue
                Ma, Mwa = M * go, Mw * go
                nU, nI = cU + (a == U), cI + (a == I)
                m_s = nU * mu[:, 0:1] + nI * mu[:, 1:2]
                v_s = nU * var[:, 0:1] + nI * var[:, 1:2]
                ps = Ma * q[a]
                out['EX'] += ps * m_s; out['EX2'] += ps * (v_s + m_s ** 2); out['EA'] += ps * (nU + nI)
                out['G'] += Mwa * q[a]
                out['Estall'] += Ma * r[a]
                if events:
                    ev.append((nU, nI, 0, ps))
                for t, (aa, y) in enumerate(lat.types):
                    if aa != a:
                        continue
                    Lobs, Lef, Lts = Lsp[y]
                    j = lat.child(dep, i, t)
                    nxt[j] += Ma * Lobs[a]
                    nxtw[j] += Mwa * (Lef[a] + (1 - d) * Lts[a])
        mass, massw = nxt, nxtw
    if events:
        out['events'] = ev
    return out


# ------------------------------------------------------------------------------------------------ joint level
def joint_eval(P, cls_tman, t_oh, eta, design, policy_spec, b0_mean=None, inspect=True, K=K_CAP,
               true_P=None, wear=None, e_state_true=None, decide_eta='same', events=False):
    """Evaluate one joint class under a named policy, mixing over inspection outcomes.

    Returns per-state (n,3) results incl. inspection time, and the actions used.
    policy_spec: ('fixed', k) | ('fixed_a', k, strategy) | ('fixed_io', k_clear, k_flag) | ('first_stall', kmax) | ('osla',) |
                 ('osla_noCd',) | ('dp',) | ('dp_switch',)
    b0_mean: prior used by the policy (default: population mean of theta).
    """
    prim = joint_primitives(P, cls_tman, t_oh, eta, design)
    tprim = prim if (true_P is None and e_state_true is None) else joint_primitives(
        true_P if true_P is not None else P, cls_tman, t_oh, eta, design, e_state=e_state_true)
    n = prim['n']
    eta_dec = eta if decide_eta == 'same' else decide_eta
    prim_dec = prim
    theta = P['mu_theta'] if b0_mean is None else b0_mean
    pi = prior_state(theta, P['fS'])
    kind = policy_spec[0]
    use_insp = inspect and kind in ('fixed_io', 'osla', 'osla_noCd', 'dp', 'dp_switch')
    if use_insp:
        Lo = inspection_lik(design['sigma'], design['psi'], n)
        outcomes = [0, 1]
        t_insp = np.broadcast_to(np.asarray(design['t_insp'], float), (n,))
    else:
        Lo = np.ones((n, 1, 3)); outcomes = [0]; t_insp = np.zeros(n)
    res = {k: np.zeros((n, 3)) for k in ('P_esc', 'EX', 'EX2', 'Estall', 'G', 'EA')}
    evs = []
    info = {}
    for o in outcomes:
        w = Lo[:, o, :]
        po = pi * w
        b0 = po / np.maximum(po.sum(1, keepdims=True), 1e-300)
        if kind in ('fixed', 'first_stall'):
            lat = Lattice([U], eta_dec if kind == 'first_stall' else None, K)
            pol = policy_fixed(lat, policy_spec[1], U, n) if kind == 'fixed' else policy_first_stall(lat, policy_spec[1], n)
        elif kind == 'fixed_a':                    # fixed limit k with strategy a, no inspection
            lat = Lattice([policy_spec[2]], None, K); pol = policy_fixed(lat, policy_spec[1], policy_spec[2], n)
        elif kind == 'fixed_io':                   # ('fixed_io', k_clear, k_flag[, a_clear, a_flag])
            a = (policy_spec[3 + o] if len(policy_spec) > 3 else (U if o == 0 else I))
            k = policy_spec[1 + o]
            lat = Lattice([a], None, K); pol = policy_fixed(lat, k, a, n)
        elif kind in ('osla', 'osla_noCd', 'dp'):
            # choose one strategy per inspection outcome by its DP value at the root (no switching)
            best_v, best = None, None
            for a in (U, I):                       # the informed strategy is available with or without inspection
                latA = Lattice([a], eta_dec, K)
                actA, vA = solve_dp(latA, prim_dec, b0, eta_dec, decide_Cd=(kind != 'osla_noCd'))
                if best_v is None:
                    best_v, best = vA.copy(), np.full(n, a)
                else:
                    sw = vA < best_v - 1e-12
                    best_v = np.where(sw, vA, best_v); best = np.where(sw, a, best)
            info[o] = best
            # evaluate per chosen strategy (samples may differ): run both and select
            parts = {}
            for a in np.unique(best):
                lat = Lattice([int(a)], eta_dec, K)
                if kind == 'dp':
                    act, _ = solve_dp(lat, prim_dec, b0, eta_dec)
                    pol = _table(lat, act)
                else:
                    pol = policy_osla(prim_dec, int(a), decide_Cd=(kind != 'osla_noCd'))
                parts[int(a)] = (lat, pol)
            r_o = None
            for a, (lat, pol) in parts.items():
                r_a = evaluate(lat, prim_dec, b0, pol, eta_dec, true_prim=tprim, eta_true=eta_t(lat, eta), wear=wear, events=events)
                sel = (best == a)[:, None]
                if r_o is None:
                    r_o = {k: (v * sel if k != 'events' else v) for k, v in r_a.items()}
                else:
                    for k in r_o:
                        if k != 'events':
                            r_o[k] = r_o[k] + r_a[k] * sel
            _acc(res, r_o, w, evs, events)
            continue
        elif kind == 'dp_switch':
            lat = Lattice([U, I], eta_dec, policy_spec[1] if len(policy_spec) > 1 else 12)
            act, _ = solve_dp(lat, prim_dec, b0, eta_dec)
            pol = _table(lat, act)
        else:
            raise ValueError(kind)
        r_o = evaluate(lat, prim_dec, b0, pol, lat_eta_val(lat, eta_dec), true_prim=tprim, eta_true=eta_t(lat, eta), wear=wear, events=events)
        _acc(res, r_o, w, evs, events)
    # inspection time adds to every joint
    ti = t_insp[:, None]
    res['EX2'] = res['EX2'] + 2 * ti * res['EX'] + ti ** 2
    res['EX'] = res['EX'] + ti
    res['prim'] = tprim
    res['t_insp'] = t_insp
    res['strategy_choice'] = info
    if events:
        res['events'] = evs
    return res


def lat_eta(lat):
    return None if lat.types[0][1] == 'F' else 'sig'


def eta_t(lat, eta):
    """True eta compatible with the lattice: None if the lattice ignores signatures."""
    return None if lat.types[0][1] == 'F' else eta


def lat_eta_val(lat, eta_dec):
    return None if lat.types[0][1] == 'F' else eta_dec


def _table(lat, actions):
    def f(d, node, b):
        return actions[d][lat.index[d][node]]
    return f


def _acc(res, r_o, w, evs, events):
    for k in ('P_esc', 'EX', 'EX2', 'Estall', 'G', 'EA'):
        res[k] += w * r_o[k]
    if events:
        evs.append((w, r_o['events']))
