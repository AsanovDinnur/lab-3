"""
Part A.4a - Training data for the GA: (qg, qr, AV) -> target extension t.

The source trains the FNN against a squared error E = 1/2 * sum (t - o)^2 but
does not say where the targets t come from.  We generate them with a
LOOK-AHEAD ORACLE:

  1. Run the simulator with the hand-made fuzzy controller on several
     demand levels and seeds, and record the intersection state at every
     first extension decision (right after g_min).
  2. For each recorded state, try every candidate extension
     dt in {0, 2, ..., 30} s and simulate the next HORIZON seconds
     K times with fresh Poisson arrivals at the CURRENT rates (the oracle
     does not see the real future - only the current demand level, which a
     detector could estimate).  After the candidate extension, the rollout
     uses a simple "serve until empty" rule (g_min <= green <= g_min+e_max).
  3. Cost of a candidate = expected total vehicle-seconds of queue over the
     horizon (i.e. total delay).  The target t is the cheapest candidate.

So the GA teaches the FNN to approximate "the extension that minimises
delay over the next couple of cycles", which is the paper's optimisation
criterion (queue length and waiting time), expressed as supervised targets.
"""
import numpy as np
from . import sim, fuzzy as F

CANDIDATES = np.arange(0, sim.E_MAX + 1, 2)     # 16 candidate extensions
HORIZON = 150                                    # s  (~2 cycles)
K_SAMPLES = 8                                    # Monte-Carlo futures per candidate


def rollout_costs(q0, phase0, rate, rng, horizon=HORIZON, k=K_SAMPLES):
    """Expected queue integral for every candidate extension.
    q0: (4,) queue per approach at the decision instant; rate: (4,) veh/s."""
    C = len(CANDIDATES)
    M = C * k
    ext = np.repeat(CANDIDATES, k).astype(float)
    q = np.tile(np.asarray(q0, float), (M, 1))
    phase = np.full(M, phase0)
    mode = np.where(ext == 0, 1, 0)          # 0 green, 1 intergreen
    t_in = np.zeros(M)
    first = ext > 0
    green_of = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], float)   # phase -> mask
    arr = rng.poisson(np.broadcast_to(rate, (horizon, M, 4)))
    cost = np.zeros(M)
    for h in range(horizon):
        q += arr[h]
        gmask = green_of[phase] * (mode == 0)[:, None]
        q -= np.minimum(q, sim.SAT_FLOW) * gmask
        cost += q.sum(1)
        t_in += 1
        gq = (q * green_of[phase]).sum(1)
        is_green = mode == 0
        end_first = first & is_green & (t_in >= ext)
        end_other = (~first) & is_green & (
            ((t_in >= sim.G_MIN) & (gq < 0.5)) | (t_in >= sim.G_MIN + sim.E_MAX))
        end = end_first | end_other
        inter_done = (mode == 1) & (t_in >= sim.INTERGREEN)
        # apply transitions
        mode = np.where(end, 1, mode)
        first = first & ~end
        phase = np.where(inter_done, 1 - phase, phase)
        mode = np.where(inter_done, 0, mode)
        t_in = np.where(end | inter_done, 0, t_in)
    return cost.reshape(C, k).mean(1)


def collect_states(demand_levels=((0.30, 0.20, 1.4), (0.36, 0.24, 1.5), (0.40, 0.26, 1.5)),
                   seeds=(100, 101, 102), T=7200):
    """States at first-extension decisions, logged while the fuzzy controller runs."""
    ctrl = sim.AdaptiveController(F.infer, "Fuzzy")
    states = []
    for lvl in demand_levels:
        rates = sim.demand_profile(T, *lvl)
        for s in seeds:
            r = sim.simulate(ctrl, sim.poisson_arrivals(rates, s), record_decisions=True)
            for d in r["decisions"]:
                if d["first"]:
                    d = dict(d); d["rate"] = rates[d["t"]]
                    states.append(d)
    return states


def build_dataset(seed=0, **kw):
    rng = np.random.default_rng(seed)
    states = collect_states(**kw)
    X, y, curves = [], [], []
    for d in states:
        c = rollout_costs(d["q"], d["phase"], d["rate"], rng)
        X.append([d["qg"], d["qr"], d["av"]])
        y.append(CANDIDATES[np.argmin(c)])
        curves.append(c)
    return np.array(X, float), np.array(y, float), np.array(curves)
