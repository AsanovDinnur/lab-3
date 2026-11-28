"""
Part B.3 - Coordination by SHARED FUZZY INPUTS.

The source paper's future work: "consider both under-control intersection
and its adjacent intersection".  We add neighbour information as fuzzy inputs:

    Dg = free space (0..1) on the links the CURRENT GREEN approaches feed,
         i.e. the downstream neighbours' entry links.        Blocked / Tight / Free
    Dr = same for the links the RED approaches would feed.   Blocked / Tight / Free

Why these inputs: in the naive network the failure mechanism is spillback.
An approach whose exit link is full has a long queue (qg large), so the
isolated controller EXTENDS its green - green time that moves nobody.
Meanwhile an approach whose exit is free waits on red.  Dg and Dr let the
controller see exactly that.

Rule extension (9 extra "gating" rules, combined with the 48 base rules):
                     Dr = Blocked   Dr = Tight   Dr = Free
    Dg = Blocked         keep          Zero         Zero
    Dg = Tight           keep          keep         half
    Dg = Free            more          keep         keep
  keep = base rule consequent unchanged (factor 1.0)
  half = base consequent halved (0.5), Zero = factor 0
  more = factor 1.5 (switching to red would be wasted, its exits are full)

In FNN form this stays a 5-layer network: the rule layer gets the product of
the base rule firing and the gate rule firing (48 x 9 = 432 product nodes);
because product + normalisation factorises, the output is exactly
     dt = FNN_base(qg, qr, AV) * gate(Dg, Dr),   gate = sum(mu_norm * factor).
So the GA-tuned Part-A weights are reused unchanged, and the gate is a small
readable fuzzy layer on top.
"""
import numpy as np
from . import fnn, fuzzy as F

D_TERMS = {"B": (0.0, 0.12), "T": (0.35, 0.15), "F": (1.0, 0.40)}   # Gaussian (centre, width)
D_ORDER = ["B", "T", "F"]
#               Dr:  B    T    F
GATE = np.array([[1.0, 0.0, 0.0],     # Dg = Blocked
                 [1.0, 1.0, 0.5],     # Dg = Tight
                 [1.5, 1.0, 1.0]])    # Dg = Free


def mu_d(x, terms=D_TERMS):
    return np.array([np.exp(-((x - terms[k][0]) / terms[k][1]) ** 2) for k in D_ORDER])


def gate(dg, dr, gate_table=GATE, terms=D_TERMS):
    w = np.outer(mu_d(dg, terms), mu_d(dr, terms))       # 9 gate-rule firings (product)
    return float((w * gate_table).sum() / (w.sum() + 1e-12))


class CoordinatedController:
    adaptive = True
    uses_context = True

    def __init__(self, base_params, gate_table=GATE, terms=D_TERMS, name="FNN-GA + shared inputs"):
        self.base = fnn.FNNController(base_params)
        self.gate_table, self.terms, self.name = gate_table, terms, name

    def __call__(self, qg, qr, av, ctx):
        g = gate(ctx["down_free"], ctx["down_free_red"], self.gate_table, self.terms)
        return float(np.clip(self.base(qg, qr, av) * g, 0, F.DT_MAX))

    def __repr__(self):
        return self.name


# ----------------------------------------------------------------------------
# GA tuning of the gate with a NETWORK-LEVEL fitness
# ----------------------------------------------------------------------------
# Genes (13): the 9 gate factors in [0, 2], the centre of 'Tight' in [0.1, 0.7]
# and the widths of Blocked / Tight / Free in [0.05, 0.6].
# Fitness: for each training scenario, network-average trip delay divided by
# the naive network's delay on the same scenario, averaged -> lower is better
# (1.0 = no better than naive).  The 48 base rules stay frozen (Part-A GA).
# Training scenarios use seeds 100-101 only; evaluation uses seeds 0-9.
TRAIN_SCEN = [(1.0, 100), (1.1, 100), (1.2, 101)]
G_LO = np.r_[np.zeros(9), 0.10, np.full(3, 0.05)]
G_HI = np.r_[np.full(9, 2.0), 0.70, np.full(3, 0.60)]


def decode(genes):
    table = genes[:9].reshape(3, 3)
    terms = {"B": (0.0, genes[10]), "T": (genes[9], genes[11]), "F": (1.0, genes[12])}
    return table, terms


def encode(table=GATE, terms=D_TERMS):
    return np.r_[table.ravel(), terms["T"][0], terms["B"][1], terms["T"][1], terms["F"][1]]


def _eval(args):
    from . import network as Nw
    genes, base, scen, T = args
    table, terms = decode(genes)
    return [Nw.simulate_network([CoordinatedController(base, table, terms) for _ in range(9)],
                                T=T, seed=s, scale=sc)["avg_trip_delay"] for sc, s in scen]


def tune_gate(base, pop_size=16, gens=15, pc=0.5, pm=0.1, seed=0, T=7200, workers=2, verbose=True):
    from multiprocessing import Pool
    from . import network as Nw, sim
    rng = np.random.default_rng(seed)
    naive = np.array([Nw.simulate_network([sim.AdaptiveController(fnn.FNNController(base), "n")
                                           for _ in range(9)], T=T, seed=s, scale=sc)["avg_trip_delay"]
                      for sc, s in TRAIN_SCEN])
    g0 = encode()
    pop = np.clip(g0 + rng.normal(0, 0.15, (pop_size, g0.size)) * (G_HI - G_LO), G_LO, G_HI)
    pop[0] = g0
    hist = []
    with Pool(workers) as P:
        for gen in range(gens + 1):
            D = np.array(P.map(_eval, [(g, base, TRAIN_SCEN, T) for g in pop]))
            fit = (D / naive).mean(1)                       # lower = better
            o = np.argsort(fit)
            hist.append((fit[o[0]], fit.mean()))
            if verbose:
                print(f"[gate GA] gen {gen:2d}  best {fit[o[0]]:.3f}  mean {fit.mean():.3f}  "
                      f"delays {np.round(D[o[0]], 1)}", flush=True)
            if gen == gens:
                break
            cand = rng.integers(0, pop_size, (pop_size, 3))
            par = pop[cand[np.arange(pop_size), np.argmin(fit[cand], 1)]]
            kids = par.copy(); h = pop_size // 2
            do = rng.random(h) < pc
            al = rng.uniform(-0.25, 1.25, (h, g0.size))
            kids[:h][do] = (par[:h] + al * (par[h:2*h] - par[:h]))[do]
            kids[h:2*h][do] = (par[h:2*h] + al * (par[:h] - par[h:2*h]))[do]
            m = rng.random(kids.shape) < pm
            kids = np.clip(kids + m * rng.normal(0, 0.1, kids.shape) * (G_HI - G_LO), G_LO, G_HI)
            kids[:2] = pop[o[:2]]
            pop = kids
    return pop[o[0]], np.array(hist), naive
