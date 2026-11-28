"""
Part A.4b - Real-coded genetic algorithm that tunes the FNN weights.

Chromosome  : the 70 FNN parameters (11 MF centres, 11 MF widths, 48 rule
              consequents), real-valued.
Error       : E = mean( ((t - o) / DT_MAX)^2 )  -- the paper's squared error,
              averaged and normalised to [0,1] so the stop rule is scale-free.
Fitness     : f = 1 / (1 + E)   in (0,1];  f -> 1 as error -> 0.
Stop rule   : (1 - f_best) <= eps (eps = 0.01, as in the source), or max_gen.

Operators (defaults = source parameters):
  selection : tournament of size 3 (simple, scale-independent, keeps
              pressure moderate)
  crossover : with probability pc = 0.5 a pair is recombined by
              intermediate recombination: child = p1 + alpha*(p2 - p1),
              alpha ~ U(-0.25, 1.25) per gene (lets children step slightly
              outside the parents' box)
  mutation  : each gene, with probability pm = 0.01, gets Gaussian noise
              (sigma = 10 % of that gene's range)
  elitism   : the 2 best individuals are copied unchanged
"""
import numpy as np
from . import fnn, fuzzy as F

# per-gene bounds (centres/widths are in normalised input units)
LO = np.concatenate([np.zeros(fnn.N_MF), np.full(fnn.N_MF, 0.02), np.zeros(fnn.N_RULES)])
HI = np.concatenate([np.ones(fnn.N_MF), np.full(fnn.N_MF, 1.0), np.full(fnn.N_RULES, F.DT_MAX)])
SIGMA = 0.10 * (HI - LO)


def error(pop, X, y):
    out = fnn.forward(pop, X)                       # (P,N)
    return (((out - y[None]) / F.DT_MAX) ** 2).mean(1)


def run_ga(X, y, pop_size=220, pc=0.5, pm=0.01, eps=0.01, max_gen=300,
           init=None, seed=0, init_spread=0.05, verbose=False):
    rng = np.random.default_rng(seed)
    p0 = fnn.initial_params() if init is None else init
    # initial population: the rule-base solution + jittered copies of it
    pop = p0 + rng.normal(0, 1, (pop_size, p0.size)) * init_spread * (HI - LO)
    pop[0] = p0
    pop = np.clip(pop, LO, HI)
    hist = dict(best_f=[], mean_f=[], best_E=[])
    for gen in range(max_gen + 1):
        E = error(pop, X, y)
        f = 1.0 / (1.0 + E)
        order = np.argsort(-f)
        hist["best_f"].append(f[order[0]]); hist["mean_f"].append(f.mean())
        hist["best_E"].append(E[order[0]])
        if verbose and gen % 25 == 0:
            print(f"gen {gen:3d}  best f={f[order[0]]:.4f}  1-f={1-f[order[0]]:.4f}  "
                  f"RMSE={np.sqrt(E[order[0]])*F.DT_MAX:.2f}s")
        if 1 - f[order[0]] <= eps or gen == max_gen:
            break
        # --- selection (tournament, k=3)
        cand = rng.integers(0, pop_size, (pop_size, 3))
        parents = pop[cand[np.arange(pop_size), np.argmax(f[cand], 1)]]
        # --- crossover (intermediate recombination, prob pc per pair)
        kids = parents.copy()
        half = pop_size // 2
        a, b = parents[:half], parents[half:2 * half]
        do = rng.random(half) < pc
        alpha = rng.uniform(-0.25, 1.25, a.shape)
        kids[:half][do] = (a + alpha * (b - a))[do]
        kids[half:2 * half][do] = (b + alpha * (a - b))[do]
        # --- mutation (per gene, prob pm)
        mask = rng.random(kids.shape) < pm
        kids = kids + mask * rng.normal(0, 1, kids.shape) * SIGMA
        kids = np.clip(kids, LO, HI)
        # --- elitism
        kids[:2] = pop[order[:2]]
        pop = kids
    best = pop[np.argmax(1 / (1 + error(pop, X, y)))]
    hist["generations"] = gen
    hist["converged"] = bool(1 - hist["best_f"][-1] <= eps)
    return best, {k: np.array(v) if isinstance(v, list) else v for k, v in hist.items()}
