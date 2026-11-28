"""
Part A.1 - Mamdani fuzzy controller for green-phase extension.

Inputs  (paper notation):
    qr  - queuing vehicles on the approaches that are currently RED     [0, 90] veh
    qg  - queuing vehicles on the approaches that are currently GREEN   [0, 90] veh
    AV  - vehicles that arrived on the GREEN approaches in the last
          sampling interval (10 s)                                      [0, 8]  veh
Output:
    dt  - extension of the current green phase                         [0, 30] s

Membership-function shapes and break-points are read off Fig. 1 of the
source paper (triangles in the middle, shoulders/trapezoids at the ends).
The output universe is rescaled to [0, 30] s because the lab fixes e(max)=30 s.
"""
import itertools
import numpy as np

# ----------------------------------------------------------------------------
# Membership functions
# ----------------------------------------------------------------------------

def trapmf(x, a, b, c, d):
    """Trapezoid with feet a,d and shoulders b,c. a==b or c==d gives a shoulder."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    # rising edge
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    # plateau
    y[(x >= b) & (x <= c)] = 1.0
    # falling edge
    if d > c:
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    return y


def trimf(x, a, b, c):
    return trapmf(x, a, b, b, c)


# (a, b, c, d) trapezoid parameters for every linguistic term
Q_TERMS = {            # used for both qg and qr, universe 0..90 veh
    "S":  (0, 0, 0, 20),
    "M":  (10, 30, 30, 50),
    "L":  (40, 60, 60, 80),
    "VL": (70, 80, 90, 90),
}
AV_TERMS = {           # universe 0..8 veh per 10 s
    "L": (0, 0, 0, 3),
    "M": (2, 4, 4, 6),
    "H": (4.5, 7, 8, 8),
}
DT_TERMS = {           # universe 0..30 s
    "Z": (0, 0, 0, 8),
    "S": (4, 11, 11, 18),
    "M": (14, 20, 20, 26),
    "L": (22, 28, 30, 30),
}
Q_MAX, AV_MAX, DT_MAX = 90.0, 8.0, 30.0

Q_ORDER = ["S", "M", "L", "VL"]
AV_ORDER = ["L", "M", "H"]
DT_ORDER = ["Z", "S", "M", "L"]

# ----------------------------------------------------------------------------
# Rule base: 4 (qg) x 4 (qr) x 3 (AV) = 48 rules
# ----------------------------------------------------------------------------
# Design principle (stated so it can be defended in the report):
#   * more cars queued on GREEN  (qg)  -> extend more   (weight +1.0)
#   * more cars arriving on GREEN (AV) -> extend more   (weight +0.5)
#   * more cars queued on RED    (qr)  -> extend less   (weight -1.5)
# qr gets the largest weight because starving the red approaches is what
# makes waiting time explode.  Using the term index (S=0..VL=3, L=0..H=2)
#       score = qg_idx + 0.5*AV_idx - 1.5*qr_idx
# and   score < 0 -> Z,  0 <= score < 1.5 -> S,  1.5 <= score < 2.5 -> M,  else L.
# These weights/thresholds were chosen as the simplest monotone rule that
# reproduces ALL six example rules printed in the source (checked below).

W_QG, W_AV, W_QR = 1.0, 0.5, -1.5


def _consequent(qg_i, qr_i, av_i):
    s = W_QG * qg_i + W_AV * av_i + W_QR * qr_i
    if s < 0:
        return "Z"
    if s < 1.5:
        return "S"
    if s < 2.5:
        return "M"
    return "L"


def build_rule_base():
    """List of (qg_term, qr_term, av_term, dt_term)."""
    rules = []
    for (gi, g), (ri, r), (ai, a) in itertools.product(
            enumerate(Q_ORDER), enumerate(Q_ORDER), enumerate(AV_ORDER)):
        rules.append((g, r, a, _consequent(gi, ri, ai)))
    return rules


# The six rules printed in the paper (Table I) -- must be reproduced exactly.
PAPER_RULES = [
    ("S", "S", "L", "S"),
    ("L", "M", "M", "S"),
    ("M", "L", "L", "Z"),
    ("M", "VL", "H", "Z"),
    ("VL", "S", "L", "L"),
    ("S", "VL", "H", "Z"),
]

RULES = build_rule_base()


def check_against_paper(rules=RULES):
    table = {(g, r, a): d for g, r, a, d in rules}
    bad = [(g, r, a, d, table[(g, r, a)]) for g, r, a, d in PAPER_RULES
           if table[(g, r, a)] != d]
    return bad


# ----------------------------------------------------------------------------
# Mamdani inference: min for AND, max aggregation, centroid defuzzification
# ----------------------------------------------------------------------------
_DT_GRID = np.linspace(0, DT_MAX, 301)
_DT_MF = {k: trapmf(_DT_GRID, *p) for k, p in DT_TERMS.items()}


def fuzzify(qg, qr, av):
    qg, qr, av = min(qg, Q_MAX), min(qr, Q_MAX), min(av, AV_MAX)
    mu_g = {k: float(trapmf([qg], *p)[0]) for k, p in Q_TERMS.items()}
    mu_r = {k: float(trapmf([qr], *p)[0]) for k, p in Q_TERMS.items()}
    mu_a = {k: float(trapmf([av], *p)[0]) for k, p in AV_TERMS.items()}
    return mu_g, mu_r, mu_a


def infer(qg, qr, av, rules=RULES, return_firing=False):
    """Return green extension dt in seconds."""
    mu_g, mu_r, mu_a = fuzzify(qg, qr, av)
    agg = np.zeros_like(_DT_GRID)
    firing = []
    for g, r, a, d in rules:
        w = min(mu_g[g], mu_r[r], mu_a[a])          # AND = min
        firing.append(w)
        if w > 0:
            agg = np.maximum(agg, np.minimum(w, _DT_MF[d]))   # clip + max
    if agg.sum() == 0:
        dt = 0.0
    else:
        dt = float((agg * _DT_GRID).sum() / agg.sum())        # centroid
    return (dt, np.array(firing)) if return_firing else dt


if __name__ == "__main__":
    print("Rule base size:", len(RULES))
    print("Mismatches with paper's 6 rules:", check_against_paper())
    for case in [(5, 5, 1), (85, 5, 1), (40, 40, 4), (10, 85, 7), (60, 20, 7)]:
        print("qg=%2d qr=%2d AV=%d -> dt=%.1f s" % (*case, infer(*case)))
