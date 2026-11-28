"""
Part A.2 - Five-layer fuzzy neural network (FNN) implementing the controller.

    Layer 1  input + fuzzification : O_jk = exp(-(x_j - a_jk)^2 / b_jk^2)
             (Gaussian MFs exactly as in the source slide; 4 for qr, 4 for qg,
              3 for AV -> 11 nodes)
    Layer 2  rule / product layer : w_r = mu_qg * mu_qr * mu_AV  (48 nodes)
    Layer 3  normalization        : wn_r = w_r / sum(w)
    Layer 4  consequent (defuzz.) : wn_r * c_r, where c_r is the crisp
                                    centre of rule r's output term
    Layer 5  output               : dt = sum_r wn_r * c_r  (centre-average)

Trainable parameters ("weights", the GA chromosome), 70 genes in total:
    a_jk, b_jk for the 11 MFs   -> 22 genes
    c_r for the 48 rules        -> 48 genes
They are INITIALISED from the hand-made fuzzy controller (fuzzy.py), so
before any training the FNN already behaves like the expert rule base.

The forward pass is vectorised over a whole GA population at once:
params shape (P, 70), inputs shape (N, 3) -> outputs (P, N).
"""
import numpy as np
from . import fuzzy as F

# order of MF nodes in layer 1
MF_NODES = ([("qg", t) for t in F.Q_ORDER] +
            [("qr", t) for t in F.Q_ORDER] +
            [("av", t) for t in F.AV_ORDER])
N_MF = len(MF_NODES)            # 11
N_RULES = len(F.RULES)          # 48
N_GENES = 2 * N_MF + N_RULES    # 70

_node_idx = {n: i for i, n in enumerate(MF_NODES)}
# for every rule, which layer-1 node feeds it from each input
RULE_IDX = np.array([[_node_idx[("qg", g)], _node_idx[("qr", r)], _node_idx[("av", a)]]
                     for g, r, a, _ in F.RULES])          # (48, 3)
INPUT_OF_NODE = np.array([{"qg": 0, "qr": 1, "av": 2}[v] for v, _ in MF_NODES])
SCALE = np.array([F.Q_MAX, F.Q_MAX, F.AV_MAX])            # used to normalise inputs


def _gauss_from_trap(p, umax):
    """Convert a trapezoid (a,b,c,d) to a Gaussian (centre, width) in
    normalised units [0,1]: centre = middle of plateau, width chosen so that
    the Gaussian equals 0.5 where the trapezoid equals 0.5."""
    a, b, c, d = p
    centre = (b + c) / 2
    half_at_05 = max((c - b) / 2 + ((b - a) + (d - c)) / 4, 1e-3)
    width = half_at_05 / np.sqrt(np.log(2))   # exp(-(h/w)^2)=0.5
    return centre / umax, width / umax


def initial_params():
    a, b = [], []
    for var, t in MF_NODES:
        if var == "av":
            ca, wb = _gauss_from_trap(F.AV_TERMS[t], F.AV_MAX)
        else:
            ca, wb = _gauss_from_trap(F.Q_TERMS[t], F.Q_MAX)
        a.append(ca); b.append(wb)
    # crisp centre of each output term (centroid of its trapezoid), in seconds
    grid = np.linspace(0, F.DT_MAX, 301)
    centre = {k: float((F.trapmf(grid, *p) * grid).sum() / F.trapmf(grid, *p).sum())
              for k, p in F.DT_TERMS.items()}
    c = [centre[d] for *_, d in F.RULES]
    return np.concatenate([a, b, c])


def unpack(params):
    params = np.atleast_2d(params)
    a = params[:, :N_MF]
    b = np.abs(params[:, N_MF:2 * N_MF]) + 1e-3      # width must stay > 0
    c = params[:, 2 * N_MF:]
    return a, b, c


def forward(params, X, return_layers=False):
    """params (P,70) or (70,);  X (N,3) columns = [qg, qr, AV] in vehicles.
    Returns dt in seconds, shape (P,N)."""
    a, b, c = unpack(params)
    Xn = np.clip(np.asarray(X, float) / SCALE, 0, 1)          # (N,3)
    x_node = Xn[:, INPUT_OF_NODE]                              # (N,11)
    # Layer 1: Gaussian membership         -> (P,N,11)
    mu = np.exp(-((x_node[None] - a[:, None, :]) ** 2) / (b[:, None, :] ** 2))
    # Layer 2: product T-norm per rule     -> (P,N,48)
    w = mu[:, :, RULE_IDX[:, 0]] * mu[:, :, RULE_IDX[:, 1]] * mu[:, :, RULE_IDX[:, 2]]
    # Layer 3: normalisation
    wn = w / (w.sum(axis=2, keepdims=True) + 1e-12)
    # Layer 4: weight by rule consequent
    l4 = wn * c[:, None, :]
    # Layer 5: sum -> crisp output, clipped to physical range
    out = np.clip(l4.sum(axis=2), 0, F.DT_MAX)
    if return_layers:
        return out, dict(mu=mu, w=w, wn=wn)
    return out


class FNNController:
    """Thin wrapper so the simulator can call fnn(qg, qr, av) -> dt."""
    def __init__(self, params=None):
        self.params = initial_params() if params is None else np.asarray(params)

    def __call__(self, qg, qr, av):
        return float(forward(self.params, np.array([[qg, qr, av]]))[0, 0])


if __name__ == "__main__":
    p0 = initial_params()
    print("genes:", N_GENES, " initial params shape:", p0.shape)
    fnn = FNNController(p0)
    for case in [(5, 5, 1), (85, 5, 1), (40, 40, 4), (10, 85, 7), (60, 20, 7)]:
        print("qg=%2d qr=%2d AV=%d  fuzzy=%.1f s  FNN(init)=%.1f s"
              % (*case, F.infer(*case), fnn(*case)))
