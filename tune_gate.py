import numpy as np, json
from semaphore import coordinated as C
if __name__ == "__main__":
    base = np.load("results/best_params.npy")
    g, hist, naive = C.tune_gate(base)
    np.save("results/gate_genes.npy", g); np.save("results/gate_hist.npy", hist)
    t, terms = C.decode(g)
    print("gate table\n", np.round(t, 2)); print("terms", {k: tuple(round(x, 3) for x in v) for k, v in terms.items()})
