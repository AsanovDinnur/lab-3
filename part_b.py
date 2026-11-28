"""
Part B entry point:  python part_b.py  [--retune-gate]

Needs results/best_params.npy from part_a.py.  If results/gate_genes.npy is
missing (or --retune-gate is given) the coordination gate is GA-tuned first
(~15 min on 2 cores).

Compares on a 3x3 grid, 10 held-out seeds, 4 demand levels:
    Fixed (Webster)            - non-adaptive network
    Naive FNN-GA               - Part-A controller copied to every node
    Coordinated (hand gate)    - + shared fuzzy inputs Dg, Dr, hand-set gate
    Coordinated (GA gate)      - same, gate tuned by GA on network-wide delay
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semaphore import sim, fnn, network as Nw, coordinated as C

OUT = "results"
SCALES = [0.85, 1.0, 1.1, 1.2]
SEEDS = range(10)
NAMES = ["Fixed (Webster)", "Naive FNN-GA", "Coordinated (hand gate)", "Coordinated (GA gate)"]
COL = dict(zip(NAMES, ["#eb6834", "#6250d6", "#2a78d6", "#1baf7a"]))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "font.size": 10,
                     "axes.titleweight": "bold"})
KEYS = ["avg_queue_per_node", "avg_trip_delay", "p95_trip_delay", "worst_node_wait",
        "blocked_green_frac", "spill_seconds", "completed", "in_network"]


def make(name, base, gate):
    if name == "Fixed (Webster)":
        return [sim.FixedTimeController(sim.webster_plan(sim.demand_profile(7200))) for _ in range(9)]
    if name == "Naive FNN-GA":
        return [sim.AdaptiveController(fnn.FNNController(base), "naive") for _ in range(9)]
    if name == "Coordinated (hand gate)":
        return [C.CoordinatedController(base) for _ in range(9)]
    t, terms = C.decode(gate)
    return [C.CoordinatedController(base, t, terms) for _ in range(9)]


def job(a):
    name, sc, seed, base, gate = a
    r = Nw.simulate_network(make(name, base, gate), seed=seed, scale=sc)
    return name, sc, seed, {k: r[k] for k in KEYS}, r["node_avg_wait"], \
        (r["queue_trace"].sum(1) if seed == 0 else None)


def main(retune=False):
    t0 = time.time()
    base = np.load(f"{OUT}/best_params.npy")
    if retune or not os.path.exists(f"{OUT}/gate_genes.npy"):
        g, hist, _ = C.tune_gate(base)
        np.save(f"{OUT}/gate_genes.npy", g); np.save(f"{OUT}/gate_hist.npy", hist)
    gate = np.load(f"{OUT}/gate_genes.npy"); hist = np.load(f"{OUT}/gate_hist.npy")

    jobs = [(n, sc, s, base, gate) for n in NAMES for sc in SCALES for s in SEEDS]
    with Pool(2) as P:
        out = P.map(job, jobs)

    res, nodes, traces = {}, {}, {}
    for name, sc, seed, m, nw, tr in out:
        res.setdefault((name, sc), []).append(m)
        nodes.setdefault((name, sc), []).append(nw)
        if tr is not None:
            traces[(name, sc)] = tr
    table = []
    for sc in SCALES:
        for n in NAMES:
            R = res[(n, sc)]
            row = dict(scale=sc, controller=n)
            for k in KEYS:
                row[k] = float(np.mean([r[k] for r in R]))
            row["avg_trip_delay_sd"] = float(np.std([r["avg_trip_delay"] for r in R]))
            row["deadlocked_runs"] = int(sum(r["in_network"] > 2000 for r in R))
            row["median_trip_delay"] = float(np.median([r["avg_trip_delay"] for r in R]))
            table.append(row)
    print("\n%-6s %-25s %8s %9s %9s %9s %8s %8s %9s" % ("scale", "controller", "q/node", "trip avg",
                                                     "trip p95", "worst nd", "wasted", "stuck", "deadlock"))
    for r in table:
        print("%-6s %-25s %8.1f %9.1f %9.1f %9.1f %7.1f%% %8.0f" % (
            r["scale"], r["controller"], r["avg_queue_per_node"], r["avg_trip_delay"],
            r["p95_trip_delay"], r["worst_node_wait"], 100 * r["blocked_green_frac"], r["in_network"]) +
              "   %d/10" % r["deadlocked_runs"])

    # ---- plot 1: delay vs demand (avg and p95: two panels, shared scale type)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, lab in [(axs[0], "avg_trip_delay", "average trip delay (s)"),
                         (axs[1], "p95_trip_delay", "95th-percentile trip delay (s)"),
                         (axs[2], "blocked_green_frac", "green time wasted by spillback (%)")]:
        for n in NAMES:
            v = [r[key] * (100 if key == "blocked_green_frac" else 1) for r in table if r["controller"] == n]
            ax.plot(SCALES, v, color=COL[n], lw=2, marker="o", ms=6, label=n)
        ax.set_xlabel("demand scale (× Part-A demand)"); ax.set_title(lab); ax.set_xticks(SCALES)
        if key != "blocked_green_frac":
            ax.set_yscale("log")
    axs[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("3×3 grid, mean over 10 held-out seeds", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/B_delay_vs_demand.png", dpi=160); plt.close(fig)

    # ---- plot 2: bar chart at the two headline levels
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, sc in zip(axs, [1.0, 1.1]):
        rows = [r for r in table if r["scale"] == sc]
        x = np.arange(len(rows)); w = 0.38
        a = ax.bar(x - w / 2 - 0.01, [r["avg_trip_delay"] for r in rows], w, color=[COL[r["controller"]] for r in rows])
        b = ax.bar(x + w / 2 + 0.01, [r["p95_trip_delay"] for r in rows], w, color=[COL[r["controller"]] for r in rows],
                   alpha=0.45)
        for bars in (a, b):
            for bb in bars:
                ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height(), f"{bb.get_height():.0f}",
                        ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels([r["controller"].replace(" (", "\n(") for r in rows], fontsize=8.5)
        ax.set_title(f"demand ×{sc}: solid = average, light = 95th pct trip delay (s)", fontsize=9.5)
        ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/B_network_bars.png", dpi=160); plt.close(fig)

    # ---- plot 3: per-intersection average wait heatmaps at 1.1
    sc = 1.1
    mats = {n: np.mean(nodes[(n, sc)], 0).reshape(3, 3) for n in NAMES}
    vmax = max(m.max() for m in mats.values())
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, n in zip(axs, NAMES):
        im = ax.imshow(mats[n], cmap="Blues", vmin=0, vmax=vmax)
        for (r, c), v in np.ndenumerate(mats[n]):
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.6 * vmax else "#0b0b0b")
        ax.set_title(n, fontsize=9.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=axs, shrink=0.8, label="avg wait per stop (s)")
    fig.suptitle("Average wait at each intersection, demand ×1.1 (north at top)", fontsize=10)
    fig.savefig(f"{OUT}/B_node_heatmaps.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # ---- plot 4: network queue over time at 1.1, seed 0
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for n in NAMES:
        tr = traces[(n, 1.1)]
        sm = np.convolve(tr, np.ones(60) / 60, mode="valid")          # no zero-padding artefact at the edges
        ax.plot((np.arange(len(sm)) + 30) / 60, sm, color=COL[n], lw=2, label=n)
    ax.set_xlabel("time (min)"); ax.set_ylabel("vehicles queued in network")
    ax.set_title("Network-wide queue, demand ×1.1 (seed 0)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/B_queue_trace.png", dpi=160); plt.close(fig)

    # ---- plot 5: gate GA convergence
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(hist[:, 0], color="#1baf7a", lw=2, label="best"); ax.plot(hist[:, 1], color="#2a78d6", lw=2, label="population mean")
    ax.axhline(1, color="#52514e", ls="--", lw=1); ax.text(0, 1.0, "= naive network", va="bottom", color="#52514e", fontsize=9)
    ax.set_xlabel("generation"); ax.set_ylabel("delay ÷ naive delay")
    ax.set_title("Gate GA (network-level fitness)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/B_gate_ga.png", dpi=160); plt.close(fig)

    t, terms = C.decode(gate)
    json.dump(dict(table=table, gate_table=t.tolist(), gate_terms={k: list(map(float, v)) for k, v in terms.items()},
                   link=dict(length_m=Nw.LINK_LENGTH, travel_s=Nw.TRAVEL_TIME, storage=Nw.STORAGE, turn=Nw.TURN)),
              open(f"{OUT}/part_b_results.json", "w"), indent=2)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--retune-gate", action="store_true")
    main(ap.parse_args().retune_gate)
