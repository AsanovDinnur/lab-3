"""
Part A entry point:  python part_a.py  [--quick]

 1. build GA training set with the look-ahead oracle      (oracle.py)
 2. tune the FNN with the GA at the source's parameters   (ga.py)
 3. sweep population size and mutation rate
 4. compare controllers on the SAME synthetic traffic (10 held-out seeds)
 5. write tables + plots to results/
"""
import argparse, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semaphore import sim, fuzzy as F, fnn, ga, oracle

OUT = "results"
EVAL_SEEDS = range(10)          # never used for training (training uses 100-102)
T = 7200                        # 2 h per run
# fixed colour per controller (categorical palette, fixed order)
COL = {"Fixed 30/30": "#2a78d6", "Fixed Webster": "#eb6834", "Fuzzy (hand rules)": "#1baf7a",
       "FNN (init)": "#eda100", "FNN-GA (tuned)": "#6250d6"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6,
                     "font.size": 10, "axes.titleweight": "bold"})


def evaluate(ctrls, rates):
    rows, traces = [], {}
    for name, c in ctrls.items():
        R = [sim.simulate(c, sim.poisson_arrivals(rates, s)) for s in EVAL_SEEDS]
        rows.append(dict(controller=name,
                         avg_queue=np.mean([r["avg_queue"] for r in R]),
                         avg_queue_sd=np.std([r["avg_queue"] for r in R]),
                         avg_wait=np.mean([r["avg_wait"] for r in R]),
                         avg_wait_sd=np.std([r["avg_wait"] for r in R]),
                         p95_wait=np.mean([r["p95_wait"] for r in R]),
                         throughput=np.mean([r["served"] for r in R])))
        traces[name] = R[0]["queue_trace"]
    return rows, traces


def main(quick=False):
    t0 = time.time()
    max_gen = 60 if quick else 300
    # ---------------------------------------------------------------- 1. data
    X, y, _ = oracle.build_dataset()
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(y)); ntr = int(0.75 * len(y))
    tr, te = idx[:ntr], idx[ntr:]
    print(f"[data] {len(y)} oracle samples ({len(tr)} train / {len(te)} test)")

    rmse = lambda p, ii: float(np.sqrt(ga.error(p[None], X[ii], y[ii])[0]) * F.DT_MAX)
    fz = np.array([F.infer(*x) for x in X[te]])
    print(f"[data] hand fuzzy controller vs oracle, test RMSE = {np.sqrt(((fz-y[te])**2).mean()):.2f} s")

    # ---------------------------------------------------------------- 2. GA
    best, hist = ga.run_ga(X[tr], y[tr], pop_size=220, pc=0.5, pm=0.01,
                           eps=0.01, max_gen=max_gen, verbose=True)
    np.save(f"{OUT}/best_params.npy", best)
    ga_summary = dict(generations=int(hist["generations"]), converged=hist["converged"],
                      final_1_minus_f=float(1 - hist["best_f"][-1]),
                      rmse_train_init=rmse(fnn.initial_params(), tr), rmse_test_init=rmse(fnn.initial_params(), te),
                      rmse_train_ga=rmse(best, tr), rmse_test_ga=rmse(best, te))
    print("[GA]", ga_summary)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(1 - hist["best_f"], color="#6250d6", lw=2, label="best individual")
    ax.plot(1 - hist["mean_f"], color="#2a78d6", lw=2, label="population mean")
    ax.axhline(0.01, color="#52514e", ls="--", lw=1)
    ax.text(len(hist["best_f"]) * 0.98, 0.0105, "stop threshold ε = 0.01", ha="right",
            va="bottom", color="#52514e", fontsize=9)
    ax.set_yscale("log"); ax.set_xlabel("generation"); ax.set_ylabel("1 − f  (log)")
    ax.set_title("GA convergence (pop 220, pc 0.5, pm 0.01)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/A_ga_convergence.png", dpi=160); plt.close(fig)

    # ---------------------------------------------------------------- 3. sweep
    sweep = []
    sweep_gen = 40 if quick else 150
    for pop, pm in [(50, .01), (100, .01), (220, .01), (400, .01),
                    (220, .001), (220, .05), (220, .1)]:
        for seed in (0, 1):
            ts = time.time()
            p, h = ga.run_ga(X[tr], y[tr], pop_size=pop, pm=pm, max_gen=sweep_gen, seed=seed)
            sweep.append(dict(pop=pop, pm=pm, seed=seed, final_1_minus_f=float(1 - h["best_f"][-1]),
                              rmse_test=rmse(p, te), seconds=time.time() - ts,
                              curve=(1 - h["best_f"]).tolist()))
            print(f"[sweep] pop={pop:3d} pm={pm:<5} seed={seed}  1-f={sweep[-1]['final_1_minus_f']:.4f}"
                  f"  test RMSE={sweep[-1]['rmse_test']:.2f}s  {sweep[-1]['seconds']:.0f}s")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, vals, title in [(axs[0], "pop", [50, 100, 220, 400], "population size (pm = 0.01)"),
                                 (axs[1], "pm", [0.001, 0.01, 0.05, 0.1], "mutation rate (pop = 220)")]:
        cols = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
        for v, c in zip(vals, cols):
            runs = [s for s in sweep if s[key] == v and (s["pm"] == .01 if key == "pop" else s["pop"] == 220)]
            ax.plot(np.mean([r["curve"] for r in runs], 0), color=c, lw=2, label=f"{key} = {v}")
        ax.set_yscale("log"); ax.set_xlabel("generation"); ax.set_title(title); ax.legend(frameon=False)
    axs[0].set_ylabel("best 1 − f  (mean of 2 seeds)")
    fig.tight_layout(); fig.savefig(f"{OUT}/A_ga_sweep.png", dpi=160); plt.close(fig)

    # ---------------------------------------------------------------- 4. compare
    rates = sim.demand_profile(T)
    ctrls = {"Fixed 30/30": sim.FixedTimeController((30, 30)),
             "Fixed Webster": sim.FixedTimeController(sim.webster_plan(rates)),
             "Fuzzy (hand rules)": sim.AdaptiveController(F.infer, "Fuzzy"),
             "FNN (init)": sim.AdaptiveController(fnn.FNNController(), "FNN init"),
             "FNN-GA (tuned)": sim.AdaptiveController(fnn.FNNController(best), "FNN-GA")}
    rows, traces = evaluate(ctrls, rates)
    print("\n%-20s %10s %10s %10s %10s" % ("controller", "avg queue", "avg wait", "p95 wait", "served"))
    for r in rows:
        print("%-20s %10.1f %10.1f %10.1f %10.0f" % (r["controller"], r["avg_queue"], r["avg_wait"],
                                                      r["p95_wait"], r["throughput"]))

    # bar chart: two separate panels (different measures -> never one dual axis)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    names = [r["controller"] for r in rows]
    for ax, key, lab in [(axs[0], "avg_queue", "average total queue (veh)"),
                         (axs[1], "avg_wait", "average wait per vehicle (s)")]:
        vals = [r[key] for r in rows]; sds = [r[key + "_sd"] for r in rows]
        bars = ax.bar(range(len(rows)), vals, yerr=sds, color=[COL[n] for n in names],
                      width=0.65, error_kw=dict(ecolor="#52514e", lw=1, capsize=3))
        for b, v, sd in zip(bars, vals, sds):
            ax.text(b.get_x() + b.get_width() / 2, v + sd + max(vals) * 0.02, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=9, color="#0b0b0b")
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8.5)
        ax.set_title(lab); ax.grid(axis="x", visible=False)
    fig.suptitle("Single intersection, synthetic Poisson traffic, mean ± sd over 10 seeds", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/A_baseline_bars.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for n in ["Fixed Webster", "Fuzzy (hand rules)", "FNN-GA (tuned)"]:
        tr_ = traces[n]; sm = np.convolve(tr_, np.ones(60) / 60, mode="same")
        ax.plot(np.arange(T) / 60, sm, color=COL[n], lw=2, label=n)
    ax.set_xlabel("time (min)"); ax.set_ylabel("total queue, 1-min mean (veh)")
    ax.set_title("Queue over a 2-hour run with a rush-hour peak (seed 0)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/A_queue_trace.png", dpi=160); plt.close(fig)

    # membership functions before / after GA
    a0, b0, _ = fnn.unpack(fnn.initial_params()); a1, b1, _ = fnn.unpack(best)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0))
    groups = [("qg", F.Q_MAX), ("qr", F.Q_MAX), ("av", F.AV_MAX)]
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
    for ax, (var, umax) in zip(axs, groups):
        xs = np.linspace(0, 1, 300)
        k = 0
        for i, (v, term) in enumerate(fnn.MF_NODES):
            if v != var: continue
            ax.plot(xs * umax, np.exp(-((xs - a0[0, i]) / b0[0, i]) ** 2), color=pal[k], lw=1.2, ls="--")
            ax.plot(xs * umax, np.exp(-((xs - a1[0, i]) / b1[0, i]) ** 2), color=pal[k], lw=2, label=term)
            k += 1
        ax.set_title(f"{var}: dashed = initial, solid = GA"); ax.legend(frameon=False, fontsize=8)
        ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(f"{OUT}/A_membership_before_after.png", dpi=160); plt.close(fig)

    json.dump(dict(ga=ga_summary, comparison=rows,
                   sweep=[{k: v for k, v in s.items() if k != "curve"} for s in sweep],
                   webster_plan=sim.webster_plan(rates), n_samples=len(y)),
              open(f"{OUT}/part_a_results.json", "w"), indent=2, default=float)
    print(f"\ndone in {time.time()-t0:.0f}s -> {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
