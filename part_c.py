"""
Part C entry point:  python part_c.py [path/to/traffic.csv]

Needs results/best_params.npy (part_a.py) and results/gate_genes.npy (part_b.py).
Replaces synthetic Poisson rates with rates derived from the Kaggle
fedesoriano junction counts (mapping M1-M4 in semaphore/realdata.py) and
re-runs, UNCHANGED, the Part-A controllers and the Part-B networks.

Test days: a representative week (Mon 6 - Sun 12 March 2017) plus the two
biggest junction-3 spike days (Thu 23 Feb 2017, Thu 22 Jun 2017).
Every day is simulated separately, midnight to midnight, starting empty.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semaphore import sim, fuzzy as F, fnn, network as Nw, coordinated as C, realdata as RD

OUT = "results"
CSV = sys.argv[1] if len(sys.argv) > 1 else "data/raw/traffic.csv"
WEEK = [str(d.date()) for d in pd.date_range("2017-03-06", "2017-03-12")]
SPIKES = ["2017-02-23", "2017-06-22"]
DAYS = WEEK + SPIKES
JUNCTIONS = ["J1", "J2", "J3", "J4"]
T = 86400
COLJ = dict(zip(JUNCTIONS, ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "font.size": 10,
                     "axes.titleweight": "bold"})
_P = None


def P():
    global _P
    if _P is None:
        _P = RD.clean(CSV)
    return _P


def webster_design_hour(rates, max_cycle=120):
    """Fixed plan sized for the DESIGN HOUR (busiest hour of the representative
    week), as traffic engineers do, with the cycle capped at 120 s.
    rates: (T,4) per-second N,S,E,W rates over the week."""
    hourly = rates[: len(rates) // 3600 * 3600].reshape(-1, 3600, 4).mean(1)
    h = hourly.sum(1).argmax()
    y = np.array([hourly[h, 0], hourly[h, 2]]) / sim.SAT_FLOW
    Y, L = y.sum(), 2 * sim.INTERGREEN
    C = max_cycle if Y >= 0.95 else min(max_cycle, (1.5 * L + 5) / (1 - Y))
    g = (C - L) * y / Y
    return tuple(int(round(max(sim.G_MIN, gi))) for gi in g)


def seed_of(day, j=0):
    return int(pd.Timestamp(day).strftime("%Y%m%d")) % 100000 + 7 * j


# ----------------------------------------------------------------- Part A on real data
def single_ctrls(webster):
    best = np.load(f"{OUT}/best_params.npy")
    return {"Fixed 30/30": sim.FixedTimeController((30, 30)),
            "Fixed Webster": sim.FixedTimeController(webster),
            "Fuzzy (hand rules)": sim.AdaptiveController(F.infer, "Fuzzy"),
            "FNN-GA (tuned)": sim.AdaptiveController(fnn.FNNController(best), "FNN-GA")}


def job_single(a):
    j, day, webster = a
    rates = RD.single_rates(P(), day, j)
    arr = sim.poisson_arrivals(rates, seed_of(day, JUNCTIONS.index(j)))
    out = []
    for name, c in single_ctrls(webster).items():
        r = sim.simulate(c, arr, record_decisions=(name == "FNN-GA (tuned)"))
        hourly = r["queue_trace"].reshape(24, 3600).mean(1)
        out.append(dict(junction=j, day=day, controller=name, avg_queue=r["avg_queue"],
                        avg_wait=r["avg_wait"], p95_wait=r["p95_wait"], served=r["served"],
                        hourly_queue=hourly.tolist(),
                        decisions=[(d["qg"], d["qr"], d["av"]) for d in r.get("decisions", [])]))
    return out


# ----------------------------------------------------------------- Part B on real data
def job_net(a):
    name, day, webster = a
    p, grid = P(), Nw.Grid()
    ent = grid.boundary_approaches()
    rates = RD.network_entry_rates(p, day, grid, ent)
    base = np.load(f"{OUT}/best_params.npy")
    gate = np.load(f"{OUT}/gate_genes.npy")
    if name == "Fixed Webster":
        ctrls = [sim.FixedTimeController(webster) for _ in range(9)]
    elif name == "Naive FNN-GA":
        ctrls = [sim.AdaptiveController(fnn.FNNController(base), "n") for _ in range(9)]
    elif name == "Coordinated (hand gate)":
        ctrls = [C.CoordinatedController(base) for _ in range(9)]
    else:
        t, terms = C.decode(gate)
        ctrls = [C.CoordinatedController(base, t, terms) for _ in range(9)]
    r = Nw.simulate_network(ctrls, T=T, seed=seed_of(day), grid=grid, entry_rates=rates)
    return dict(controller=name, day=day,
                **{k: r[k] for k in ["avg_queue_per_node", "avg_trip_delay", "p95_trip_delay",
                                     "worst_node_wait", "blocked_green_frac", "completed", "in_network"]},
                gridlock=bool(r["in_network"] > 2000),
                hourly_queue=r["queue_trace"].sum(1).reshape(24, 3600).mean(1).tolist())


def main():
    t0 = time.time()
    os.makedirs("data", exist_ok=True)
    # ------------------------------------------------ C1: clean + profile
    raw = RD.load_raw(CSV)
    prof = RD.profile(raw)
    prof.to_csv(f"{OUT}/C_profile.csv", index=False)
    p = P()
    p.to_csv("data/traffic_2017_clean.csv")
    print(prof.to_string(index=False))
    print("common period:", p.index.min(), "->", p.index.max(), len(p), "hours")
    wk = p.resample("W-SUN").sum().sum(axis=1)
    print("chosen week total", int(p.loc["2017-03-06":"2017-03-12"].values.sum()),
          " median weekly total", int(wk.median()))

    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    day = p.loc["2017-03-08"]
    for j in JUNCTIONS:
        axs[0].plot(range(24), day[j].values, color=COLJ[j], lw=2, marker="o", ms=4, label=j)
    axs[0].set_xticks(range(0, 24, 3)); axs[0].set_xlabel("hour of day")
    axs[0].set_ylabel("vehicles per hour (raw count)")
    axs[0].set_title("Representative day: Wed 8 Mar 2017"); axs[0].legend(frameon=False, ncol=4)
    # demand shape after mapping vs the synthetic Part-A profile (N approach)
    syn = sim.demand_profile(7200)[:, 0]
    real = RD.single_rates(p, "2017-03-08", "J1")[:, 0]
    axs[1].plot(np.linspace(0, 24, len(real)), real, color="#2a78d6", lw=2, label="J1 real, mapped (24 h)")
    axs[1].plot(np.linspace(0, 24, len(syn)), syn, color="#eb6834", lw=2, ls="--",
                label="Part A synthetic (2 h, stretched)")
    axs[1].set_xlabel("time (h)  [synthetic run stretched to 24 h for shape]")
    axs[1].set_ylabel("N-approach arrival rate (veh/s)")
    axs[1].set_title("After mapping: real demand is much flatter"); axs[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/C_raw_day.png", dpi=160); plt.close(fig)

    # ------------------------------------------------ C3a: single intersection
    weeks = {j: webster_design_hour(np.concatenate([RD.single_rates(p, d, j) for d in WEEK])) for j in JUNCTIONS}
    print("Webster design-hour plans:", weeks)
    with Pool(2) as Pl:
        single = [r for out in Pl.map(job_single, [(j, d, weeks[j]) for j in JUNCTIONS for d in DAYS]) for r in out]
    S = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hourly_queue", "decisions")} for r in single])
    S.to_csv(f"{OUT}/C_single_all.csv", index=False)
    wk_tab = (S[S.day.isin(WEEK)].groupby(["junction", "controller"])[["avg_queue", "avg_wait", "p95_wait"]]
              .mean().round(1))
    print("\nSINGLE INTERSECTION, representative week (mean of 7 days)\n", wk_tab)
    sp_tab = S[S.day.isin(SPIKES) & (S.junction == "J3")].set_index(["day", "controller"])[
        ["avg_queue", "avg_wait", "p95_wait"]].round(1)
    print("\nJ3 spike days\n", sp_tab)

    # ------------------------------------------------ C3b: network
    ent = Nw.Grid().boundary_approaches()
    wk_rates = np.concatenate([RD.network_entry_rates(p, d, Nw.Grid(), ent) for d in WEEK])
    ns = [k for k, (_, a) in enumerate(ent) if a in (0, 1)]; ew = [k for k, (_, a) in enumerate(ent) if a in (2, 3)]
    # common fixed cycle sized for the CRITICAL entry of each direction (busiest
    # entry in its own busiest hour), as for a coordinated fixed-time network
    hr = wk_rates[: len(wk_rates) // 3600 * 3600].reshape(-1, 3600, wk_rates.shape[1]).mean(1)
    crit = np.array([hr[:, ns].max(), hr[:, ns].max(), hr[:, ew].max(), hr[:, ew].max()])
    net_web = webster_design_hour(np.tile(crit, (3600, 1)))
    print("network Webster plan", net_web)
    names = ["Fixed Webster", "Naive FNN-GA", "Coordinated (hand gate)", "Coordinated (GA gate)"]
    with Pool(2) as Pl:
        net = Pl.map(job_net, [(n, d, net_web) for n in names for d in DAYS])
    N = pd.DataFrame([{k: v for k, v in r.items() if k != "hourly_queue"} for r in net])
    N.to_csv(f"{OUT}/C_network_all.csv", index=False)
    nwk = N[N.day.isin(WEEK)].groupby("controller").agg(
        avg_trip_delay=("avg_trip_delay", "mean"), p95_trip_delay=("p95_trip_delay", "mean"),
        avg_queue_per_node=("avg_queue_per_node", "mean"), worst_node_wait=("worst_node_wait", "mean"),
        wasted_green=("blocked_green_frac", "mean"), gridlock_days=("gridlock", "sum")).reindex(names).round(3)
    print("\nNETWORK, representative week (mean of 7 days)\n", nwk)
    nsp = N[N.day.isin(SPIKES)].set_index(["day", "controller"])[
        ["avg_trip_delay", "p95_trip_delay", "blocked_green_frac", "gridlock"]].round(3)
    print("\nNETWORK spike days\n", nsp)

    # ------------------------------------------------ C4: what changed
    # (a) inputs seen by the FNN-GA controller: synthetic Part A vs real
    best = np.load(f"{OUT}/best_params.npy")
    syn_dec = []
    rates = sim.demand_profile(7200)
    for s in range(10):
        r = sim.simulate(sim.AdaptiveController(fnn.FNNController(best), "x"),
                         sim.poisson_arrivals(rates, s), record_decisions=True)
        syn_dec += [(d["qg"], d["qr"], d["av"]) for d in r["decisions"]]
    real_dec = [d for r in single if r["controller"] == "FNN-GA (tuned)" and r["day"] in WEEK for d in r["decisions"]]
    spike_dec = [d for r in single if r["controller"] == "FNN-GA (tuned)" and r["day"] in SPIKES
                 and r["junction"] == "J3" for d in r["decisions"]]
    syn_dec, real_dec, spike_dec = map(np.array, (syn_dec, real_dec, spike_dec))

    def firing_share(D):
        fr = np.array([F.infer(*x, return_firing=True)[1] for x in D])
        return fr.mean(0), (fr > 0.05).mean(0)

    fs_syn, on_syn = firing_share(syn_dec)
    fs_real, on_real = firing_share(real_dec)
    fs_sp, on_sp = firing_share(spike_dec)
    labels = [f"{g}/{r}/{a}" for g, r, a, _ in F.RULES]
    rules_tab = pd.DataFrame(dict(rule=labels, consequent=[d for *_, d in F.RULES],
                                  active_syn=on_syn.round(3), active_real=on_real.round(3),
                                  active_spike=on_sp.round(3)))
    rules_tab.to_csv(f"{OUT}/C_rule_firing.csv", index=False)
    never_syn = rules_tab[(rules_tab.active_syn == 0) & ((rules_tab.active_real > 0) | (rules_tab.active_spike > 0))]
    print("\nRules never active (>0.05) under synthetic traffic but active under real traffic:\n",
          never_syn.to_string(index=False))
    sat = lambda D: dict(n=len(D), qg_ge90=float((D[:, 0] >= 90).mean()), qr_ge90=float((D[:, 1] >= 90).mean()),
                         av_ge8=float((D[:, 2] >= 8).mean()), qg_p95=float(np.percentile(D[:, 0], 95)),
                         qr_p95=float(np.percentile(D[:, 1], 95)), qr_max=int(D[:, 1].max()),
                         av_mean=float(D[:, 2].mean()), qg_mean=float(D[:, 0].mean()), qr_mean=float(D[:, 1].mean()))
    ranges = {"synthetic": sat(syn_dec), "real week": sat(real_dec), "J3 spike days": sat(spike_dec)}
    print("\nInput ranges at decisions:", json.dumps(ranges, indent=1))

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, k, lab, bins in [(axs[0], 0, "qg (green queue, veh)", np.arange(0, 125, 5)),
                             (axs[1], 1, "qr (red queue, veh)", np.arange(0, 125, 5)),
                             (axs[2], 2, "AV (arrivals on green, 10 s)", np.arange(0, 14) - 0.5)]:
        for D, c, nm in [(syn_dec, "#eb6834", "synthetic"), (real_dec, "#2a78d6", "real week"),
                         (spike_dec, "#6250d6", "J3 spike days")]:
            ax.hist(np.clip(D[:, k], bins[0], bins[-1] - 0.01), bins=bins, density=True, histtype="step",
                    lw=2, color=c, label=nm)
        if k < 2:
            ax.axvline(90, color="#52514e", ls="--", lw=1); ax.text(91, ax.get_ylim()[1] * 0.9, "MF universe ends", fontsize=8)
        else:
            ax.axvline(8, color="#52514e", ls="--", lw=1)
        ax.set_xlabel(lab); ax.set_title(lab.split(" ")[0])
    axs[0].set_ylabel("share of decisions"); axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Fuzzy inputs seen by the FNN-GA controller at its decisions", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/C_input_ranges.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 3.8))
    x = np.arange(48); w = 0.28
    ax.bar(x - w, on_syn * 100, w, color="#eb6834", label="synthetic (Part A)")
    ax.bar(x, on_real * 100, w, color="#2a78d6", label="real, representative week")
    ax.bar(x + w, on_sp * 100, w, color="#6250d6", label="real, J3 spike days")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("% of decisions where rule fires > 0.05"); ax.legend(frameon=False)
    ax.set_title("Which hand-made rules fire (rule = qg / qr / AV term)")
    fig.tight_layout(); fig.savefig(f"{OUT}/C_rule_firing.png", dpi=160); plt.close(fig)

    # (b) results plots
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    ctrl_cols = {"Fixed 30/30": "#2a78d6", "Fixed Webster": "#eb6834", "Fuzzy (hand rules)": "#1baf7a",
                 "FNN-GA (tuned)": "#6250d6"}
    W = S[S.day.isin(WEEK)].groupby(["junction", "controller"]).avg_wait.mean().unstack()
    xs = np.arange(4); bw = 0.2
    for k, cname in enumerate(ctrl_cols):
        axs[0].bar(xs + (k - 1.5) * bw, W.loc[JUNCTIONS, cname], bw, color=ctrl_cols[cname], label=cname)
    axs[0].set_xticks(xs); axs[0].set_xticklabels(JUNCTIONS); axs[0].set_ylabel("average wait (s)")
    axs[0].set_title("Single intersection, real week (mean of 7 days)"); axs[0].legend(frameon=False, fontsize=8)
    axs[0].grid(axis="x", visible=False)
    for cname in ["Fixed Webster", "FNN-GA (tuned)"]:
        hq = np.mean([r["hourly_queue"] for r in single if r["controller"] == cname and r["junction"] == "J1"
                      and r["day"] in WEEK], axis=0)
        axs[1].plot(range(24), hq, color=ctrl_cols[cname], lw=2, marker="o", ms=4, label=cname)
    axs[1].set_xticks(range(0, 24, 3)); axs[1].set_xlabel("hour of day"); axs[1].set_ylabel("average total queue (veh)")
    axs[1].set_title("J1 queue by hour, real week"); axs[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/C_single_results.png", dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    ncol = {"Fixed Webster": "#eb6834", "Naive FNN-GA": "#6250d6", "Coordinated (hand gate)": "#2a78d6",
            "Coordinated (GA gate)": "#1baf7a"}
    for k, (key, lab) in enumerate([("avg_trip_delay", "average trip delay (s)"),
                                    ("p95_trip_delay", "95th-percentile trip delay (s)")]):
        vals = [N[(N.controller == n) & N.day.isin(WEEK)][key].mean() for n in names]
        bars = axs[k].bar(range(4), vals, color=[ncol[n] for n in names], width=0.6)
        for b, v in zip(bars, vals):
            axs[k].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
        axs[k].set_xticks(range(4)); axs[k].set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8.5)
        axs[k].set_yscale("log"); axs[k].set_ylabel("seconds (log scale)")
        axs[k].set_title(lab + ", real week"); axs[k].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/C_network_results.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for n in names:
        hq = [r["hourly_queue"] for r in net if r["controller"] == n and r["day"] == "2017-02-23"][0]
        ax.plot(range(24), hq, color=ncol[n], lw=2, marker="o", ms=4, label=n)
    ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("hour of day"); ax.set_ylabel("vehicles queued in network")
    ax.set_title("Network on Thu 23 Feb 2017: J1 and J3 above 1.2x their p95 from 14:00, J3 at 5x at 20:00")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/C_network_spike_day.png", dpi=160); plt.close(fig)

    json.dump(dict(days=DAYS, week=WEEK, spikes=SPIKES, webster_single=weeks, webster_network=net_web,
                   single_week=wk_tab.reset_index().to_dict("records"),
                   single_spike_J3=sp_tab.reset_index().to_dict("records"),
                   network_week=nwk.reset_index().to_dict("records"),
                   network_spikes=nsp.reset_index().to_dict("records"),
                   input_ranges=ranges, rules_new_in_real=never_syn.to_dict("records"),
                   scale_factors=RD.scale_factors(p).to_dict()),
              open(f"{OUT}/part_c_results.json", "w"), indent=2, default=float)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
