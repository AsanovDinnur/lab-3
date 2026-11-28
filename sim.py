"""
Part A.3 - Isolated-intersection simulator (1-second time step).

Geometry (as in the source, slide 15): 4 legs, straight movements only,
two signal phases:
    phase 0 : North + South approaches green
    phase 1 : East  + West  approaches green
Each approach is a point ("vertical") queue: arriving vehicles join the
queue immediately; during green the queue discharges at the saturation
flow SAT_FLOW veh/s.  Between greens there is an INTERGREEN of
yellow + all-red during which nobody moves.

Arrivals are Poisson with a time-varying rate per approach.  Arrivals are
pre-generated from a seed so every controller sees EXACTLY the same traffic.

Controller timing (source, slide 16):
    every green lasts at least G_MIN = 10 s;
    at the end of G_MIN the controller is asked for an extension dt;
    the green is extended once by dt (0 <= dt <= E_MAX = 30 s), then ends.
AV = vehicles that arrived on the green approaches during the last
SAMPLE = 10 s (what a detector upstream of the stop line would count).
"""
from collections import deque
import numpy as np

G_MIN = 10          # s
E_MAX = 30          # s
SAMPLE = 10         # s, detector counting window for AV
INTERGREEN = 4      # s, 3 s yellow + 1 s all-red, no discharge
SAT_FLOW = 1.0      # veh/s per approach (~2 lanes x 1800 veh/h)
APPROACHES = ["N", "S", "E", "W"]
PHASE_APPROACHES = {0: [0, 1], 1: [2, 3]}


# ----------------------------------------------------------------------------
# Synthetic demand
# ----------------------------------------------------------------------------
def demand_profile(T, base_ns=0.36, base_ew=0.24, peak=1.5):
    """Arrival rate (veh/s) per approach for every second, shape (T,4).
    A smooth 'rush hour' bump in the middle of the horizon, and the
    dominant direction swaps from N-S to E-W across the horizon, so a
    fixed plan tuned for the average is wrong most of the time."""
    t = np.arange(T) / T
    bump = 1 + (peak - 1) * np.exp(-((t - 0.5) / 0.18) ** 2)
    swap = 0.5 * (1 + np.tanh((t - 0.6) / 0.08))          # 0 -> 1 around 60 %
    ns = (base_ns * (1 - swap) + base_ew * swap) * bump
    ew = (base_ew * (1 - swap) + base_ns * swap) * bump
    return np.stack([ns, ns, ew, ew], axis=1)


def poisson_arrivals(rates, seed):
    rng = np.random.default_rng(seed)
    return rng.poisson(rates)                               # (T,4) integers


# ----------------------------------------------------------------------------
# Controllers
# ----------------------------------------------------------------------------
class FixedTimeController:
    """Non-adaptive: each phase gets a pre-set green, no extensions."""
    adaptive = False

    def __init__(self, green=(30, 30)):
        self.green = green

    def __repr__(self):
        return "Fixed(%d/%d s)" % self.green


def webster_plan(rates, sat=SAT_FLOW, lost_per_phase=INTERGREEN):
    """Classic Webster optimal cycle for the AVERAGE demand -> (gNS, gEW)."""
    y = np.array([rates[:, 0].mean(), rates[:, 2].mean()]) / sat
    Y = y.sum()
    L = 2 * lost_per_phase
    C = (1.5 * L + 5) / (1 - Y)
    g = (C - L) * y / Y
    return tuple(int(round(max(G_MIN, gi))) for gi in g)


class AdaptiveController:
    """Wraps any f(qg, qr, av) -> dt (fuzzy.infer or an FNNController)."""
    adaptive = True

    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __call__(self, qg, qr, av):
        return self.fn(qg, qr, av)

    def __repr__(self):
        return self.name


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
def simulate(controller, arrivals, record_decisions=False):
    T = arrivals.shape[0]
    queues = [deque() for _ in range(4)]       # arrival time of every waiting car
    carry = np.zeros(4)                        # fractional discharge capacity
    waits, queue_trace, phase_trace = [], np.zeros(T), np.zeros(T, int)
    decisions = []

    phase, mode, t_mode = 0, "green", 0        # mode: green | inter
    green_len = (controller.green[0] if not controller.adaptive else G_MIN)
    ext_used = 0
    next_decision = G_MIN if controller.adaptive else None

    for t in range(T):
        # 1. arrivals
        for k in range(4):
            for _ in range(arrivals[t, k]):
                queues[k].append(t)
        # 2. discharge on green approaches
        if mode == "green":
            for k in PHASE_APPROACHES[phase]:
                carry[k] += SAT_FLOW
                while carry[k] >= 1 and queues[k]:
                    waits.append(t - queues[k].popleft())
                    carry[k] -= 1
                if not queues[k]:
                    carry[k] = 0                # unused green is lost
        queue_trace[t] = sum(len(q) for q in queues)
        phase_trace[t] = phase if mode == "green" else -1
        t_mode += 1

        # 3. signal logic
        if mode == "green":
            if controller.adaptive and t_mode == next_decision:
                g_app, r_app = PHASE_APPROACHES[phase], PHASE_APPROACHES[1 - phase]
                qg = sum(len(queues[k]) for k in g_app)
                qr = sum(len(queues[k]) for k in r_app)
                lo = max(0, t - SAMPLE + 1)
                av = int(arrivals[lo:t + 1, g_app].sum())
                dt = controller(qg, qr, av)
                dt = min(dt, E_MAX - ext_used)
                if record_decisions:
                    decisions.append(dict(t=t, phase=phase, qg=qg, qr=qr, av=av,
                                          q=[len(qq) for qq in queues],
                                          dt=dt, first=(ext_used == 0)))
                # ONE decision per green: green = g_min + dt (dt rounded to 1 s).
                # (An earlier version re-asked the controller after each
                # extension; because centroid defuzzification never returns
                # less than ~2.7 s, that chained extensions up to E_MAX every
                # time and turned every adaptive controller into a fixed plan.)
                step = int(round(dt))
                ext_used += step
                green_len = t_mode + step
                next_decision = None
            if t_mode >= green_len:
                mode, t_mode = "inter", 0
        else:  # intergreen
            if t_mode >= INTERGREEN:
                phase, mode, t_mode = 1 - phase, "green", 0
                ext_used = 0
                if controller.adaptive:
                    green_len, next_decision = G_MIN, G_MIN
                else:
                    green_len = controller.green[phase]

    # vehicles still waiting at the end: count their wait so far (censored)
    leftover = [T - a for q in queues for a in q]
    all_waits = np.array(waits + leftover, float)
    res = dict(
        avg_queue=float(queue_trace.mean()),
        avg_wait=float(all_waits.mean()) if len(all_waits) else 0.0,
        p95_wait=float(np.percentile(all_waits, 95)) if len(all_waits) else 0.0,
        served=len(waits), arrived=int(arrivals.sum()), left_in_queue=len(leftover),
        queue_trace=queue_trace, phase_trace=phase_trace,
    )
    if record_decisions:
        res["decisions"] = decisions
    return res
