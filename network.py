"""
Part B.1 - Grid network simulator (R x C intersections, default 3 x 3).

Every intersection is the Part-A intersection (4 approaches, 2 phases,
g_min = 10 s, one extension decision, e_max = 30 s, 4 s intergreen), but the
approaches are now connected by SHARED ROAD SEGMENTS (links):

  * a vehicle that leaves intersection (r,c) heading south enters the link
    (r,c) -> (r+1,c), drives it in TRAVEL_TIME seconds (free flow) and then
    joins the NORTH approach queue of (r+1,c).  So one node's discharge is
    the next node's arrival stream.
  * every link has finite STORAGE (vehicles driving on it + vehicles queued
    at its downstream stop line).  If the link a vehicle wants to enter is
    full, it cannot leave: the whole approach is blocked (head-of-line
    blocking, single shared lane).  This is SPILLBACK.
  * when a vehicle joins a queue it already picks its next movement:
    straight / right / left with probabilities TURN = (0.8, 0.1, 0.1).
  * vehicles enter at the 12 boundary approaches (Poisson, same time-varying
    demand profile as Part A) and leave when they cross the outer edge.

Coordinates: r grows southwards, c grows eastwards.
Approach index (where the vehicle COMES FROM): 0=N, 1=S, 2=E, 3=W,
so phase 0 (N+S green) and phase 1 (E+W green) are the same as in sim.py.
"""
from collections import deque
import numpy as np
from . import sim

LINK_LENGTH = 200.0          # m, a typical urban block
FREE_SPEED = 12.5            # m/s (45 km/h)
TRAVEL_TIME = int(round(LINK_LENGTH / FREE_SPEED))   # 16 s
VEH_SPACE = 7.5              # m of road per queued vehicle
LANES = 2
STORAGE = int(LINK_LENGTH / VEH_SPACE * LANES)       # 53 vehicles per link
TURN = (0.8, 0.1, 0.1)       # straight, right, left

# heading (dr, dc) of a vehicle that came from approach a
HEADING = {0: (1, 0), 1: (-1, 0), 2: (0, -1), 3: (0, 1)}
# approach index at the next node given the heading you arrive with
APPROACH_OF_HEADING = {(1, 0): 0, (-1, 0): 1, (0, -1): 2, (0, 1): 3}


def turn(h, move):
    dr, dc = h
    if move == 0:
        return h
    if move == 1:                # right
        return (dc, -dr)
    return (-dc, dr)             # left


class Grid:
    def __init__(self, R=3, C=3):
        self.R, self.C = R, C
        self.nodes = [(r, c) for r in range(R) for c in range(C)]
        self.idx = {n: i for i, n in enumerate(self.nodes)}

    def downstream(self, node, heading):
        """Index of the node reached by leaving `node` with `heading`, or None (exit)."""
        r, c = node
        nr, nc = r + heading[0], c + heading[1]
        if 0 <= nr < self.R and 0 <= nc < self.C:
            return self.idx[(nr, nc)]
        return None

    def boundary_approaches(self):
        """(node_index, approach) pairs that receive external demand."""
        out = []
        for i, (r, c) in enumerate(self.nodes):
            if r == 0: out.append((i, 0))
            if r == self.R - 1: out.append((i, 1))
            if c == self.C - 1: out.append((i, 2))
            if c == 0: out.append((i, 3))
        return out


def boundary_arrivals(grid, T, seed, scale=1.0, **demand_kw):
    """Pre-generated external arrivals, shape (T, n_entries).  N/S entries use
    the Part-A 'N-S' rate, E/W entries the 'E-W' rate."""
    rates = sim.demand_profile(T, **demand_kw) * scale       # (T,4) per approach type
    ent = grid.boundary_approaches()
    lam = np.stack([rates[:, a] for _, a in ent], axis=1)
    return ent, np.random.default_rng(seed).poisson(lam)


def simulate_network(controllers, T=7200, seed=0, grid=None, scale=1.0,
                     turn_probs=TURN, record=False, entry_rates=None):
    """controllers: list (one per node) of sim.FixedTimeController /
    sim.AdaptiveController / any object with .adaptive and __call__.
    Coordinated controllers set .uses_context = True and receive an extra
    dict argument with neighbour information.
    entry_rates (Part C): optional (T, n_entries) arrival rates in veh/s for the
    boundary entries, in grid.boundary_approaches() order; replaces the
    synthetic demand profile."""
    grid = grid or Grid()
    N = len(grid.nodes)
    rng = np.random.default_rng(seed + 10_000)
    if entry_rates is None:
        ent, ext_arr = boundary_arrivals(grid, T, seed, scale)
    else:   # Part C: real-data rates, shape (T, n_entries), same entry order
        ent = grid.boundary_approaches()
        ext_arr = np.random.default_rng(seed).poisson(np.asarray(entry_rates)[:T] * scale)

    # queue[i][a] holds [veh_id, join_time, next_heading]
    queue = [[deque() for _ in range(4)] for _ in range(N)]
    # link[(i, heading)] = deque of (arrive_time, veh_id, dest_node) in transit
    transit = {}
    occ = {}            # (dest_node, approach) -> vehicles on link + queued there
    for i, node in enumerate(grid.nodes):
        for h in HEADING.values():
            if grid.downstream(node, h) is not None:
                transit[(i, h)] = deque()
    veh_entry, veh_wait = {}, {}
    trip_delays, node_waits = [], [[] for _ in range(N)]
    next_id = 0
    recent_arr = np.zeros((N, 4, sim.SAMPLE), int)   # rolling 10-s arrival counts
    carry = np.zeros((N, 4))

    def link_occ(j, a):
        return occ.get((j, a), 0)

    def join(i, a, vid, t):
        h_in = {0: (1, 0), 1: (-1, 0), 2: (0, -1), 3: (0, 1)}[a]
        move = rng.choice(3, p=turn_probs)
        queue[i][a].append([vid, t, turn(h_in, move)])
        recent_arr[i, a, t % sim.SAMPLE] += 1

    st = [dict(phase=0, mode="green", t_mode=0, ext_used=0,
               green_len=(c.green[0] if not c.adaptive else sim.G_MIN),
               next_decision=sim.G_MIN if c.adaptive else None) for c in controllers]

    queue_trace = np.zeros((T, N))
    blocked = np.zeros(N)              # seconds of green lost to a full downstream link
    green_secs = np.zeros(N)
    spill_events = np.zeros(N)         # link-seconds where a link into node i is completely full
    decisions = [] if record else None

    for t in range(T):
        recent_arr[:, :, t % sim.SAMPLE] = 0
        # 1. external arrivals
        for e, (i, a) in enumerate(ent):
            for _ in range(ext_arr[t, e]):
                veh_entry[next_id] = t; veh_wait[next_id] = 0
                join(i, a, next_id, t); next_id += 1
        # 2. vehicles finishing a link join the downstream queue
        for (i, h), dq in transit.items():
            while dq and dq[0][0] <= t:
                _, vid, j = dq.popleft()
                join(j, APPROACH_OF_HEADING[h], vid, t)
        # 3. discharge on green approaches (with downstream-capacity check)
        for i, node in enumerate(grid.nodes):
            s = st[i]
            if s["mode"] != "green":
                continue
            green_secs[i] += 1
            for a in sim.PHASE_APPROACHES[s["phase"]]:
                carry[i, a] += sim.SAT_FLOW
                q = queue[i][a]
                while carry[i, a] >= 1 and q:
                    vid, tj, h = q[0]
                    j = grid.downstream(node, h)
                    if j is not None:
                        aj = APPROACH_OF_HEADING[h]
                        if link_occ(j, aj) >= STORAGE:
                            blocked[i] += 0.5        # this approach is blocked this second
                            break
                    q.popleft(); carry[i, a] -= 1
                    w = t - tj
                    veh_wait[vid] += w; node_waits[i].append(w)
                    # leaving approach a of node i frees space on the link feeding it
                    if (i, a) in occ:
                        occ[(i, a)] -= 1
                    if j is None:
                        trip_delays.append(veh_wait.pop(vid)); veh_entry.pop(vid)
                    else:
                        transit[(i, h)].append((t + TRAVEL_TIME, vid, j))
                        occ[(j, aj)] = occ.get((j, aj), 0) + 1
                if not q:
                    carry[i, a] = 0
        # 4. signal logic + bookkeeping
        for i, node in enumerate(grid.nodes):
            qs = [len(queue[i][a]) for a in range(4)]
            queue_trace[t, i] = sum(qs)
            spill_events[i] += sum(1 for a in range(4) if (i, a) in occ and occ[(i, a)] >= STORAGE)
            s, c = st[i], controllers[i]
            s["t_mode"] += 1
            if s["mode"] == "green":
                if c.adaptive and s["t_mode"] == s["next_decision"]:
                    ph = s["phase"]
                    g_app, r_app = sim.PHASE_APPROACHES[ph], sim.PHASE_APPROACHES[1 - ph]
                    qg = sum(qs[a] for a in g_app); qr = sum(qs[a] for a in r_app)
                    av = int(recent_arr[i, g_app].sum())
                    if getattr(c, "uses_context", False):
                        ctx = dict(down_free=_down_free(grid, i, node, g_app, occ),
                                   down_free_red=_down_free(grid, i, node, r_app, occ))
                        dt = c(qg, qr, av, ctx)
                    else:
                        dt = c(qg, qr, av)
                    dt = min(dt, sim.E_MAX)
                    step = int(round(dt))
                    s["ext_used"] = step
                    s["green_len"] = s["t_mode"] + step
                    s["next_decision"] = None
                    if record:
                        decisions.append(dict(t=t, node=i, qg=qg, qr=qr, av=av, dt=dt,
                                              dg=_down_free(grid, i, node, g_app, occ),
                                              dr=_down_free(grid, i, node, r_app, occ)))
                if s["t_mode"] >= s["green_len"]:
                    s["mode"], s["t_mode"] = "inter", 0
            else:
                if s["t_mode"] >= sim.INTERGREEN:
                    s["phase"] = 1 - s["phase"]; s["mode"] = "green"; s["t_mode"] = 0
                    if c.adaptive:
                        s["green_len"], s["next_decision"] = sim.G_MIN, sim.G_MIN
                    else:
                        s["green_len"] = c.green[s["phase"]]

    # vehicles still in the network: censored delay = waiting so far
    in_queue_wait = {}
    for i in range(N):
        for a in range(4):
            for vid, tj, _ in queue[i][a]:
                in_queue_wait[vid] = veh_wait[vid] + (T - tj)
    left = [in_queue_wait.get(v, veh_wait[v]) for v in veh_entry]
    all_delays = np.array(trip_delays + left, float)
    node_avg = np.array([np.mean(w) if w else 0.0 for w in node_waits])
    res = dict(
        avg_queue_per_node=float(queue_trace.mean()),
        avg_queue_total=float(queue_trace.sum(1).mean()),
        avg_trip_delay=float(all_delays.mean()),
        p95_trip_delay=float(np.percentile(all_delays, 95)),
        avg_wait_per_stop=float(np.mean(np.concatenate([w for w in node_waits if w]))) if any(node_waits) else 0.0,
        node_avg_wait=node_avg, worst_node_wait=float(node_avg.max()),
        completed=len(trip_delays), in_network=len(left),
        blocked_green_frac=float(blocked.sum() / max(green_secs.sum(), 1)),
        spill_seconds=float(spill_events.sum()),
        queue_trace=queue_trace,
    )
    if record:
        res["decisions"] = decisions
    return res


def _down_free(grid, i, node, g_app, occ):
    """Shared fuzzy input: free fraction of the links that the CURRENT green
    approaches discharge into (straight-ahead link, which carries 80 % of the
    flow); averaged over the two green approaches; 1.0 for exits."""
    vals = []
    for a in g_app:
        h = HEADING[a]
        j = grid.downstream(node, h)
        if j is None:
            vals.append(1.0)
        else:
            vals.append(max(0.0, 1 - occ.get((j, APPROACH_OF_HEADING[h]), 0) / STORAGE))
    return float(np.mean(vals))
