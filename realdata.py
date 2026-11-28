"""
Part C - Real sensor data: Kaggle "Traffic Prediction Dataset" (fedesoriano).

File traffic.csv: columns DateTime, Junction (1-4), Vehicles (count per hour),
ID.  Hourly vehicle counts at 4 junctions, Nov 2015 - Jun 2017 (junction 4
only from Jan 2017).

This module does three things:
  1. clean()        - load, check, restrict to the period all 4 junctions exist
  2. profile()      - the statistics the lab asks for
  3. mapping        - turn hourly counts into per-second Poisson arrival rates
                      for the Part-A intersection and the Part-B grid

SENSOR -> INPUT MAPPING (the assumptions, stated once, used everywhere)
  M1  Placement.  Junction j drives one intersection.  Single intersection:
      each junction is run on its own.  3x3 grid: J1..J4 drive the four
      CORNER intersections; each edge-middle intersection gets the average of
      its two neighbouring corners; the centre has no boundary entries.
  M2  Scaling ("volume relative to capacity").  The raw counts (5-180 veh/h)
      are far below what a 2-lane approach carries (~1,800 veh/h), so they
      are treated as a DEMAND INDEX, not absolute volumes.  Each junction's
      own 95th-percentile hour is mapped to the Part-A design peak, i.e.
      total demand of 1.8 veh/s for the intersection (~90 % of capacity).
      Assumes each road was built for its own typical peak.  Hours above the
      p95 (spikes) therefore become over-capacity demand, as in reality.
  M3  Direction split.  Counts are junction totals with no direction.  The
      total is split 60 % N-S / 40 % E-W, i.e. per approach 0.30 x total
      (N, S) and 0.20 x total (E, W), the same split as Part A.
  M4  Hour -> second.  An hourly count is the mean rate over that hour.
      Rates are linearly interpolated between hour midpoints (no jumps at
      the full hour); arrivals are Poisson around that rate.
  M5  Physical cap.  No approach can receive more than one saturated upstream
      lane group delivers, so each approach's rate is capped at the
      saturation flow (1 veh/s).  Without it, junction 3's 180 veh/h spike
      would map to ~2.9 veh/s on one approach, which no road can feed.
  The fuzzy inputs qg, qr and AV are NOT taken from the data: the simulator
  produces queues and arrival counts from these real-shaped arrivals, so
  controller, rule base, FNN, GA weights and coordination stay unchanged.
"""
import numpy as np
import pandas as pd

PEAK_TOTAL = 1.8                  # veh/s per intersection at the junction's p95 hour
SPLIT = np.array([0.30, 0.30, 0.20, 0.20])   # N, S, E, W share of the total
START, END = "2017-01-01", "2017-06-30 23:00"
CAP = 1.0                         # veh/s per approach = saturation flow (M5)


def load_raw(path):
    return pd.read_csv(path, parse_dates=["DateTime"])


def clean(path):
    """-> DataFrame indexed by hour, columns J1..J4 (vehicles/hour)."""
    d = load_raw(path)
    assert d[["DateTime", "Junction", "Vehicles"]].notna().all().all(), "missing values"
    assert not d.duplicated(["DateTime", "Junction"]).any(), "duplicate rows"
    assert (d.Vehicles >= 0).all(), "negative counts"
    p = d.pivot(index="DateTime", columns="Junction", values="Vehicles")
    p.columns = [f"J{j}" for j in p.columns]
    p = p.loc[START:END]
    full = pd.date_range(START, END, freq="h")
    assert len(p) == len(full) and p.notna().all().all(), "gaps in common period"
    return p


def profile(raw):
    rows = []
    for j, g in raw.groupby("Junction"):
        g = g.sort_values("DateTime")
        step = g.DateTime.diff().dropna()
        full = pd.date_range(g.DateTime.min(), g.DateTime.max(), freq="h")
        v = g.Vehicles
        rows.append(dict(junction=f"J{j}", first=str(g.DateTime.min()), last=str(g.DateTime.max()),
                         rows=len(g), interval=str(step.mode()[0]),
                         missing_values=int(g.Vehicles.isna().sum()),
                         missing_hours=int(len(full) - g.DateTime.nunique()),
                         unit="vehicles per hour", min=int(v.min()), median=float(v.median()),
                         mean=round(float(v.mean()), 1), p95=float(v.quantile(.95)), max=int(v.max())))
    return pd.DataFrame(rows)


def scale_factors(p):
    """veh/s of total intersection demand per counted vehicle-per-hour (M2)."""
    return PEAK_TOTAL / p.quantile(0.95)


def per_second_total(p, day):
    """Total intersection demand (veh/s) for every second of `day`, per junction (M2+M4).
    Uses the neighbouring hours so interpolation is smooth across midnight."""
    day = pd.Timestamp(day)
    k = scale_factors(p)
    win = p.loc[day - pd.Timedelta(hours=1): day + pd.Timedelta(hours=24)]
    mid = (win.index - day).total_seconds().to_numpy() + 1800.0     # hour midpoints
    t = np.arange(86400) + 0.5
    return {c: np.interp(t, mid, win[c].to_numpy() * k[c]) for c in p.columns}


def single_rates(p, day, junction):
    """(86400, 4) arrival rates for one intersection driven by one junction (M3)."""
    tot = per_second_total(p, day)[junction]
    return np.minimum(tot[:, None] * SPLIT[None, :], CAP)


def network_entry_rates(p, day, grid, entries):
    """(86400, n_entries) rates for the 3x3 grid boundary entries (M1+M3)."""
    tot = per_second_total(p, day)
    corner = {(0, 0): "J1", (0, grid.C - 1): "J2", (grid.R - 1, 0): "J3", (grid.R - 1, grid.C - 1): "J4"}

    def node_total(r, c):
        if (r, c) in corner:
            return tot[corner[(r, c)]]
        near = [tot[j] for (cr, cc), j in corner.items() if abs(cr - r) + abs(cc - c) == 1]
        return np.mean(near, axis=0)

    cols = []
    for i, a in entries:
        r, c = grid.nodes[i]
        cols.append(node_total(r, c) * SPLIT[a])
    return np.minimum(np.stack(cols, axis=1), CAP)
