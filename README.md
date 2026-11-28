# Lab 3 — Smart Semaphore Control (Parts A–C)

Python re-implementation of *Control of Traffic Light in Isolated Intersections
Using Fuzzy Neural Network and Genetic Algorithm* (course slides).

```
pip install numpy matplotlib pandas
python part_a.py           # Part A, ~17 min  (python part_a.py --quick for a smoke test)
python part_b.py           # Part B, ~1.5 min (+15 min the first time: GA-tunes the coordination gate)
python part_c.py data/raw/traffic.csv   # Part C, ~4 min (needs the Kaggle file, see below)
```

Run them in order: Part B reuses Part A's tuned weights, Part C reuses both.

## Part C data

* Dataset: *Traffic Prediction Dataset* by fedesoriano, Kaggle,
  https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset (version: **[fill in the version number shown on Kaggle]**).
* Put `traffic.csv` in `data/raw/`. Cleaning + profiling + mapping: `semaphore/realdata.py`
  (`clean()`, `profile()`, mapping assumptions M1–M5 in its docstring); `part_c.py` writes
  `data/traffic_2017_clean.csv` and `results/C_profile.csv`.

| file | what it is |
|---|---|
| `semaphore/fuzzy.py`  | Mamdani fuzzy controller: membership functions (from paper Fig. 1), 48-rule base, centroid defuzzification |
| `semaphore/fnn.py`    | 5-layer fuzzy neural network (Gaussian MFs → product rules → normalisation → consequents → sum), initialised from the rule base |
| `semaphore/sim.py`    | 4-leg / 2-phase intersection simulator, Poisson arrivals, g_min = 10 s, e_max = 30 s, fixed-time + Webster + adaptive controllers |
| `semaphore/oracle.py` | look-ahead oracle that produces training targets for the GA |
| `semaphore/ga.py`     | real-coded GA (pop 220, pc 0.5, pm 0.01, stop when 1−f ≤ 0.01) |
| `semaphore/network.py`     | 3×3 (any R×C) grid: shared 200 m links, 16 s travel time, 53-vehicle storage (spillback), 80/10/10 turning |
| `semaphore/coordinated.py` | coordination by shared fuzzy inputs (downstream free space Dg, Dr) + GA tuning of the gate on network-wide delay |
| `semaphore/realdata.py`    | Part C: cleaning, profiling, sensor-to-arrival mapping (M1–M5) |
| `part_a.py`           | Part A: data → GA → sweep → comparison → plots |
| `part_b.py`           | Part B: fixed vs naive vs coordinated networks at 4 demand levels → table + plots |
| `part_c.py`           | Part C: real-data week + spike days, single intersection and 3×3 network, rule-firing analysis |
| `results/`            | `part_*_results.json`, plots `A_*.png` / `B_*.png`, tuned weights `best_params.npy`, `gate_genes.npy` |

Training uses seeds 100–102; all evaluation uses held-out seeds 0–9.
Libraries: NumPy, Matplotlib, pandas (Part C).
