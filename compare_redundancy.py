#!/usr/bin/env python
"""Compare instrumented-baseline redundancy against the mechanism arms.

Reads the mechanism curves from the archived cluster logs (jobs 378/379, five
seeds, redundancy logged at every evaluation point) and the baseline curves from
the local instrumented runs, then reports both at the latest step count that all
of them reached. Run it at any time; it uses whatever the baseline has got to.
"""
import glob, os, re, statistics as st

ARCH = os.path.expanduser("~/Master_Thesis_John/experiments/2026-12-03_qmix_published")
LOCAL = os.path.expanduser("~/Projects/epymarl/train_logs/redundancy_baseline")
SLICE = {"3m": "4:19", "5m_vs_6m": "4:34", "3s_vs_5z": "4:34"}

def curve(path):
    out, cur = [], None
    for ln in open(path, errors="ignore"):
        m = re.search(r"t_env: *(\d+)", ln)
        if m: cur = int(m.group(1))
        m = re.search(r"sm_redundancy_ratio: *([0-9.]+)", ln)
        if m and cur: out.append((cur, float(m.group(1))))
    return out

def at(c, step, tol=40_000):
    near = [(abs(t - step), v) for t, v in c if abs(t - step) <= tol]
    return min(near)[1] if near else None

print(f"{'scenario':<10}{'projection':<12}{'step':>9}{'baseline':>10}"
      f"{'mechanism (5 seeds)':>24}{'verdict':>26}")
for mp in ("3m", "5m_vs_6m", "3s_vs_5z"):
    for proj, arm in (("all", "allfeat"), (SLICE[mp], "chosenfeat")):
        tag = proj.replace(":", "-")
        bl = glob.glob(f"{LOCAL}/{mp}_baseinstr_{tag}_s1.log")
        if not bl: continue
        bc = curve(bl[0])
        if not bc: continue
        d = "qmix_published_3m_379" if mp == "3m" else "qmix_published_hard_378"
        mcs = [curve(p) for p in sorted(glob.glob(f"{ARCH}/{d}/{mp}_{arm}_s*.log"))]
        mcs = [c for c in mcs if c]
        if not mcs: continue
        step = min(bc[-1][0], min(c[-1][0] for c in mcs))
        b = at(bc, step)
        ms = [v for v in (at(c, step) for c in mcs) if v is not None]
        if b is None or len(ms) < 2: continue
        mu, sd = st.mean(ms), st.stdev(ms)
        lo, hi = min(ms), max(ms)
        if b > hi:   v = "baseline HIGHER than all"
        elif b < lo: v = "baseline LOWER than all"
        else:        v = "inside mechanism range"
        print(f"{mp:<10}{proj:<12}{step:>9,}{b:>10.4f}"
              f"{f'{mu:.4f} +/- {sd:.4f}':>24}{v:>26}")
print("\nA mechanism value BELOW the baseline supports the redundancy claim.")
print("Ratios are only comparable within the same projection, since the hash")
print("space differs between them.")
