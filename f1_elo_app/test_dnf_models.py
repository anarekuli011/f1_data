"""Checks for the retirement models (f1elo/dnf_models.py).

    py test_dnf_models.py            # about 2 minutes
    py test_dnf_models.py --trees    # also the XGBoost leakage check

1. Labels: every retirement falls in one interval, finishers in none; the
   interval rows have one event per retirement and K rows per finisher.
2. The fits are right: unpenalised, a logistic model's mean prediction
   equals the retirement rate on its training rows, and a hazard model's
   mean hazard equals the observed hazard in every interval (the score
   equations of the intercept and interval terms). The logistic fit
   matches reliability.fit_logistic (Newton's method).
3. No label leaks into a feature: no y_ column is a model input, and no
   input is LEAKY (grid 0 also marks cars that withdrew before the start).
4. Walk-forward leakage: scrambling the labels (retired, interval, cause)
   of season s and every later season leaves the walk-forward predictions
   for s unchanged; scrambling s-1 changes them (so the test can fail).
5. End to end: with ELO's P(DNF) and race factor, the simulation
   reproduces the cached tables exactly (xgb after qualifying, ELO
   pre-race); with another P(DNF) the table has exactly cached_predictions'
   columns, its p_dnf, and every row sums to 1.
"""
from __future__ import annotations

import argparse
import sys
import warnings

import numpy as np

from f1elo import dnf_models as dm
from f1elo import rank_models as rm
from f1elo.reliability import fit_logistic as newton


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    return bool(ok)


def scrambled(data: dm.DnfData, season: int, seed: int = 1) -> dm.DnfData:
    """Labels of every race from ``season`` on shuffled between the cars
    of the race (features untouched)."""
    rng = np.random.default_rng(seed)
    y, iv, c = data.y.copy(), data.interval.copy(), data.cause.copy()
    rn = data.race_no
    for r in np.unique(rn[data.year >= season]):
        i = np.flatnonzero(rn == r)
        j = rng.permutation(i)
        y[i], iv[i], c[i] = y[j], iv[j], c[j]
    return dm.with_labels(data, y, iv, c)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trees", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ok = True
    data = dm.load("post_quali")

    print("1. labels")
    y, iv = data.y, data.interval
    ok &= check("retirements in intervals 0..K-1, finishers K",
                bool(np.all((iv < dm.K) == (y == 1)) and iv.min() >= 0))
    rows = data.rows(1990, 2022)
    car, k, ev = dm.expand(rows, iv)
    ok &= check("one event per retirement", int(ev.sum()) == int(y[rows].sum()),
                f"{int(ev.sum())} events, {int(y[rows].sum())} retirements")
    fin_rows = np.bincount(car, minlength=len(y))[rows & (y == 0)]
    ok &= check("K interval rows per finisher", bool(np.all(fin_rows == dm.K)))

    print("2. fits")
    m = dm.LogitDnf(["lg_elo", "lg_base"], lam=0.0).fit(data, rows)
    pr = m.predict(data)[rows]
    ok &= check("logit: mean prediction = retirement rate on the training rows",
                abs(pr.mean() - y[rows].mean()) < 1e-5, f"{pr.mean():.6f} vs {y[rows].mean():.6f}")
    Z = np.column_stack([np.ones(rows.sum()), data.X.loc[rows, ["lg_elo", "lg_base"]].to_numpy()])
    b_newton = newton(Z, y[rows])
    b_mine, _ = dm.fit_logistic(Z, y[rows], lam=0.0)
    ok &= check("logistic fit = reliability.fit_logistic (Newton)",
                float(np.abs(b_newton - b_mine).max()) < 1e-4,
                f"max coefficient difference {np.abs(b_newton - b_mine).max():.1e}")
    h = dm.LogitDnf(["lg_elo@lap1", "lg_elo@later", "lg_base@iv"], lam=0.0,
                    hazard=True).fit(data, rows).hazards(data)
    hk = h[car, k]
    worst = max(abs(hk[k == j].mean() - ev[k == j].mean()) for j in range(dm.K))
    ok &= check("hazard: mean hazard = observed hazard in every interval", worst < 1e-5,
                f"max difference {worst:.1e}")
    cr = dm.LogitDnf(["lg_elo", "lg_base@iv"], lam=0.0, competing=True).fit(data, rows)
    hc = cr.hazards(data)
    tot = (hc["incident"] + hc["other"])[car, k]
    worst = max(abs(tot[k == j].mean() - ev[k == j].mean()) for j in range(dm.K))
    ok &= check("hazard_cr: summed cause hazards close to the observed hazard", worst < 2e-3,
                f"max difference {worst:.1e} (Begg-Gray is approximate)")

    print("3. inputs")
    terms = set()
    for sets in (dm.LOGIT_SETS, dm.HAZARD_SETS):
        for t in sets.values():
            for term in t:
                base = term.split("@")[0].split(":")[0]
                terms.update(base.split("*"))
    cols = set(dm.tree_columns(data)) | terms
    bad = sorted(c for c in cols if c.startswith("y_") or c in dm.LEAKY)
    ok &= check("no label (y_) or LEAKY column among the inputs", not bad, ", ".join(bad))
    missing = sorted(c for c in terms if c not in data.X)
    ok &= check("every term exists in the post_quali table", not missing, ", ".join(missing))

    print("4. walk-forward leakage")
    s = 2010
    makers = {
        "logit": lambda: dm.LogitDnf(dm.LOGIT_SETS["full"], 1e-3),
        "hazard": lambda: dm.LogitDnf(dm.HAZARD_SETS["full"], 1e-3, hazard=True),
        "hazard_cr": lambda: dm.LogitDnf(dm.HAZARD_SETS["race"], 1e-3, competing=True),
    }
    if args.trees:
        tc = dm.tree_columns(data)
        makers["xgb"] = lambda: dm.TreeDnf(tc, False, 100, 2, offset="elo")
        makers["hazard_xgb"] = lambda: dm.TreeDnf(tc, True, 100, 2, offset="elo")
    bad_after = scrambled(data, s)
    bad_before = scrambled(data, s - 1)
    r = data.year == s
    for name, make in makers.items():
        a = dm.walk_forward(data, make, s, s)
        b = dm.walk_forward(bad_after, make, s, s)
        c = dm.walk_forward(bad_before, make, s, s)
        ka = list(a.p)[-1]
        d1 = float(np.nanmax(np.abs(a.p[ka][r] - b.p[ka][r])))
        d2 = float(np.nanmax(np.abs(a.p[ka][r] - c.p[ka][r])))
        ok &= check(f"{name}: season {s} unchanged when {s}+ labels are scrambled", d1 < 1e-12,
                    f"max change {d1:.1e}")
        ok &= check(f"{name}: ... but changed when {s - 1} is scrambled (the test can fail)",
                    d2 > 1e-6, f"max change {d2:.1e}")

    print("5. end to end")
    for stage, order in (("post_quali", "xgb"), ("pre", "elo")):
        d = data if stage == "post_quali" else dm.load(stage)
        om = dm.order_model(d, order)
        rows = om[2] & d.rows(2021, 2026)
        cached = (rm.read_table(order, stage) if order != "elo" else d.base.elo)
        cached = cached[cached["raceId"].isin(d.fields.loc[rows, "raceId"])].reset_index(drop=True)
        table, _ = dm.simulate(d, d.p_elo, d.cfg.dnf_race_corr, om, rows)
        num = [c for c in table.columns if table[c].dtype.kind == "f"]
        diff = float(np.nanmax(np.abs(table[num].to_numpy() - cached[num].to_numpy())))
        ok &= check(f"{stage}: {order} + ELO's retirements = its cached table, 2021-2026",
                    diff < 1e-9, f"max difference {diff:.1e}")
        q = np.clip(d.p_elo * 1.3, 0.01, 0.9)
        t2, _ = dm.simulate(d, q, 0.05, om, rows)
        ok &= check(f"{stage}: same columns as cached_predictions",
                    list(t2.columns) == list(d.base.elo.columns))
        ok &= check(f"{stage}: p_dnf is the model's", bool(np.allclose(t2["p_dnf"], q[rows])))
        pc = [c for c in t2.columns if c.startswith("P") and c[1:].isdigit()] + ["DNF"]
        ok &= check(f"{stage}: rows sum to 1", bool(np.allclose(t2[pc].sum(axis=1), 1.0)))
        err = float(np.abs(t2["DNF"].to_numpy() - q[rows]).mean())
        ok &= check(f"{stage}: simulated DNF share matches p_dnf", err < 0.01,
                    f"mean |DNF - p_dnf| {err:.4f}")
    print("all checks passed" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
