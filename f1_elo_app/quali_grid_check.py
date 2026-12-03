"""What predicting after qualifying costs without the official starting grid
(step 6d).

    py quali_grid_check.py               # about 10 min
    py quali_grid_check.py --save        # + the qualifying-order final models
    py quali_grid_check.py --boot 0      # quick look, no intervals

The after-qualifying models (6b's xgb, 6c's hazard) use the official grid
(results.grid, after grid penalties). Jolpica only publishes it with the
race result; before the race there is only the qualifying classification.
So for the next, unrun race the app has to predict from the qualifying
order. This script measures the cost, with the 6b / 6c settings unchanged:

  official grid        xgb + hazard as trained and scored in 6b / 6c (the
                       cached table; reproduced here as a check)
  A: grid models,      the same walk-forward models, fed the qualifying
     qualifying order  order as the grid (grid features, ELO's grid step
                       and ELO's simulated chances recomputed for it)
  B: retrained on      xgb + hazard trained and predicted with the
     qualifying order  qualifying order as the grid throughout

"Qualifying order" = the qualifying position in every race with a
qualifying classification (1994 on; no position = the back of the grid),
the official grid before that. ELO and the grid-slot table are scored on
both grids too. Every race 2004 on, walk-forward (train 1990 .. s-1,
predict season s; temperatures from earlier seasons), 10,000 simulations
per race, shared race factor 0.05; scores 2005-2022 and 2023 on, with 95%
intervals from resampling races.

Writes output/quali_grid_scores_post_quali.csv and, with --save,
output/models/xgb_qgrid_post_quali.{json,ubj} and
output/models/dnf_hazard_qgrid_post_quali.json (B's final models).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from f1elo import calibration as cal
from f1elo import config
from f1elo import dnf_models as dm
from f1elo import ml_predict as mp
from f1elo import rank_models as rm

STAGE = "post_quali"
FIRST_TABLE = 2004
SHOW = ["win_ll", "podium_ll", "points_ll", "rps"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--save", action="store_true", help="save B's final models")
    p.add_argument("--threads", type=int, default=-1)
    a = p.parse_args()
    t0 = time.time()
    say = lambda *x: print(*x, flush=True)

    om = json.loads((rm.MODEL_DIR / f"xgb_{STAGE}.json").read_text())
    dmeta = json.loads((dm.MODEL_DIR / f"dnf_hazard_{STAGE}.json").read_text())
    cols, iters = om["model"]["columns"], int(om["iterations"])
    terms = dmeta["model"]["params"]["terms"]
    lam = float(dmeta["model"]["params"]["lam"])
    corr = float(dmeta["dnf_race_corr"])
    tp, kp = int(om["temperature"]["top_places"]), int(om["temperature"]["fit_places"])

    data = dm.load(STAGE, progress=say)
    base = data.base
    latest = base.latest_year
    gq = mp.quali_grid(base.X["q_pos"], base.fields["grid"], base.fields["raceId"])
    say("  recomputing ELO's after-qualifying predictions on the qualifying order ...")
    base_q = mp.regrid_stage(base, gq)
    data_q = replace(data, base=base_q, X=dm.add_derived(base_q.X, STAGE))

    # How often the grid differs from the qualifying order.
    y = base.year
    diff = gq != base.fields["grid"].to_numpy()
    rid = base.fields["raceId"].to_numpy()
    for lo, hi in ((2005, 2022), (rm.HOLDOUT_START, latest)):
        m = (y >= lo) & (y <= hi)
        races = pd.Series(diff[m]).groupby(rid[m]).any()
        say(f"  {lo}-{hi}: {diff[m].mean():.1%} of cars start away from their qualifying "
            f"position; {races.mean():.0%} of races have at least one")

    def make():
        return rm.TreeModel("xgb", cols, iters, om["model"]["depth"], om["model"]["lr"],
                            om["model"]["l2"], "xgb", None, [iters],
                            min_child=om["model"]["min_child"], seed=0, threads=a.threads)

    # Finishing order: walk-forward from 2000 (temperatures from 2003).
    seasons = [s for s in range(rm.FIRST_OOF, latest + 1) if (y == s).any()]
    sg, sgq, sqq = (np.full(len(y), np.nan) for _ in range(3))
    say(f"  xgb walk-forward {seasons[0]}-{latest} (official grid, and retrained on the "
        "qualifying order) ...")
    for s in seasons:
        t1 = time.perf_counter()
        train, r = (y >= rm.TRAIN_START) & (y < s), y == s
        m = make().fit(base, train)
        sg[r], sgq[r] = m.predict(base)[r], m.predict(base_q)[r]
        sqq[r] = make().fit(base_q, train).predict(base_q)[r]
        say(f"    {s} [{time.perf_counter() - t1:.0f} s]")
    temps_g = rm.season_temperatures(base, sg, seasons, tp, max_places=kp)
    temps_q = rm.season_temperatures(base_q, sqq, seasons, tp, max_places=kp)

    # Retirements: walk-forward from 2003.
    say("  hazard walk-forward ...")
    pg, pgq, pqq = (np.full(len(y), np.nan) for _ in range(3))
    for s in [s for s in seasons if s >= dm.FIRST]:
        train, r = (y >= dm.TRAIN_START) & (y < s), y == s
        h = dm.LogitDnf(terms, lam, hazard=True).fit(data, train)
        pg[r], pgq[r] = h.predict(data)[r], h.predict(data_q)[r]
        pqq[r] = dm.LogitDnf(terms, lam, hazard=True).fit(data_q, train).predict(data_q)[r]

    rows = y >= FIRST_TABLE
    say(f"  simulating {len(np.unique(rid[rows]))} races x 3 ...")
    xg = rm.scaled(base, sg, temps_g)[0]
    tab_g, pred_g = dm.simulate(data, pg, corr, (xg, temps_g, rows), rows)
    _, pred_a = dm.simulate(data_q, pgq, corr, (rm.scaled(base_q, sgq, temps_g)[0], temps_g, rows),
                            rows)
    _, pred_b = dm.simulate(data_q, pqq, corr, (rm.scaled(base_q, sqq, temps_q)[0], temps_q, rows),
                            rows)

    # Check: the official-grid run reproduces the cached 6c table.
    cached = dm.read_table("xgb", "hazard", STAGE)
    if cached is not None and len(cached) == int(rows.sum()):
        pc = [c for c in cached.columns if c.startswith("P") and c[1:].isdigit()]
        say(f"  check vs the cached xgb+hazard table: max |diff| strength "
            f"{np.abs(cached['strength'].to_numpy() - tab_g['strength'].to_numpy()).max():.2e}, "
            f"P(DNF) {np.abs(cached['p_dnf'].to_numpy() - tab_g['p_dnf'].to_numpy()).max():.2e}, "
            f"P1..Pn {np.abs(cached[pc].to_numpy() - tab_g[pc].to_numpy()).max():.2e}")

    f = rm.subset(base.fields, rows)
    tune_label = "2005-2022 (walk-forward)"
    hold_label = f"{rm.HOLDOUT_START}-{latest} (holdout)"
    masks = {tune_label: cal.race_mask(f, rm.SCORE_PERIOD),
             hold_label: cal.race_mask(f, (rm.HOLDOUT_START, latest))}
    ref = "ML, official grid"
    preds = {ref: pred_g, "ML A, grid models on qualifying order": pred_a,
             "ML B, retrained on qualifying order": pred_b,
             "elo, official grid": rm.elo_pred(base, rows),
             "elo, qualifying order": rm.elo_pred(base_q, rows),
             "grid slot": rm.grid_pred(base, rows),
             "qualifying slot": rm.grid_pred(base_q, rows)}
    scores = rm.compare(f, preds, masks, ref, a.boot)
    scores.insert(0, "reference", ref)
    vs = rm.compare(f, {k: v for k, v in preds.items() if "qualifying" in k or k == ref},
                    masks, "elo, qualifying order", a.boot)
    vs.insert(0, "reference", "elo, qualifying order")
    allsc = pd.concat([scores, vs], ignore_index=True)
    out = config.OUTPUT_DIR / f"quali_grid_scores_{STAGE}.csv"
    allsc.to_csv(out, index=False)

    for label in masks:
        say(f"\n=== {label}: score (difference from '{ref}', 95% interval) ===")
        s = scores[(scores["period"] == label) & scores["metric"].isin(SHOW)]
        for pname in preds:
            parts = []
            for k in SHOW:
                r = s[(s["predictor"] == pname) & (s["metric"] == k)].iloc[0]
                d = ("" if pname == ref or pd.isna(r.get("diff")) else
                     f" ({r['diff']:+.4f}, {r['diff_lo']:+.4f}..{r['diff_hi']:+.4f})"
                     if a.boot else f" ({r['diff']:+.4f})")
                parts.append(f"{k} {r['value']:.4f}{d}")
            say(f"  {pname:40s} " + "; ".join(parts))
        s = vs[(vs["period"] == label) & vs["metric"].isin(SHOW)]
        say("  vs elo on the qualifying order (elo minus model; positive = model better):")
        for pname in [k for k in preds if k.startswith("ML")]:
            parts = []
            for k in SHOW:
                r = s[(s["predictor"] == pname) & (s["metric"] == k)].iloc[0]
                parts.append(f"{k} {-r['diff']:+.4f}")
            say(f"    {pname:38s} " + "; ".join(parts))
    say(f"\nWrote {out}")

    if a.save:
        all_rows = (y >= rm.TRAIN_START) & (y <= latest)
        final = make().fit(base_q, all_rows)
        g = rm.Groups(base_q.race_no, base_q.finish, np.isin(y, seasons) & ~np.isnan(sqq))
        temp = rm.fit_temperature(sqq[g.rows], g, tp, kp)
        last = base.fields.iloc[-1]
        info = {"stage": STAGE, "type": "model", "top_places": tp, "temp_places": kp,
                "train": [rm.TRAIN_START, latest], "data": base.fingerprint,
                "grid": "qualifying order (quali_grid_check.py)", "recommended": False,
                "settings": om.get("settings"), "iterations": iters,
                "last_race": {"raceId": int(last["raceId"]), "year": int(last["year"]),
                              "round": int(last["round"]), "name": last["name"]}}
        files = rm.save_model(final, "xgb_qgrid", STAGE, temp, info)
        hz = dm.LogitDnf(terms, lam, hazard=True).fit(data_q, (y >= dm.TRAIN_START) & (y <= latest))
        files += dm.save_model(hz, "hazard_qgrid", STAGE, {**info, "dnf_race_corr": corr,
                                                           "settings": dmeta.get("settings")})
        say("Saved " + ", ".join(str(f) for f in files))
    say(f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
