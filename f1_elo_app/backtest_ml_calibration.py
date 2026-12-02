"""Calibration of the app's ML predictions (step 6d), for the app's
Calibration view; builds the pre-race ML table first if it is missing.

    py backtest_ml_calibration.py                  # both stages, about 3 minutes
    py backtest_ml_calibration.py --stage pre
    py backtest_ml_calibration.py --build          # rebuild the ML tables first
    py backtest_ml_calibration.py --boot 0         # no intervals

The app's ML prediction per stage (f1elo/ml_predict.py CHOSEN): after
qualifying the xgb finishing order + hazard retirements, before qualifying
the logit + CatBoost ensemble + hazard. Their walk-forward tables are
output/race_predictions_<order>+hazard_<stage>.parquet. After qualifying
train_dnf_models.py writes it; before qualifying it is built here
(``ml_predict.build_table``) from 6b's ensemble table and the hazard
model's walk-forward P(DNF) in 6c's ELO-order table (race factor 0.05),
for every race both tables have.

Scores every race from 2004 against ELO at the same stage and, after
qualifying, the grid-slot table (step 4's baseline, fitted on 1990-2022,
so in-sample on the first period). Same scores, bands and finisher counts
as backtest_calibration.py, in the same format, with the ML model as
"model":

    output/ml_calibration_{scores,bands,finishers}_<stage>.csv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from backtest_calibration import band_tables, score_table
from f1elo import calibration as cal
from f1elo import config
from f1elo import ml_predict as mp
from f1elo import rank_models as rm
from f1elo.simulate import N_SIMS

PREFIX = "ml_calibration"


def run_stage(stage: str, a) -> int:
    t0 = time.time()
    print(f"\n=== {stage} ===", flush=True)
    data = rm.load_stage(stage, progress=print)
    name = mp.table_name(stage)
    table, info = mp.read_table(stage)
    if table is None or (a.build and stage == "pre"):
        print(f"  building race_predictions_{name}_{stage} ...", flush=True)
        try:
            table, info = mp.build_table(data, stage)
        except (FileNotFoundError, ValueError) as exc:
            print(f"  can't build it: {exc}")
            return 1
        rm.write_table(table, name, stage, info)
    first = int(table["year"].min())
    rows = (data.year >= first) & data.fields["raceId"].isin(set(table["raceId"])).to_numpy()
    if not (data.year >= first)[~rows].sum() == 0:
        print(f"  {int(pd.unique(data.fields['raceId'][(data.year >= first) & ~rows]).size)} "
              f"newer race(s) aren't in the {name} table (trained before them): scoring the "
              "races it has.")
    f = rm.subset(data.fields, rows)
    if not (np.array_equal(f["raceId"].to_numpy(), table["raceId"].to_numpy())
            and np.array_equal(f["driverId"].to_numpy(), table["driverId"].to_numpy())):
        print(f"  The {name} table's rows differ from the data: rerun 6b / 6c.")
        return 1
    corr = float(info.get("dnf_race_corr", 0.05))
    ml = cal.pred_from_table(f, table.reset_index(drop=True),
                             cal.exact_finishers(f, table["p_dnf"].to_numpy(float), corr),
                             int(info.get("sims", N_SIMS)))
    latest = int(f["year"].max())
    tune = f"{rm.SCORE_PERIOD[0]}-{rm.SCORE_PERIOD[1]} (walk-forward)"
    hold = f"{rm.HOLDOUT_START}-{latest} (holdout)"
    masks = {tune: cal.race_mask(f, rm.SCORE_PERIOD),
             hold: cal.race_mask(f, (rm.HOLDOUT_START, latest))}
    preds = {"model": ml, "elo": rm.elo_pred(data, rows)}
    if stage == "post_quali":
        preds["grid slot"] = rm.grid_pred(data, rows)
    scores, _ = score_table(f, preds, masks, a.boot)
    bands = band_tables(f, preds, masks)
    fin = pd.concat([cal.finishers_table(f, ml, m).assign(period=label)
                     for label, m in masks.items()], ignore_index=True)
    out = config.OUTPUT_DIR
    for kind, t in (("scores", scores), ("bands", bands), ("finishers", fin)):
        t = t.copy()
        if kind == "finishers":
            t = t[["period", "retirements", "actual_races", "predicted_races"]]
        t.insert(0, "stage", stage)
        t.to_csv(out / f"{PREFIX}_{kind}_{stage}.csv", index=False)
    s = scores[scores["metric"].isin(["win_ll", "podium_ll", "points_ll", "rps", "dnf_ll"])]
    print(s.pivot_table(index=["period", "predictor"], columns="metric", values="value")
          .round(4).to_string())
    if a.boot:
        d = s[s["predictor"] == "elo"][["period", "metric", "diff", "diff_lo", "diff_hi"]]
        print("  ELO minus the ML model (positive = ML better), 95% interval:")
        for r in d.itertuples():
            print(f"    {r.period:26s} {r.metric:10s} {r.diff:+.4f} ({r.diff_lo:+.4f}..{r.diff_hi:+.4f})")
    b = bands[(bands["predictor"] == "model") & (bands["outcome"] == "podium")
              & np.isclose(bands["band_lo"], 0.8)]
    print(b[["period", "entries", "predicted", "actual"]].round(3).to_string(index=False))
    print(f"Wrote output/{PREFIX}_{{scores,bands,finishers}}_{stage}.csv "
          f"[{time.time() - t0:.0f} s]")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--stage", choices=["pre", "post_quali", "both"], default="both")
    p.add_argument("--build", action="store_true",
                   help="rebuild the pre-race ML table from 6b's and 6c's tables")
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    stages = ["post_quali", "pre"] if a.stage == "both" else [a.stage]
    return max(run_stage(s, a) for s in stages)


if __name__ == "__main__":
    raise SystemExit(main())
