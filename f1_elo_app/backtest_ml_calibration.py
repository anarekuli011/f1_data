"""Calibration of the app's ML prediction after qualifying (step 6d), for
the app's Calibration view.

    py backtest_ml_calibration.py            # about a minute
    py backtest_ml_calibration.py --boot 0   # no intervals

Reads the cached walk-forward table of the chosen models (xgb finishing
order + hazard retirements, output/race_predictions_xgb+hazard_post_quali.
parquet, written by train_dnf_models.py) and scores it, every race from
2004, against ELO after qualifying and the grid-slot table (step 4's
baselines; the grid-slot table is fitted on 1990-2022, so it is in-sample
on the first period). Same scores, bands and finisher counts as
backtest_calibration.py, in the same format, with the ML model as "model":

    output/ml_calibration_{scores,bands,finishers}_post_quali.csv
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

STAGE = "post_quali"
PREFIX = "ml_calibration"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    t0 = time.time()
    table, info = mp.read_table(STAGE)
    if table is None:
        print(f"No {mp.TABLE} table in output/: run train_rank_models.py and "
              "train_dnf_models.py first.")
        return 1
    data = rm.load_stage(STAGE, progress=print)
    first = int(table["year"].min())
    rows = data.year >= first
    f = rm.subset(data.fields, rows)
    if not (np.array_equal(f["raceId"].to_numpy(), table["raceId"].to_numpy())
            and np.array_equal(f["driverId"].to_numpy(), table["driverId"].to_numpy())):
        print(f"The {mp.TABLE} table's rows differ from the data (new races since it was "
              "trained?). Scoring the races it has.")
        keep = data.fields["raceId"].isin(set(table["raceId"])).to_numpy() & rows
        rows = keep
        f = rm.subset(data.fields, rows)
    corr = float(info.get("dnf_race_corr", 0.05))
    ml = cal.pred_from_table(f, table.reset_index(drop=True),
                             cal.exact_finishers(f, table["p_dnf"].to_numpy(float), corr),
                             int(info.get("sims", N_SIMS)))
    latest = int(f["year"].max())
    tune = f"{rm.SCORE_PERIOD[0]}-{rm.SCORE_PERIOD[1]} (walk-forward)"
    hold = f"{rm.HOLDOUT_START}-{latest} (holdout)"
    masks = {tune: cal.race_mask(f, rm.SCORE_PERIOD), hold: cal.race_mask(f, (rm.HOLDOUT_START, latest))}
    preds = {"model": ml, "elo": rm.elo_pred(data, rows), "grid slot": rm.grid_pred(data, rows)}
    scores, _ = score_table(f, preds, masks, a.boot)
    bands = band_tables(f, preds, masks)
    fin = pd.concat([cal.finishers_table(f, ml, m).assign(period=label)
                     for label, m in masks.items()], ignore_index=True)
    out = config.OUTPUT_DIR
    for kind, t in (("scores", scores), ("bands", bands), ("finishers", fin)):
        t = t.copy()
        if kind == "finishers":
            t = t[["period", "retirements", "actual_races", "predicted_races"]]
        t.insert(0, "stage", STAGE)
        t.to_csv(out / f"{PREFIX}_{kind}_{STAGE}.csv", index=False)
    s = scores.pivot_table(index=["period", "predictor"], columns="metric", values="value")
    print(s[[c for c in ("win_ll", "podium_ll", "points_ll", "rps", "dnf_ll") if c in s]]
          .round(4).to_string())
    b = bands[(bands["predictor"] == "model") & (bands["outcome"] == "podium")
              & np.isclose(bands["band_lo"], 0.8)]
    print(b[["period", "entries", "predicted", "actual"]].round(3).to_string(index=False))
    print(f"Wrote output/{PREFIX}_{{scores,bands,finishers}}_{STAGE}.csv "
          f"[{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
