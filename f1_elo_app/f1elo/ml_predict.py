"""Step 6d: the chosen machine-learned models, for the app.

After qualifying, the app's ML prediction is the step 6b finishing order
(``xgb``: XGBoost rank:pairwise) plus the step 6c retirement model
(``hazard``) in the race simulation (shared race factor 0.05, cars drawn in
ELO's pre-race order). Before qualifying the app keeps ELO: no ML model beat
it. A race is predicted one of three ways:

  walk-forward   races in the cached table (output/race_predictions_
                 xgb+hazard_post_quali.parquet, 2004 to the models' training
                 end): every season predicted by models trained on the
                 seasons before it only.
  final model    races added since (the sidebar update): predicted by the
                 saved final models (output/models/), which were trained on
                 every race up to the training end, so these races are
                 still out of sample.
  pending        the next race once its qualifying is in the data but not
                 its result: its feature row is built here
                 (``pending_stage``) from earlier races plus that weekend's
                 qualifying, and the ELO ratings after the engine's
                 qualifying pass.

The grid. The after-qualifying features use the official starting grid
(results.grid, after penalties). Jolpica only publishes it with the race
result: before the race there is only the qualifying classification. So a
pending race is predicted on the qualifying order (``quali_grid``), with
any grid penalties the user enters applied to it (``penalised_grid``).
quali_grid_check.py measures what this costs and which model to use for it
(the README has the numbers).
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import calibration as cal
from . import config
from . import dnf_models as dm
from . import features as F
from . import rank_models as rm
from .backtest import prepare_races
from .config import DEFAULT_CONFIG, DEFAULT_FEATURES, EloConfig
from .reliability import add_dnf_chance, features as dnf_rates, with_next_race
from .simulate import KEYS, N_SIMS, SEED, points_positions_for, season_points_positions
from .strength import _snapshot

STAGE = "post_quali"
ORDER, DNF_MODEL = "xgb", "hazard"
TABLE = dm.table_name(ORDER, DNF_MODEL)            # "xgb+hazard"
# The final models for a pending race (quali_grid_check.py --save): "" =
# the official-grid models themselves, "_qgrid" = retrained on the
# qualifying order.
PENDING_SUFFIX = ""


# ---------------------------------------------------------------------------
# The grid as qualifying left it
# ---------------------------------------------------------------------------
def quali_grid(q_pos, grid, race) -> np.ndarray:
    """The grid without penalties: the qualifying position in races with a
    qualifying classification (0 = no position: the back, like a pit-lane
    start), the official grid elsewhere (before 1994)."""
    q = np.asarray(q_pos, float)
    has = pd.Series(~np.isnan(q)).groupby(np.asarray(race)).transform("any").to_numpy()
    return np.where(has, np.nan_to_num(q, nan=0.0), np.asarray(grid, float)).astype(int)


def penalised_grid(q_pos: dict, penalties: dict | None = None,
                   back: set | None = None) -> dict:
    """{driverId: grid slot} from the qualifying positions, each car in
    ``penalties`` dropped that many places (the others move up), the cars
    in ``back`` (pit lane or back of the grid) behind everyone. Cars with
    no qualifying position go to the back, in driverId order."""
    penalties, back = penalties or {}, back or set()
    rows = []
    for d, q in q_pos.items():
        q = float(q) if q is not None and not pd.isna(q) else np.nan
        pen = float(penalties.get(d, 0) or 0)
        last = d in back or np.isnan(q)
        # penalised cars go behind an unpenalised car on the same slot
        rows.append((1 if last else 0, (q if not np.isnan(q) else 1e9) + pen, pen > 0,
                     q if not np.isnan(q) else 1e9, d))
    rows.sort()
    return {r[-1]: i + 1 for i, r in enumerate(rows)}


def grid_rank(grid, race, tie) -> np.ndarray:
    """Rank within each race by grid slot, grid 0 (pit lane / no slot) last;
    ties (several cars on grid 0) by ``tie`` (lower first)."""
    g = np.asarray(grid, float)
    t = pd.DataFrame({"r": np.asarray(race), "g": np.where(g > 0, g, 10_000.0),
                      "t": np.asarray(tie, float), "i": np.arange(len(g))})
    t = t.sort_values(["r", "g", "t", "i"], kind="stable")
    t["rank"] = t.groupby("r").cumcount() + 1
    return t.sort_values("i")["rank"].to_numpy()


def regrid_features(X: pd.DataFrame, grid) -> pd.DataFrame:
    """The grid features (q_grid, q_grid_rank, q_grid_slot, q_pit_lane,
    q_grid_penalty, then q_pole, q_front_row, q_log_grid) for another grid.
    Several cars on grid 0 are ranked by their ELO strength (the official
    table breaks that tie by the finishing order, unknown before the race)."""
    X = X.copy()
    g = np.asarray(grid, float)
    rank = grid_rank(g, X["raceId"], X["elo_rank"])
    n = X["n"].to_numpy(float)
    X["q_grid"] = np.where(g > 0, g, np.nan)
    X["q_grid_rank"] = rank
    X["q_grid_slot"] = (rank - 1) / np.maximum(n - 1, 1)
    X["q_pit_lane"] = (g <= 0).astype(float)
    X["q_grid_penalty"] = X["q_grid"] - X["q_pos"]
    return rm.add_rank_columns(X)


ELO_OUT = {"p_dnf": "elo_p_dnf", "win": "elo_win", "podium": "elo_podium",
           "points": "elo_points", "exp_pos": "elo_exp_pos"}


def regrid_elo(X: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    """The ELO simulation's outputs among the features (they depend on the
    grid through the retirement chance's grid step), from ``elo`` (rows
    aligned with X)."""
    X = X.copy()
    for src, dst in ELO_OUT.items():
        X[dst] = elo[src].to_numpy(float)
    X["elo_p_dnf_rel"] = F.relative(X["elo_p_dnf"], X["raceId"])
    return X


def elo_simulation(fields: pd.DataFrame, stage: str = STAGE,
                   cfg: EloConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """ELO's prediction table for these fields, exactly as
    calibration.cached_predictions computes it (each race seeded by its
    raceId, so any subset of races gives the same numbers)."""
    p = cal.stage_dnf(fields, stage, cfg)
    t = cal.prediction_table(fields, cal.model_pred(fields, cfg, p_dnf=p),
                             cfg.finish_car_weight)
    t["p_dnf"] = p
    return t


def regrid_stage(base: rm.StageData, grid) -> rm.StageData:
    """A StageData with another grid: the ELO retirement chance and
    simulation, and every grid feature, recomputed for it."""
    f = base.fields.copy()
    f["grid"] = np.asarray(grid).astype(int)
    elo = elo_simulation(f, base.stage, base.cfg)
    X = regrid_elo(regrid_features(base.X, f["grid"]), elo)
    return replace(base, fields=f, elo=elo, X=X, p_dnf=elo["p_dnf"].to_numpy(float))


def subset_stage(base: rm.StageData, rows) -> rm.StageData:
    """Some races of a StageData (race_no renumbered 0, 1, ...)."""
    rows = np.asarray(rows)
    return replace(base, fields=rm.subset(base.fields, rows),
                   elo=base.elo[rows].reset_index(drop=True),
                   X=base.X[rows].reset_index(drop=True), p_dnf=np.asarray(base.p_dnf)[rows])


# ---------------------------------------------------------------------------
# The saved final models
# ---------------------------------------------------------------------------
@dataclass
class Models:
    order: rm.TreeModel
    temp: rm.Temperature
    hazard: dm.LogitDnf
    corr: float
    order_meta: dict
    dnf_meta: dict
    files: list = field(default_factory=list)

    @property
    def train(self) -> list:
        return self.order_meta.get("train", [])


def model_files(stage: str = STAGE, suffix: str = "") -> list[Path]:
    d = config.OUTPUT_DIR / "models"
    return [d / f"{ORDER}{suffix}_{stage}.json", d / f"{ORDER}{suffix}_{stage}.ubj",
            d / f"dnf_{DNF_MODEL}{suffix}_{stage}.json"]


def hazard_from_dict(d: dict) -> dm.LogitDnf:
    """A LogitDnf from its saved form (``to_dict``)."""
    p = d["params"]
    if tuple(d.get("edges", dm.EDGES)) != tuple(dm.EDGES):
        raise ValueError("the saved retirement model has other interval edges")
    m = dm.LogitDnf(p["terms"], p["lam"], hazard=p["kind"] != "logit",
                    competing=p["kind"] == "hazard_cr", indicators=p["indicators"],
                    clip=p["clip"])
    m.design = rm.Design(**d["design"])
    m.names = list(d["columns"])
    m.beta = {k: np.asarray(v, float) for k, v in d["beta"].items()}
    return m


def load_models(stage: str = STAGE, suffix: str = "") -> Models | None:
    """The final xgb + hazard models (None if a file is missing)."""
    files = model_files(stage, suffix)
    if not all(p.exists() for p in files):
        return None
    import xgboost as xgb
    om = json.loads(files[0].read_text())
    dmeta = json.loads(files[2].read_text())
    mp = om["model"]
    tm = rm.TreeModel(mp["kind"], mp["columns"], int(om.get("iterations") or mp["iterations"]),
                      mp["depth"], mp["lr"], mp["l2"], mp["loss"], mp["offset"],
                      min_child=mp["min_child"], subsample=mp["subsample"],
                      colsample=mp["colsample"], seed=mp["seed"])
    booster = xgb.Booster()
    booster.load_model(str(files[1]))
    tm.model = booster
    return Models(tm, rm.Temperature(**om["temperature"]), hazard_from_dict(dmeta["model"]),
                  float(dmeta["dnf_race_corr"]), om, dmeta, files)


def predict(base: rm.StageData, models: Models, n_sims: int = N_SIMS,
            seed: int | None = SEED) -> pd.DataFrame:
    """Every race of ``base`` (use subset_stage first) simulated with the
    models: S = t * score * 525 / ln 10 (top 3 places at t_top), P(DNF)
    from the hazard model, the models' race factor, cars in ELO's pre-race
    order. Returns the table in cached_predictions' columns."""
    score = models.order.predict(base)
    xm = models.temp.main(score)
    ddata = SimpleNamespace(X=dm.add_derived(base.X, base.stage), race_no=base.race_no)
    p = models.hazard.predict(ddata)
    temps = {int(y): models.temp for y in np.unique(base.year)}
    run = replace(base, p_dnf=p, cfg=replace(base.cfg, dnf_race_corr=models.corr))
    table, _ = rm.simulate_model(run, xm, temps, np.ones(len(base.fields), bool), n_sims, seed)
    return table


def read_table(stage: str = STAGE) -> tuple[pd.DataFrame | None, dict]:
    """The cached walk-forward table and its .json."""
    path = rm.table_path(TABLE, stage)
    meta = path.with_suffix(".json")
    info = json.loads(meta.read_text()) if meta.exists() else {}
    return (pd.read_parquet(path) if path.exists() else None), info


def trained_through(models: Models, table: pd.DataFrame | None, table_info: dict) -> dict | None:
    """The last race the final models were trained on: ``last_race`` in
    the model file, or else the last race of the walk-forward table written
    in the same training run (same data fingerprint)."""
    last = models.order_meta.get("last_race")
    if last:
        return last
    same = (table is not None and table_info.get("data")
            and table_info.get("data") == models.order_meta.get("data")
            == models.dnf_meta.get("data"))
    if not same:
        return None
    r = table.iloc[-1]
    return {"raceId": int(r["raceId"]), "year": int(r["year"]), "round": int(r["round"]),
            "name": r["name"]}


# ---------------------------------------------------------------------------
# The pending race: qualifying in, no result yet
# ---------------------------------------------------------------------------
def pending_race(raw: dict) -> dict | None:
    """The first race on the calendar after the latest one with results,
    if its qualifying is in the data (None otherwise)."""
    races = raw["races"]
    done = races[races["raceId"].isin(set(raw["results"]["raceId"]))]
    if done.empty:
        return None
    last = done.sort_values(["year", "round"]).iloc[-1]
    later = races[(races["year"] > last["year"])
                  | ((races["year"] == last["year"]) & (races["round"] > last["round"]))]
    if later.empty:
        return None
    r = later.sort_values(["year", "round"]).iloc[0]
    q = raw["qualifying"]
    if not (q["raceId"] == r["raceId"]).any():
        return None
    return {"raceId": int(r["raceId"]), "year": int(r["year"]), "round": int(r["round"]),
            "name": r["name"], "date": r.get("date"), "circuitId": r.get("circuitId")}


def pending_entries(raw: dict, race_id: int) -> pd.DataFrame:
    """The pending race's cars from its qualifying classification:
    driverId, constructorId, q_pos (NaN = no position), in qualifying order."""
    q = raw["qualifying"]
    q = q[q["raceId"] == race_id]
    e = (q.groupby("driverId", as_index=False)
          .agg(constructorId=("constructorId", "first"), q_pos=("position", "min")))
    return e.sort_values(["q_pos", "driverId"], na_position="last").reset_index(drop=True)


def _placeholder_results(race: dict, ent: pd.DataFrame, grid: dict, columns) -> pd.DataFrame:
    """Result rows for a race that hasn't been run: the cars and the grid
    only; every outcome missing."""
    out = pd.DataFrame({c: np.nan for c in columns}, index=range(len(ent)))
    out["raceId"] = race["raceId"]
    out["driverId"] = ent["driverId"].to_numpy()
    out["constructorId"] = ent["constructorId"].to_numpy()
    out["grid"] = [grid[d] for d in ent["driverId"]]
    out["positionOrder"] = np.arange(1, len(ent) + 1)
    return out


def pending_stage(race: dict, raw: dict, df: pd.DataFrame, engine, hist: pd.DataFrame,
                  grid: dict | None = None, cfg: EloConfig = DEFAULT_CONFIG,
                  fcfg=DEFAULT_FEATURES, timings: dict | None = None) -> rm.StageData:
    """The pending race as a one-race StageData (fields, ELO table,
    features), from data the app has after qualifying only:

      * ELO: ``engine`` (the engine after the latest race with results,
        not changed here) runs the race's qualifying pass; the ratings are
        read between the qualifying and race passes (the engine's
        ``after_quali`` hook), as calibration.build_fields does;
      * retirement counts over the races before it (``hist``);
      * features: features.build_all over the data plus placeholder result
        rows for the race (the cars and the grid; no outcome), so form and
        circuit features come from earlier races only, plus its qualifying;
      * ``grid``: {driverId: slot}; default the qualifying order.
    Columns starting y_ (the race's labels) are left empty."""
    import time
    t0 = time.perf_counter()
    lap = (lambda k: timings.__setitem__(k, round(time.perf_counter() - t0, 3))
           if timings is not None else None)
    rid, year, rnd = race["raceId"], race["year"], race["round"]
    ent = pending_entries(raw, rid)
    if grid is None:
        grid = penalised_grid(dict(zip(ent["driverId"], ent["q_pos"])))
    n = len(ent)

    # ELO after the qualifying pass.
    ph = pd.DataFrame({"raceId": rid, "driverId": ent["driverId"],
                       "constructorId": ent["constructorId"],
                       "grid": [grid[d] for d in ent["driverId"]],
                       "position": cfg.dnf_sentinel, "year": year, "round": rnd,
                       "name": race["name"], "quali_position": ent["q_pos"]})
    _, _, _, quali, result = prepare_races(ph, cfg)[0]
    eng = copy.deepcopy(engine)
    init = cfg.initial_elo
    for d, c in zip(result["driverId"], result["constructorId"]):
        eng.driver_elo.setdefault(d, init)
        eng.highest_driver.setdefault(d, init)
        eng.constructor_elo.setdefault(c, init)
        eng.highest_constructor.setdefault(c, init)
    snaps = []
    eng.process_ordered(year, rnd, quali, result, after_quali=lambda: snaps.append(
        _snapshot(eng, rid, year, rnd, quali, result, cfg.finish_car_weight)))
    lap("elo_replay")

    # Retirement counts (earlier races only) and the fields.
    hp = with_next_race(hist, ent[["driverId", "constructorId"]], rid, year, rnd)
    rel = dnf_rates(hp, cfg)
    rel["starts_before"] = hp.groupby("driverId").cumcount()
    rel = rel.iloc[len(hist):]
    f = snaps[0].merge(rel[KEYS + ["base_rate", "p_blend", "starts_before"]], on=KEYS, how="left")
    f["grid"] = f["driverId"].map(grid).astype(int)
    f = add_dnf_chance(f, cfg)
    f["name"] = race["name"]
    f["race_no"] = 0
    f["n"] = n
    f["dnf"] = np.int8(0)
    f["finish"] = 0
    f["points_positions"] = points_positions_for(year, season_points_positions(df, cfg))
    fields = f[cal.FIELD_COLUMNS].reset_index(drop=True)
    elo = elo_simulation(fields, STAGE, cfg)
    lap("elo_simulation")

    # Features: the data plus placeholder results for this race.
    raw_p = dict(raw)
    order = fields[["driverId"]].merge(ent, on="driverId", how="left")
    raw_p["results"] = pd.concat([raw["results"], _placeholder_results(
        race, order, grid, raw["results"].columns)], ignore_index=True)
    # Only this race's ELO columns: every ELO feature is per car (relative
    # within the race), so the other races' don't reach this race's rows.
    elo_rows = elo[KEYS + ["points_positions"] + list(F.ELO_COLUMNS)].rename(columns=F.ELO_COLUMNS)
    elo_rows.insert(3, "entry", elo_rows.groupby(KEYS).cumcount().to_numpy())
    elo_rows["_pred_row"] = np.arange(len(elo_rows))
    X = F.select_stage(F.build_all(raw_p, fcfg, cfg, elo_rows), STAGE)
    X = X[X["raceId"] == rid].reset_index(drop=True)
    if not np.array_equal(X["driverId"].to_numpy(), fields["driverId"].to_numpy()):
        raise ValueError("the pending race's features and fields rows differ")
    for c in X.columns:
        if c.startswith("y_"):
            X[c] = np.nan
    X = regrid_features(X, fields["grid"])
    lap("features")
    return rm.StageData(STAGE, fields, elo, X, elo["p_dnf"].to_numpy(float), cfg)
