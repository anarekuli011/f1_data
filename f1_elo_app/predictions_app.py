"""The app's Predictions and Calibration pages (drawn by app.py).

Predictions: one race's chances of every finishing position, from the race
simulation (f1elo/simulate.py), with one of two models:

  ELO   step 4's cached tables for past races (f1elo/calibration.py,
        output/race_predictions_<stage>.parquet); the next race simulated
        here (simulate.predict_next_race).
  ML    a finishing-order model + the hazard retirement model (steps
        6b-6c, f1elo/ml_predict.py): XGBoost after qualifying, the logit +
        CatBoost ensemble before. The cached walk-forward tables (2004 to
        the models' training end), the saved final models for races added
        since and for the next race (before qualifying on its entry list;
        after qualifying once its qualifying is in, with grid penalties the
        user can enter).

Every page reads predictions through ``load_predictions``, which returns the
standard table (one row per car: the inputs, P1 ... Pn, DNF, win, podium,
points, exp_pos, actual). The model behind it is looked up in ``SOURCES``.

Calibration: how far the predictions can be trusted, from the CSVs that
backtest_calibration.py (ELO) and backtest_ml_calibration.py (ML) write to
output/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_common import PALETTE, choice
from f1elo import calibration, config
from f1elo import ml_predict as mp
from f1elo import rank_models as rm
from f1elo.backtest import prepare_races
from f1elo.data_loader import build_race_frame, load_data, load_raw
from f1elo.reliability import entry_history, features, next_race_dnf_chances
from f1elo.simulate import DNF, KEYS, N_SIMS, predict_next_race
from f1elo.strength import add_names, next_race, ratings_now

CFG = config.DEFAULT_CONFIG
state = st.session_state

# Everything the predictions are built from; a change (the sidebar update)
# gives every cache below a new key.
DATA_FILES = [config.DATA_DIR / f for f in (config.RACES_CSV, config.RESULTS_CSV,
                                            config.DRIVERS_CSV, config.CONSTRUCTORS_CSV,
                                            config.QUALIFYING_CSV, config.SPRINT_RESULTS_CSV,
                                            config.LAP_TIMES_CSV, config.PIT_STOPS_CSV)]
STAGES = {"Before qualifying": "pre", "After qualifying": "post_quali"}
STAGE_TEXT = {"pre": "before qualifying (ratings before the weekend)",
              "post_quali": "after qualifying (ratings after that weekend's qualifying "
                            "pass, and the grid slot in the retirement chance)"}
# Retirement counts behind P(DNF) (f1elo/reliability.py).
COUNT_COLUMNS = ["base_rate", "team_dnfs", "team_entries", "driver_dnfs",
                 "driver_entries", "team_rate", "driver_rate", "p_blend"]
# The standard table: inputs, then the chances, then the result.
INPUT_COLUMNS = ["driver", "team", "driverId", "constructorId", "driver_elo",
                 "constructor_elo", "strength", "p_dnf", "elo_p_dnf", "grid", *COUNT_COLUMNS]
OUTCOME_COLUMNS = [DNF, "win", "podium", "points", "exp_pos", "actual"]
# Widget keys this module draws (app.py re-saves them every run so they
# survive while another view is shown).
STATE_KEYS = ("pred:mode", "pred:year", "pred:race", "pred:stage", "pred:driver",
              "pred:seat", "pred:new_driver", "pred:stage_next", "pred:model",
              "pred:compare", "cal:stage", "cal:period", "cal:predictor", "cal:model")
ELO_SOURCE = "ELO simulation"
ML_SOURCE = "ML"
MODEL_OPTIONS = {"ML": ML_SOURCE, "ELO": ELO_SOURCE}
ML_NAME = {"post_quali": "XGBoost finishing order + hazard retirement model",
           "pre": "logit + CatBoost finishing order + hazard retirement model"}
MODEL_HELP = {
    "post_quali": "ML: XGBoost finishing order + hazard retirement model (steps 6b-6c), "
                  "better than ELO on every score after qualifying. ELO: the rating "
                  "simulation.",
    "pre": "ML: the mean of a rank-ordered logit and CatBoost for the finishing order + "
           "the hazard retirement model (steps 6b-6c). Before qualifying it is only a "
           "little better than ELO (clearly on 2005-2022, not significantly on 2023+), so "
           "the two mostly agree. ELO: the rating simulation."}
# Retraining the app's ML models, per stage, and how long it takes.
RETRAIN = {"post_quali": ["py train_rank_models.py --stage post_quali --models xgb",
                          "py train_dnf_models.py --stage post_quali --models hazard",
                          "py backtest_ml_calibration.py --stage post_quali"],
           "pre": ["py train_rank_models.py --stage pre --models logit,catboost "
                   "--ensembles logit+catboost",
                   "py train_dnf_models.py --stage pre --models hazard",
                   "py backtest_ml_calibration.py --stage pre --build"]}
RETRAIN_TIME = {"post_quali": "about 12 minutes", "pre": "about 13 minutes"}
TRAIN_COMMANDS = "\n".join(RETRAIN["post_quali"] + RETRAIN["pre"])
TRAIN_TIME = "about 25 minutes for both stages"
MISSING_ML = ("The ML model files aren't in output/ (they aren't in git). Create them from "
              f"the f1_elo_app folder ({TRAIN_TIME}):")
HIGHLIGHT = "crimson"     # the actual result, in the heatmap and the bar chart


def data_mtimes() -> tuple:
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in DATA_FILES)


# -- shared data (read-only, one copy for every session) ----------------------
@st.cache_resource(max_entries=1, show_spinner="Loading the race data…")
def race_data(mtimes: tuple) -> dict:
    df = build_race_frame()
    hist = entry_history(df, CFG)
    return {"df": df, "raw": load_data(), "hist": hist, "rel": features(hist, CFG)}


@st.cache_resource(max_entries=1, show_spinner="Preparing every race for the engine replay…")
def prepared_races(mtimes: tuple) -> list:
    return prepare_races(race_data(mtimes)["df"], CFG)


@st.cache_resource(max_entries=2, show_spinner="Loading the predictions for every past race "
                   "(after new data this rebuilds them once: about 75 s)…")
def all_predictions(mtimes: tuple, stage: str) -> pd.DataFrame:
    return calibration.cached_predictions(stage, CFG, df=race_data(mtimes)["df"])


@st.cache_data(max_entries=4, show_spinner=False)
def past_races(mtimes: tuple) -> pd.DataFrame:
    """Races with predictions: raceId, year, round, name (Indy 500 excluded)."""
    p = all_predictions(mtimes, "pre")
    return p.drop_duplicates("raceId")[["raceId", "year", "round", "name"]].reset_index(drop=True)


@st.cache_data(max_entries=4, show_spinner=False)
def latest_entries(mtimes: tuple) -> list:
    """The latest race's entry list, (driverId, constructorId) per seat: the
    next race's default field (as in strength.next_race_strengths)."""
    result = prepared_races(mtimes)[-1][4]
    seats = result[["driverId", "constructorId"]].drop_duplicates("driverId")
    return [(int(d), int(c)) for d, c in zip(seats["driverId"], seats["constructorId"])]


# -- the standard prediction table ---------------------------------------------
def _standard(table: pd.DataFrame, n: int) -> pd.DataFrame:
    pcols = [f"P{i + 1}" for i in range(n)]
    out = table.reindex(columns=INPUT_COLUMNS + pcols + OUTCOME_COLUMNS).reset_index(drop=True)
    out["actual"] = [None if pd.isna(a) else str(a) for a in out["actual"]]
    return out


def _with_counts(table: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    """Add the retirement counts behind P(DNF), car by car (a 1950s driver in
    two cars of one make is matched in order)."""
    left = table.drop(columns=[c for c in COUNT_COLUMNS if c in table]).copy()
    right = rel[KEYS + COUNT_COLUMNS].copy()
    left["_n"] = left.groupby(KEYS, dropna=False).cumcount()
    right["_n"] = right.groupby(KEYS, dropna=False).cumcount()
    return left.merge(right, on=KEYS + ["_n"], how="left").drop(columns="_n")


def elo_simulation(mtimes: tuple, stage: str, race_id, entries, grid=None, mm=()) -> dict:
    """The ELO race simulation (steps 3-4). Past race: step 4's cached table.
    Next race (race_id None): simulated now, before qualifying on
    ``entries`` or the latest race's entry list; after qualifying (the
    pending race) on its qualifying entry list and ``grid``."""
    data = race_data(mtimes)
    if race_id is None and stage == "post_quali":
        return _next_table(mtimes, stage, grid, None, None)
    if race_id is None:
        ent = (None if entries is None
               else pd.DataFrame(list(entries), columns=["driverId", "constructorId"]))
        prepared = prepared_races(mtimes)
        t = predict_next_race(ent, df=data["df"], prepared=prepared, hist=data["hist"],
                              cfg=CFG, raw=data["raw"])
        latest_id, year, rnd, _, _ = prepared[-1]
        latest_name = data["df"].loc[data["df"]["raceId"] == latest_id, "name"].iloc[0]
        info = dict(t.attrs["race"], points_positions=t.attrs["points_positions"],
                    next=True, entries_from=f"{year} R{rnd} {latest_name}")
        return {"table": _standard(t, len(t)), "info": info}
    preds = all_predictions(mtimes, stage)
    t = calibration.race_table(preds, race_id)
    return _past(t, race_id, data)


def _past(t: pd.DataFrame, race_id, data: dict, **info) -> dict:
    """A past race's table (calibration.race_table form) with the retirement
    counts and names added, and its race info."""
    t = _with_counts(t, data["rel"][data["rel"]["raceId"] == race_id])
    t = add_names(t, data["raw"])
    races = data["raw"]["races"].set_index("raceId")
    first = t.iloc[0]
    info = {"raceId": int(race_id), "year": int(first["year"]), "round": int(first["round"]),
            "name": first["name"], "date": races["date"].get(race_id),
            "points_positions": int(first["points_positions"]), "next": False, **info}
    return {"table": _standard(t, int(first["n"])), "info": info}


# -- the ML models (after qualifying) ---------------------------------------------
class Unavailable(Exception):
    """No ML prediction for this race; the message says why (ELO is shown)."""


def model_mtimes() -> tuple:
    """Modification times of the ML tables and model files of both stages
    (a retrain gives the ML caches new keys)."""
    files = []
    for stage in ("post_quali", "pre"):
        path = rm.table_path(mp.table_name(stage), stage)
        files += [path, path.with_suffix(".json"), *mp.model_files(stage)]
    files += mp.model_files("post_quali", mp.PENDING_SUFFIX)
    return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in files)


@st.cache_resource(max_entries=4, show_spinner="Loading the ML models…")
def ml_models(mm: tuple, stage: str, suffix: str = "") -> mp.Models | None:
    return mp.load_models(stage, suffix)


@st.cache_resource(max_entries=2, show_spinner="Loading the ML predictions…")
def ml_table(mm: tuple, stage: str) -> dict:
    t, info = mp.read_table(stage)
    return {"table": t, "info": info, "ids": set() if t is None else set(t["raceId"])}


@st.cache_resource(max_entries=2, show_spinner="Building the features of every race (after "
                   "new data this takes about 2 minutes, once)…")
def ml_stage(mtimes: tuple, stage: str) -> rm.StageData:
    return rm.load_stage(stage)


@st.cache_resource(max_entries=1, show_spinner="Replaying the engine through the latest race…")
def engine_now(mtimes: tuple):
    return ratings_now(prepared=prepared_races(mtimes))[0]


@st.cache_resource(max_entries=1, show_spinner="Loading the lap and qualifying data…")
def feature_data(mtimes: tuple) -> dict:
    return load_raw()


@st.cache_data(max_entries=4, show_spinner=False)
def pending_info(mtimes: tuple) -> dict | None:
    """The next race if its qualifying is in the data but its result isn't:
    the race and its qualifying entries (driverId, constructorId, q_pos)."""
    raw = feature_data(mtimes)
    race = mp.pending_race(raw)
    if race is None:
        return None
    race = {k: (v.item() if hasattr(v, "item") else v) for k, v in race.items()}
    return {"race": race, "entries": mp.pending_entries(raw, race["raceId"])}


def _plain(d: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


@st.cache_resource(max_entries=8, show_spinner="Building the next race's features (about 2 s)…")
def next_stage_data(mtimes: tuple, stage: str, grid: tuple | None = None,
                    entries: tuple | None = None) -> rm.StageData:
    """The next race as a StageData: after qualifying from its qualifying
    (and ``grid``), before qualifying on ``entries`` (default: the latest
    race's entry list, as ELO's next-race prediction)."""
    data = race_data(mtimes)
    if stage == "post_quali":
        race = pending_info(mtimes)["race"]
        ent = None
    else:
        race = _plain(next_race(prepared_races(mtimes)))
        ent = pd.DataFrame(list(entries or latest_entries(mtimes)),
                           columns=["driverId", "constructorId"])
    return mp.pending_stage(race, feature_data(mtimes), data["df"], engine_now(mtimes),
                            data["hist"], dict(grid) if grid else None, CFG, stage=stage,
                            entries=ent)


@st.cache_data(max_entries=8, show_spinner=False)
def ml_status(mtimes: tuple, mm: tuple, stage: str) -> dict:
    """What the stage's ML models cover: the first season of the
    walk-forward table, the last race they were trained on, and the races
    since."""
    tab, models = ml_table(mm, stage), ml_models(mm, stage)
    out = {"table": tab["table"] is not None, "models": models is not None,
           "first": None, "through": None, "newer": 0}
    if tab["table"] is not None:
        out["first"] = int(tab["table"]["year"].min())
    if models is not None:
        out["through"] = mp.trained_through(models, tab["table"], tab["info"])
    if out["through"]:
        # Races with results, from the race frame (past_races would build
        # ELO's whole prediction cache after new data).
        races = race_data(mtimes)["df"].drop_duplicates("raceId")[["year", "round"]]
        t = out["through"]
        later = (races["year"] > t["year"]) | ((races["year"] == t["year"])
                                               & (races["round"] > t["round"]))
        out["newer"] = int(later.sum())
    return out


def _elo_dnf(t: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    """ELO's P(DNF) for the same cars, next to the ML model's (elo_p_dnf)."""
    m = elo.drop_duplicates("driverId").set_index("driverId")["p_dnf"]
    return t.assign(elo_p_dnf=t["driverId"].map(m).to_numpy(float))


def _next_table(mtimes: tuple, stage: str, grid, entries, models: mp.Models | None) -> dict:
    """The next race with the ML models or, ``models`` None, ELO (after
    qualifying only: before qualifying ELO's next race is
    simulate.predict_next_race)."""
    data = race_data(mtimes)
    if stage == "post_quali" and pending_info(mtimes) is None:
        raise Unavailable("The next race's qualifying isn't in the data yet.")
    try:
        sd = next_stage_data(mtimes, stage, grid, entries)
    except ValueError as exc:
        raise Unavailable(f"No ML prediction for the next race: {exc}. Showing ELO.") from exc
    race = _plain(sd.fields.iloc[0][["raceId", "year", "round", "name"]].to_dict())
    t = mp.predict(sd, models) if models is not None else sd.elo
    t = _elo_dnf(calibration.race_table(t, race["raceId"]), sd.elo)
    rel = next_race_dnf_chances(sd.fields[["driverId", "constructorId"]], hist=data["hist"],
                                cfg=CFG, race_id=race["raceId"], year=race["year"],
                                rnd=race["round"])
    t = add_names(_with_counts(t, rel), data["raw"])
    dates = data["raw"]["races"].set_index("raceId")["date"]
    info = {**race, "date": dates.get(race["raceId"]),
            "points_positions": int(t["points_positions"].iloc[0]), "next": True,
            "kind": "next", "grid_changed": bool(grid)}
    if stage == "pre":
        latest_id, year, rnd, _, _ = prepared_races(mtimes)[-1]
        latest_name = data["df"].loc[data["df"]["raceId"] == latest_id, "name"].iloc[0]
        info["entries_from"] = f"{year} R{rnd} {latest_name}"
    out = _standard(t, len(t))
    out["actual"] = None
    return {"table": out, "info": info}


def ml_simulation(mtimes: tuple, stage: str, race_id, entries, grid=None, mm=()) -> dict:
    """The stage's ML models (ml_predict.CHOSEN)."""
    suffix = mp.PENDING_SUFFIX if (race_id is None and stage == "post_quali") else ""
    if race_id is None:
        models = ml_models(mm, stage, suffix)
        if models is None:
            raise Unavailable(MISSING_ML)
        return _next_table(mtimes, stage, grid, entries, models)
    data = race_data(mtimes)
    tab = ml_table(mm, stage)
    if tab["table"] is None:
        raise Unavailable(MISSING_ML)
    elo = calibration.race_table(all_predictions(mtimes, stage), race_id)
    if race_id in tab["ids"]:
        t = calibration.race_table(tab["table"], race_id)
        return _past(_elo_dnf(t, elo), race_id, data, kind="walk-forward")
    status = ml_status(mtimes, mm, stage)
    year, rnd = int(elo["year"].iloc[0]), int(elo["round"].iloc[0])
    through = status["through"]
    if status["first"] and year < status["first"]:
        raise Unavailable(f"The ML predictions start in {status['first']}: the walk-forward "
                          "needs earlier seasons to train on. Showing ELO.")
    models = ml_models(mm, stage)
    if models is None or through is None:
        raise Unavailable(MISSING_ML if models is None else
                          "This race isn't in the ML table and the models' training end "
                          "is unknown. Showing ELO.")
    if (year, rnd) <= (through["year"], through["round"]):
        raise Unavailable("This race isn't in the ML table although the models were trained "
                          "past it. Showing ELO.")
    base = ml_stage(mtimes, stage)
    rows = (base.fields["raceId"] == race_id).to_numpy()
    t = mp.predict(mp.subset_stage(base, rows), models)
    t = _elo_dnf(calibration.race_table(t, race_id), elo)
    return _past(t, race_id, data, kind="final")


# Model sources: each returns {"table": the standard table, "info": the race}.
SOURCES = {ELO_SOURCE: elo_simulation, ML_SOURCE: ml_simulation}


@st.cache_data(max_entries=64, show_spinner="Simulating the race (10,000 times)…")
def load_predictions(mtimes: tuple, stage: str, race_id=None, entries=None,
                     source: str = ELO_SOURCE, grid=None, mm: tuple = ()) -> dict:
    """One race's standard table and race info. ``race_id`` None = the next
    race (after qualifying: the pending race); ``entries``: a changed entry
    list for it before qualifying, as a tuple of (driverId, constructorId);
    ``grid``: its grid after qualifying, ((driverId, slot), ...), None = the
    qualifying order; ``mm``: model_mtimes(). If the ML model can't predict
    the race, ELO's prediction comes back with info["fallback"] saying why."""
    fallback = None
    try:
        table = SOURCES[source](mtimes, stage, race_id, entries, grid, mm)
    except Unavailable as exc:
        if source == ELO_SOURCE:
            raise
        fallback, source = str(exc), ELO_SOURCE
        table = SOURCES[source](mtimes, stage, race_id, entries, grid, mm)
    table["info"].update(stage=stage, n_sims=N_SIMS, source=source, fallback=fallback)
    table["info"].setdefault("kind", "elo")
    return table


# -- formatting ----------------------------------------------------------------
def pct(x) -> str:
    """A chance as a percentage, never a misleading 0.0% or 100.0%."""
    if x is None or pd.isna(x):
        return "–"
    if x < 0.0005:
        return "<0.1%"
    if x > 0.9995:
        return ">99.9%"
    return f"{np.round(100 * x, 1):.1f}%"      # rounded as predict_race.py does


def full_height(rows: int) -> int:
    """Table height in pixels that shows every row without scrolling."""
    return 35 * (rows + 1) + 3


def dedupe(names) -> list:
    """Unique labels (a 1950s driver could drive two cars in one race)."""
    seen: dict = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    return out


# -- Predictions: sidebar --------------------------------------------------------
def sidebar() -> dict:
    """Race, stage and model pickers. Returns the selection."""
    mtimes = data_mtimes()
    mm = model_mtimes()
    st.header("Race")
    pend = pending_info(mtimes)
    next_label = ("Next race" if pend is None
                  else f"Next race ({pend['race']['name'].replace(' Grand Prix', ' GP')})")
    mode = choice("Race", ["Next race", "Past race"], "pred:mode",
                  label_visibility="collapsed", format_func=lambda m: next_label
                  if m == "Next race" else m)
    race_id = None
    if mode == "Past race":
        races = past_races(mtimes)
        years = sorted(races["year"].unique(), reverse=True)
        if state.get("pred:year") not in years:
            state["pred:year"] = years[0]
        year = st.selectbox("Season", years, key="pred:year")
        in_year = races[races["year"] == year]
        label = dict(zip(in_year["raceId"], "R" + in_year["round"].astype(str)
                         + " · " + in_year["name"]))
        options = in_year["raceId"].tolist()
        if state.get("pred:race") not in options:
            state["pred:race"] = options[-1]          # the season's latest race
        race_id = st.selectbox("Round", options, format_func=label.get, key="pred:race")

    st.header("Stage")
    is_next = race_id is None
    stage_help = ("Before qualifying: the ratings going into the weekend. After "
                  "qualifying: that weekend's qualifying and grid are known too.")
    if is_next and pend is None:
        # A fixed, disabled copy; the past-race choice is kept for later.
        st.segmented_control("Stage", list(STAGES), default=list(STAGES)[0], disabled=True,
                             key="pred:stage_fixed", label_visibility="collapsed",
                             help=stage_help)
        st.caption("The next race is predicted before qualifying only until its qualifying "
                   "is in the data (the sidebar's \"Check for new races\" fetches it).")
        stage = "pre"
    else:
        stage = STAGES[choice("Stage", list(STAGES), "pred:stage_next" if is_next
                              else "pred:stage", label_visibility="collapsed",
                              help=stage_help)]
        if is_next:
            st.caption(f"{pend['race']['name']}: qualifying is in, the race isn't.")

    st.header("Model")
    source = MODEL_OPTIONS[choice("Model", list(MODEL_OPTIONS), "pred:model",
                                  label_visibility="collapsed", help=MODEL_HELP[stage])]
    compare = st.toggle("Compare with the other model", key="pred:compare",
                        help="Adds a table of both models' win, podium, points and "
                             "DNF chances for this race, with the differences.")
    ml_caption(mtimes, mm, stage)
    return {"race_id": race_id, "stage": stage, "mtimes": mtimes, "mm": mm,
            "source": source, "compare": compare}


def ml_caption(mtimes: tuple, mm: tuple, stage: str) -> None:
    """Which races the stage's ML models cover, and whether they need
    retraining."""
    s = ml_status(mtimes, mm, stage)
    if not (s["table"] and s["models"]):
        st.caption("ML model files missing: ELO is shown (see the page for the commands).")
        return
    t = s["through"]
    if t is None:
        st.caption(f"ML: walk-forward predictions from {s['first']}; training end unknown.")
        return
    trained = f"{t['year']} R{t['round']}"
    msg = (f"ML: walk-forward predictions {s['first']}–{trained}; trained through "
           f"{trained} ({t['name'].replace(' Grand Prix', ' GP')}).")
    if s["newer"]:
        msg += (f" **{s['newer']} newer race{'s' if s['newer'] > 1 else ''}** "
                "predicted by the final models (still out of sample).")
    st.caption(msg)
    if s["newer"]:
        with st.popover("How to retrain", width="stretch"):
            st.caption(f"From the f1_elo_app folder ({RETRAIN_TIME[stage]}); the newer races "
                       "then join the walk-forward table:")
            st.code("\n".join(RETRAIN[stage]), language="powershell")


def grid_editor(mtimes: tuple) -> tuple | None:
    """Grid penalties for the pending race. Returns ((driverId, slot), ...)
    or None (the qualifying order)."""
    pend = pending_info(mtimes)
    ent = pend["entries"]
    names = race_data(mtimes)["raw"]["drivers"].set_index("driverId")
    label = {d: f"{names.at[d, 'forename']} {names.at[d, 'surname']}" if d in names.index
             else str(d) for d in ent["driverId"]}
    key = f"pred:penalties:{pend['race']['raceId']}"
    base = pd.DataFrame({"Driver": [label[d] for d in ent["driverId"]],
                         "Qualified": [None if pd.isna(q) else int(q) for q in ent["q_pos"]],
                         "Places dropped": 0, "Back of grid / pit lane": False})
    edits = (state.get(key) or {}).get("edited_rows", {})
    n_set = sum(1 for e in edits.values()
                if (e.get("Places dropped") or 0) > 0 or e.get("Back of grid / pit lane"))
    with st.popover(f"Grid penalties{f' ({n_set} set)' if n_set else ''}"):
        st.caption("The official grid is only published with the race result, so the "
                   "grid is the qualifying order. Enter any known grid penalties: places "
                   "dropped, or a start from the back of the grid or the pit lane. The "
                   "other cars move up.")
        edited = st.data_editor(
            base, hide_index=True, key=key,
            disabled=["Driver", "Qualified"], width="stretch",
            column_config={"Places dropped": st.column_config.NumberColumn(
                min_value=0, max_value=40, step=1)})
    pen = {d: int(p) for d, p in zip(ent["driverId"], edited["Places dropped"].fillna(0))
           if p and p > 0}
    back = {d for d, b in zip(ent["driverId"], edited["Back of grid / pit lane"]) if b}
    if not pen and not back:
        return None
    g = mp.penalised_grid(dict(zip(ent["driverId"], ent["q_pos"])), pen, back)
    return tuple(sorted((int(d), int(s)) for d, s in g.items()))


# -- Predictions: page -------------------------------------------------------------
def _swap_seat(seats, driver_labels):
    seat, new = state.get("pred:seat"), state.get("pred:new_driver")
    if seat is None or new is None:
        return
    swaps = dict(state.get("pred:swaps", {}))
    current = [swaps.get(i, d) for i, (d, _) in enumerate(seats)]
    if new in current and current.index(new) != seat:
        state["pred:swap_msg"] = (f"{driver_labels.get(new, new)} already has a seat; "
                                  "change that seat first.")
        return
    if new == seats[seat][0]:
        swaps.pop(seat, None)
    else:
        swaps[seat] = new
    state["pred:swaps"] = swaps
    state["pred:new_driver"] = None
    state.pop("pred:swap_msg", None)


def _reset_seats():
    state["pred:swaps"] = {}
    state.pop("pred:swap_msg", None)


def entry_list_editor(mtimes, driver_labels, team_names) -> tuple | None:
    """The next race's seats, with any swaps. Returns the entries to pass to
    load_predictions (None = the latest race's list, unchanged)."""
    seats = latest_entries(mtimes)
    swaps = {s: d for s, d in state.get("pred:swaps", {}).items() if s < len(seats)}
    current = [(swaps.get(i, d), c) for i, (d, c) in enumerate(seats)]
    with st.popover(f"Change a seat{f' ({len(swaps)} changed)' if swaps else ''}"):
        st.caption("The field is copied from the latest race. Put a different driver "
                   "in a seat: they race with that car's rating and their own driver "
                   "rating and retirement record (a driver new to the data can't be "
                   "picked).")
        st.selectbox("Seat", range(len(seats)), key="pred:seat",
                     format_func=lambda i: f"{team_names.get(current[i][1], current[i][1])} · "
                                           f"{driver_labels.get(current[i][0], current[i][0])}")
        st.selectbox("Driver", list(driver_labels), format_func=driver_labels.get,
                     index=None, placeholder="Type a name…", key="pred:new_driver")
        left, right = st.columns(2)
        left.button("Put in this seat", on_click=_swap_seat, args=(seats, driver_labels),
                    disabled=state.get("pred:new_driver") is None, width="stretch")
        right.button("Reset all seats", on_click=_reset_seats, disabled=not swaps,
                     width="stretch")
        if "pred:swap_msg" in state:
            st.warning(state["pred:swap_msg"])
        if swaps:
            st.caption("Changed: " + "; ".join(
                f"{team_names.get(seats[s][1], seats[s][1])}: "
                f"{driver_labels.get(seats[s][0], seats[s][0])} → "
                f"{driver_labels.get(d, d)}" for s, d in sorted(swaps.items())))
    return tuple(current) if swaps else None


def finish_summary(t: pd.DataFrame) -> pd.DataFrame:
    """Per car, from its chances of P1 ... Pn and DNF (rows sum to 1):

      projected   the predicted finishing order 1 ... n: cars ranked by their
                  average position over every simulated race, a retirement
                  counted behind all the finishers (ties by win chance)
      likely      the middle half of the simulated outcomes: from the 25th
                  to the 75th percentile, e.g. "P2–P5" ("DNF" past the
                  finishing places)
      range80     the same from the 10th to the 90th percentile
    Positions are counted among the cars that finish, as everywhere."""
    n = sum(c.startswith("P") and c[1:].isdigit() for c in t.columns)
    P = t[[f"P{i + 1}" for i in range(n)] + [DNF]].to_numpy(float)
    cum = np.cumsum(P, axis=1)
    labels = np.array([f"P{i + 1}" for i in range(n)] + [DNF])

    def quantile(q):
        return labels[np.minimum((cum < q - 1e-9).sum(axis=1), n)]

    def span(lo, hi):
        a, b = quantile(lo), quantile(hi)
        return [x if x == y else f"{x}–{y}" for x, y in zip(a, b)]

    avg = (P * np.arange(1, n + 2)).sum(axis=1)
    order = np.lexsort((-t["win"].to_numpy(float), avg))
    projected = np.empty(len(t), int)
    projected[order] = np.arange(1, len(t) + 1)
    return pd.DataFrame({"projected": projected, "likely": span(0.25, 0.75),
                         "range80": span(0.10, 0.90)}, index=t.index)


def main_table(t: pd.DataFrame, info: dict, past: bool) -> None:
    pts = info["points_positions"]
    points_col = f"Points (top {pts})"
    fs = finish_summary(t)
    show = pd.DataFrame({"Projected": fs["projected"].map(lambda k: f"P{k}"),
                         "Driver": t["driver"], "Team": t["team"], "Win": t["win"],
                         "Podium": t["podium"], points_col: t["points"], "DNF": t[DNF],
                         "Likely finish": fs["likely"]})
    if past:
        show["Actual"] = t["actual"]
    chances = ["Win", "Podium", points_col, "DNF"]
    styler = show.style.format(pct, subset=chances)
    if past:
        styler = styler.map(lambda a: "background-color: rgba(220, 20, 60, 0.14); "
                                      "font-weight: 600", subset=["Actual"])
    sims = f"{info['n_sims']:,}"
    help_ = {
        "Win": "The chance of winning, computed exactly for each simulated set of "
               "finishers (less noise than counting the simulated wins, which the "
               "heatmap's P1 shows).",
        "Podium": f"Share of the {sims} simulated races finishing in the top 3.",
        points_col: f"Share of the simulated races finishing in the top {pts}: this "
                    "season's scoring places (5 in the 1950s, 6 in 1960-2002, 8 in "
                    "2003-09, 10 since 2010).",
        "DNF": "Share of the simulated races not finishing. The chance that went in "
               "(P(DNF)) is under Inputs.",
        "Projected": "The predicted finishing order: cars ranked by their average "
                     f"position over the {sims} simulated races, a retirement counted "
                     "behind every finisher. The single best guess at the order; that "
                     "exact order almost never happens.",
        "Likely finish": "The middle half of the simulated outcomes: a quarter of the "
                         "time the car does better than the first place shown, a quarter "
                         "of the time worse than the second (retirements included, as "
                         "DNF). The one-driver section below has the wider 80% range.",
        "Actual": "What happened: the classified place (counted among the classified "
                  "cars) or DNF.",
    }
    st.dataframe(styler, hide_index=True, width="stretch", height=full_height(len(show)),
                 column_config={c: st.column_config.Column(help=h) for c, h in help_.items()})


def inputs_table(t: pd.DataFrame, stage: str, ml: bool = False) -> None:
    w = CFG.finish_car_weight
    strength = "Strength (ML)" if ml else f"Strength (D + {w:g}·C)"
    show = pd.DataFrame({
        "Driver": t["driver"], "Team": t["team"],
        "D (driver)": t["driver_elo"].round(), "C (car)": t["constructor_elo"].round(),
        strength: t["strength"].round(), "P(DNF)": t["p_dnf"],
        "Team DNFs / entries": [f"{d:.0f} / {n:.0f}" for d, n in
                                zip(t["team_dnfs"], t["team_entries"])],
        "Driver DNFs / entries": [f"{d:.0f} / {n:.0f}" for d, n in
                                  zip(t["driver_dnfs"], t["driver_entries"])],
        "Era DNF rate": t["base_rate"],
    })
    chances = ["P(DNF)", "Era DNF rate"]
    if ml:
        show.insert(show.columns.get_loc("P(DNF)") + 1, "P(DNF), ELO", t["elo_p_dnf"])
        chances.append("P(DNF), ELO")
    if stage == "post_quali":
        show.insert(2, "Grid", t["grid"].map(lambda g: "pit lane" if g == 0 else f"P{g:.0f}"))
    styler = show.style.format(pct, subset=chances).format(
        "{:.0f}", subset=["D (driver)", "C (car)", strength])
    col_help = {
        "D (driver)": st.column_config.Column(help="The driver's ELO rating going into "
                                                   "the race (after qualifying, at that stage)."),
        "C (car)": st.column_config.Column(help="The constructor's ELO rating at the same moment."),
        strength: st.column_config.Column(
            help=("The ML model's strength, in the same rating points as ELO's: "
                  "S = t × the model's score × 525 / ln 10, the temperature t fitted on earlier "
                  "seasons. A higher strength finishes ahead more often." if ml else
                  "What the finishing order is drawn from (Plackett-Luce): a higher "
                  "strength finishes ahead more often.")),
        "P(DNF)": st.column_config.Column(
            help=("The hazard model's chance of not finishing, the one that went into the "
                  "simulation." if ml else
                  "The chance of not finishing that went into the simulation.")),
        "P(DNF), ELO": st.column_config.Column(
            help="ELO's retirement model's chance for the same car, for comparison."),
        "Team DNFs / entries": st.column_config.Column(
            help=f"Retirements over the team's last {CFG.dnf_team_races} races, all its cars."),
        "Driver DNFs / entries": st.column_config.Column(
            help=f"Retirements over the driver's last {CFG.dnf_driver_races} races."),
        "Era DNF rate": st.column_config.Column(
            help=f"Share of all entries that retired over the last {CFG.dnf_base_races} races."),
        "Grid": st.column_config.Column(
            help="The starting grid: the official one for a race that has been run; for "
                 "the next race, the qualifying order with any penalties entered."),
    }
    st.dataframe(styler, hide_index=True, width="stretch", height=full_height(len(show)),
                 column_config=col_help)


def heatmap(t: pd.DataFrame, past: bool) -> None:
    n = sum(c.startswith("P") and c[1:].isdigit() for c in t.columns)
    cols = [f"P{i + 1}" for i in range(n)] + [DNF]
    z = t[cols].to_numpy(float)
    names = dedupe(t["driver"])
    whole = np.floor(100 * z + 0.5).astype(int)         # rounded half up
    text = np.where(whole >= 1, whole.astype(str), "")
    hover = np.vectorize(pct)(z)
    fig = go.Figure(go.Heatmap(
        z=100 * z, x=cols, y=names, text=text, texttemplate="%{text}",
        customdata=hover, colorscale="Blues", zmin=0,
        hovertemplate="<b>%{y}</b> · %{x}: %{customdata}<extra></extra>",
        colorbar=dict(title="%", thickness=12), xgap=1, ygap=1))
    if past:
        for i, a in enumerate(t["actual"]):
            if a is None:
                continue
            j = n if a == DNF else int(a) - 1
            fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                          line=dict(color=HIGHLIGHT, width=2.5))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(side="top", title=None)
    fig.update_layout(height=120 + 24 * len(t), margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")


def driver_chart(row: pd.Series, n: int, past: bool) -> None:
    cols = [f"P{i + 1}" for i in range(n)] + [DNF]
    vals = row[cols].to_numpy(float)
    colors = [PALETTE[0]] * n + ["#8c8c8c"]
    line_w = [0] * (n + 1)
    actual = row["actual"] if past else None
    if actual is not None:
        j = n if actual == DNF else int(actual) - 1
        line_w[j] = 3
    fig = go.Figure(go.Bar(
        x=cols, y=100 * vals, marker=dict(color=colors, line=dict(color=HIGHLIGHT, width=line_w)),
        text=[pct(v) if v >= 0.01 else "" for v in vals], textposition="outside",
        textfont=dict(size=11), cliponaxis=False,
        customdata=[pct(v) for v in vals],
        hovertemplate="%{x}: %{customdata}<extra></extra>"))
    if actual is not None:
        fig.add_annotation(x=cols[j], y=100 * vals[j], text="actual", showarrow=True,
                           arrowhead=0, ay=-48, font=dict(color=HIGHLIGHT))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="chance (%)", xaxis_title=None, bargap=0.25,
                      xaxis=dict(type="category"))
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch")


def dnf_story(row: pd.Series, stage: str, ml: bool = False) -> None:
    """Why this P(DNF): the counts it was built from, next to the era rate
    (ML: what the hazard model uses, then ELO's chance from those counts)."""
    base = row["base_rate"]
    elo_p = row["elo_p_dnf"] if ml else row["p_dnf"]
    td, tn, dd, dn = (row[c] for c in ("team_dnfs", "team_entries",
                                       "driver_dnfs", "driver_entries"))
    team = (f"**{td:.0f} DNFs in the team's last {tn:.0f} entries** ({pct(td / tn)}; "
            f"its last {CFG.dnf_team_races} races, all its cars)" if tn
            else "no earlier entries for this team (the era rate is used)")
    driver = (f"**{dd:.0f} in the driver's last {dn:.0f} entries**, blended with "
              f"{CFG.dnf_driver_shrink:g} entries' worth of the era rate → "
              f"{pct(row['driver_rate'])}" if dn
              else "no earlier entries for this driver (the era rate is used)")
    wd = CFG.dnf_driver_weight
    last = ("then the ratings (a stronger car and driver than the field's average "
            "retire a little less)")
    grid = row["grid"]
    slot = "the pit lane" if grid == 0 else f"P{grid:.0f}"
    if stage == "post_quali":
        last += f" and the grid slot ({slot}; the front of the grid retires less)"
    lines = [f"- Era rate: **{pct(base)}** of all entries retired over the last "
             f"{CFG.dnf_base_races} races",
             f"- Team: {team}",
             f"- Driver: {driver}",
             f"- Blend: {1 - wd:g} × team + {wd:g} × driver = {pct(row['p_blend'])}, "
             f"{last} → **{pct(elo_p)}**"]
    if not ml:
        st.markdown(f"**Why P(DNF) = {pct(row['p_dnf'])}**\n" + "\n".join(lines))
        return
    st.markdown(
        f"**Why P(DNF) = {pct(row['p_dnf'])}** (ML hazard model)\n\n"
        "The race is split into lap 1 and four quarters of race distance, with a chance "
        "of retiring in each for a car still running. Those come from ELO's retirement "
        "chance (below), the era's level, the team's and driver's records, the circuit's "
        "lap-1 and retirement history and the ratings"
        + (f", and the grid slot ({slot}: the front of the grid retires less, most of all "
           "on lap 1)" if stage == "post_quali" else "") + ".\n\n"
        f"ELO's retirement model gives **{pct(elo_p)}**:\n" + "\n".join(lines))


def model_text(info: dict) -> str:
    """Which model made the numbers, and how (out of sample)."""
    if info["source"] == ELO_SOURCE:
        return "**Model: ELO** rating simulation (steps 3-4)."
    out = (f"**Model: ML**, {ML_NAME[info['stage']]} (steps 6b-6c), in the same race "
           "simulation. ")
    kind = info.get("kind")
    if kind == "walk-forward":
        out += (f"Walk-forward prediction: the models were trained on races up to "
                f"{info['year'] - 1} only.")
    elif kind == "final":
        s = ml_status(info["mtimes"], info["mm"], info["stage"])["through"]
        out += (f"Predicted by the final models, trained through {s['year']} R{s['round']}; "
                "this race came later, so it's still out of sample. It joins the "
                "walk-forward table at the next retrain.")
    elif kind == "next":
        out += ("The race hasn't been run: the features come from earlier races"
                + (" and this weekend's qualifying." if info["stage"] == "post_quali" else "."))
    return out


def compare_table(t: pd.DataFrame, other: pd.DataFrame, ml_first: bool) -> None:
    """Both models' chances for the same race, and ML minus ELO."""
    ml, elo = (t, other) if ml_first else (other, t)
    m = ml[["driverId", "driver", "team"]].copy()
    cols = {"win": "Win", "podium": "Podium", "points": "Points", DNF: "DNF"}
    e = elo.drop_duplicates("driverId").set_index("driverId")
    fmt = {}
    for c, label in cols.items():
        a = ml[c].to_numpy(float)
        b = m["driverId"].map(e[c]).to_numpy(float)
        m[f"{label} ML"], m[f"{label} ELO"], m[f"{label} Δ"] = a, b, 100 * (a - b)
        fmt[f"{label} Δ"] = "{:+.1f}"
    show = m.drop(columns="driverId").rename(columns={"driver": "Driver", "team": "Team"})
    pcols = [c for c in show.columns if c.endswith(" ML") or c.endswith(" ELO")]
    def shade(v):
        if pd.isna(v) or abs(v) < 0.5:
            return ""
        a = min(abs(v) / 15, 1) * 0.35
        return (f"background-color: rgba(46, 145, 229, {a:.2f})" if v > 0
                else f"background-color: rgba(220, 20, 60, {a:.2f})")
    styler = show.style.format({**{c: pct for c in pcols}, **fmt}).map(shade, subset=list(fmt))
    st.dataframe(styler, hide_index=True, width="stretch", height=full_height(len(show)))
    st.caption("Δ = ML minus ELO, in percentage points (blue: ML higher, red: ELO "
               "higher). Both models: 10,000 simulated races with the same seed.")


def page(sel: dict, driver_labels: dict) -> None:
    mtimes, stage, race_id = sel["mtimes"], sel["stage"], sel["race_id"]
    mm, source = sel["mm"], sel["source"]
    entries = grid = None
    team_names = (race_data(mtimes)["raw"]["constructors"]
                  .set_index("constructorId")["name"].to_dict())
    st.title("Race predictions")
    if race_id is None and stage == "pre":
        entries = entry_list_editor(mtimes, driver_labels, team_names)
    elif race_id is None:
        grid = grid_editor(mtimes)
    try:
        res = load_predictions(mtimes, stage, race_id, entries, source, grid, mm)
    except Exception as exc:          # missing data, a cache that can't be built
        st.error(f"Couldn't build the predictions: {exc}")
        st.stop()
    t, info = res["table"], dict(res["info"], mtimes=mtimes, mm=mm)
    # Rows in the projected finishing order (the heatmap and pickers too).
    fs = finish_summary(t)
    t = t.iloc[np.argsort(fs["projected"].to_numpy(), kind="stable")].reset_index(drop=True)
    fs = finish_summary(t)
    past = not info["next"]
    ml = info["source"] == ML_SOURCE

    when = f" · {info['date']}" if info.get("date") else ""
    name = info.get("name") or f"round {info['round']}"
    st.subheader(f"{info['year']} · R{info['round']} · {name}{when}"
                 + ("" if past else " (next race)"))
    if info.get("fallback"):
        st.info(info["fallback"])
        if info["fallback"] == MISSING_ML:
            st.code(TRAIN_COMMANDS, language="powershell")
    st.caption(model_text(info))
    caveats = [f"Stage: {STAGE_TEXT[stage]}", f"{info['n_sims']:,} simulated races"]
    caveats.append("no weather or sprints in the model" if ml
                   else "no weather, sprints or grid penalties in the model")
    if not past and stage == "pre":
        caveats.append(f"entry list copied from the latest race ({info['entries_from']})"
                       + (", with the seats changed above" if entries else ""))
    elif not past:
        caveats.append("entry list from qualifying; grid = the qualifying order"
                       + (", with the penalties entered above" if grid else
                          " (the official grid, with penalties, comes with the result)"))
    st.caption(" · ".join(caveats) + ". Points % is the most trustworthy number, then "
               "podium %, then win % (see the Calibration view).")

    main_table(t, info, past)
    if sel.get("compare"):
        other_src = ELO_SOURCE if ml else ML_SOURCE
        other = load_predictions(mtimes, stage, race_id, entries, other_src, grid, mm)
        st.subheader("ML vs ELO")
        if other["info"]["source"] == info["source"]:
            st.caption("Only one model can predict this race: " + (other["info"]["fallback"]
                                                                   or ""))
        else:
            compare_table(t, other["table"], ml)
    with st.expander("Inputs: ratings, strength and retirement chance"):
        inputs_table(t, stage, ml)
        if ml:
            what = ("ELO's own chances, recent race pace and form, the circuit's history, "
                    "the qualifying gaps and the grid" if stage == "post_quali" else
                    "recent race pace and form, the driver's and car's ratings separately")
            st.caption(f"D and C are the ELO ratings (features of the ML model, with {what}). "
                       "The finishing order of the cars that finish is drawn from the ML "
                       "strengths, the first 3 places on a sharper temperature. Retirements "
                       "are drawn first, each car with the hazard model's P(DNF) and a shared "
                       "race factor (0.05). The DNF counts are the records both retirement "
                       "models start from.")
        else:
            st.caption(f"Strength = D + {CFG.finish_car_weight:g}·C. The finishing order of "
                       "the cars that finish is drawn from the strengths; the first "
                       f"{CFG.finish_top_places} places on a sharper scale "
                       f"({CFG.finish_top_scale:g}) than the rest ({CFG.finish_scale:g}). "
                       "Retirements are drawn first, each car with its P(DNF) and a shared "
                       f"race factor ({CFG.dnf_race_corr:g}).")

    st.subheader("Every position")
    heatmap(t, past)
    st.caption("Chance of each finishing position (%), plus DNF; blank = under 0.5%. "
               "Hover for the exact share." + (" Outlined: what happened." if past else ""))

    st.subheader("One driver")
    ids = t["driverId"].tolist()
    if state.get("pred:driver") not in ids:
        state["pred:driver"] = ids[0]
    names = dict(zip(ids, t["driver"]))
    did = st.selectbox("Driver", ids, format_func=names.get, key="pred:driver")
    row = t.iloc[ids.index(did)]
    left, right = st.columns([3, 2], gap="large")
    with left:
        driver_chart(row, len(t), past)
    with right:
        f = fs.iloc[ids.index(did)]
        st.markdown(f"**{row['driver']}** · {row['team']}: projected **P{f['projected']}**; "
                    f"win {pct(row['win'])}, podium {pct(row['podium'])}, points "
                    f"{pct(row['points'])}"
                    + (f"; actual **{row['actual']}**" if past else "")
                    + f"\n\nLikely finish **{f['likely']}** (the middle half of the "
                    f"simulated races); 80% of them **{f['range80']}**. Average position "
                    f"when classified: {row['exp_pos']:.1f}.")
        dnf_story(row, stage, ml)


# -- Calibration ---------------------------------------------------------------------
METRICS = {
    "win_ll": "Winner log loss (per race)",
    "podium_ll": "Podium log loss",
    "podium_brier": "Podium Brier score",
    "points_ll": "Points log loss",
    "points_brier": "Points Brier score",
    "rps": "Ranked probability score",
    "dnf_ll": "DNF log loss",
    "fin_ll": "Number of finishers, log loss (per race)",
    "fin_var_ratio": "Number of finishers, variance ratio (1 = right spread)",
}
OUTCOME_TITLES = {"win": "Win", "podium": "Podium", "points": "Points", "dnf": "DNF"}
CAL_KINDS = ("bands", "scores", "finishers")


CAL_MODELS = {"ML": "ml", "ELO": "elo"}


def cal_path(kind: str, stage: str, model: str = "elo"):
    prefix = "ml_calibration" if model == "ml" else "calibration"
    return config.OUTPUT_DIR / f"{prefix}_{kind}_{stage}.csv"


@st.cache_data(max_entries=16, show_spinner=False)
def read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def cal_data(stage: str, model: str = "elo") -> dict | None:
    paths = [cal_path(k, stage, model) for k in CAL_KINDS]
    if not all(p.exists() for p in paths):
        return None
    return {k: read_csv(str(p), p.stat().st_mtime) for k, p in zip(CAL_KINDS, paths)}


def cal_sidebar() -> dict:
    st.header("Backtest")
    stage = STAGES[choice("Stage", list(STAGES), "cal:stage")]
    model = CAL_MODELS[choice("Model", list(CAL_MODELS), "cal:model",
                              help="ML: the app's machine-learned model at this stage ("
                                   + ML_NAME[stage] + "), walk-forward from 2004. ELO: the "
                                   "rating simulation (1990 on).")]

    data = cal_data(stage, model)
    if data is None:
        return {"stage": stage, "model": model, "data": None}
    periods = list(dict.fromkeys(data["scores"]["period"]))
    period = choice("Period", periods, "cal:period",
                    help=("2005-2022: the seasons the ML settings were chosen on, every "
                          "race predicted by models trained on earlier seasons; 2023 on was "
                          "held out." if model == "ml" else
                          "1990-2022 is where the settings were tuned; 2023-2026 was "
                          "held out (fewer races, so wider intervals)."))
    predictors = list(dict.fromkeys(data["bands"]["predictor"]))
    if state.get("cal:predictor") not in predictors:
        state["cal:predictor"] = predictors[0]
    predictor = st.selectbox("Predictor in the diagrams", predictors, key="cal:predictor",
                             help="The model, or one of the baselines it is compared with.")
    return {"stage": stage, "model": model, "data": data, "period": period,
            "predictor": predictor}


def _band(bands, stage_period, outcome, lo, hi):
    b = bands[(bands["predictor"] == "model") & (bands["period"] == stage_period)
              & (bands["outcome"] == outcome) & np.isclose(bands["band_lo"], lo)
              & np.isclose(bands["band_hi"], hi)]
    return None if b.empty else b.iloc[0]


def _score(scores, period, metric, predictor):
    s = scores[(scores["metric"] == metric) & (scores["period"] == period)
               & (scores["predictor"] == predictor)]
    return None if s.empty else s.iloc[0]


def trust_notes() -> None:
    """Plain-language notes, with the numbers read from the CSVs when present."""
    pre = cal_data("pre")
    ml = cal_data("post_quali", "ml")
    ml_pre = cal_data("pre", "ml")
    tune = "1990-2022 (tune)"
    podium = "Podium favourites above 80% are overconfident"
    longshot = "Win long shots under 2% are too generous"
    if pre is not None:
        b = _band(pre["bands"], tune, "podium", 0.8, 1.0)
        if b is not None:
            podium += (f": {b['predicted']:.2f} predicted vs {b['actual']:.2f} actual "
                       f"({b['entries']:,} cases, 1990-2022)")
        b = _band(pre["bands"], tune, "win", 0.0, 0.02)
        if b is not None:
            longshot += (f": {pct(b['predicted'])} predicted vs {pct(b['actual'])} "
                         f"actual (1990-2022)")
    after = ("After qualifying the app uses the ML model (XGBoost + hazard), which beats "
             "ELO and the grid-slot table on every score in both periods")
    if ml is not None:
        mt = list(dict.fromkeys(ml["scores"]["period"]))[0]
        m, e, g = (_score(ml["scores"], mt, "win_ll", p) for p in ("model", "elo", "grid slot"))
        if m is not None and e is not None and g is not None:
            clear = pd.notna(g.get("diff_lo")) and g["diff_lo"] > 0
            after += (f" (winner log loss {m['value']:.3f} vs ELO {e['value']:.3f} and the "
                      f"grid slot {g['value']:.3f}, {mt.split(' ')[0]}; on winners the grid "
                      "slot comes closest" + ("" if clear else
                                              ", and that gap isn't significant") + ")")
        b = _band(ml["bands"], mt, "podium", 0.8, 1.0)
        if b is not None:
            after += (f". It is better calibrated on winners than ELO, but podium favourites "
                      f"above 80% are still somewhat overconfident: {b['predicted']:.3f} "
                      f"predicted vs {b['actual']:.3f} actual ({b['entries']:,} cases, "
                      f"{mt.split(' ')[0]})")
    else:
        after += " (create its calibration with `py backtest_ml_calibration.py`)"
    after += (". For the next race, before its result, the grid is the qualifying order "
              "(the official grid, with penalties, comes with the result): over 2005-2022 "
              "that costs a little podium accuracy (podium log loss +0.0035) and nothing "
              "clear on winners or points")
    before = ("Before qualifying the ML model (logit + CatBoost order + hazard retirements) "
              "is only a little better than ELO, so the two mostly agree")
    if ml_pre is not None:
        sc = ml_pre["scores"]
        periods = list(dict.fromkeys(sc["period"]))
        bits = []
        for per in periods:
            e = _score(sc, per, "points_ll", "elo")
            m = _score(sc, per, "points_ll", "model")
            if e is not None and m is not None and pd.notna(e.get("diff_lo")):
                sig = "significant" if e["diff_lo"] > 0 else "not significant"
                bits.append(f"{m['value']:.4f} vs {e['value']:.4f} on {per.split(' ')[0]} "
                            f"({sig})")
        if bits:
            before += " (points log loss " + "; ".join(bits) + ")"
    else:
        before += " (create its calibration with `py backtest_ml_calibration.py --stage pre`)"
    st.markdown(
        "**How far to trust the numbers**\n"
        "- **Points % is the most reliable, then podium %, then win %.**\n"
        f"- ELO: {podium[0].lower() + podium[1:]}.\n"
        f"- ELO: {longshot[0].lower() + longshot[1:]}.\n"
        "- Retirements are under-predicted in the first races of a new rules era "
        "(first 7 races: 25.5% retired vs 20.3% predicted by ELO over 1998-2026; 23% vs "
        "13% in 2026; the ML hazard model narrows it, 14.8% in 2026).\n"
        f"- {after}.\n"
        f"- {before}.")


def reliability_diagram(bands: pd.DataFrame, outcome: str) -> None:
    b = bands[bands["outcome"] == outcome]
    groups = list(dict.fromkeys(b["group"]))
    fig = go.Figure()
    top = float(max(b["predicted"].max(), b["actual"].max(), 0.05))
    top = min(1.0, top * 1.08)
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect",
                             line=dict(color="#9e9e9e", dash="dash", width=1),
                             hoverinfo="skip", showlegend=False))
    for i, g in enumerate(groups):
        d = b[b["group"] == g]
        hover = [f"band {lo:.0%}–{hi:.0%}<br>{n:,} cases<br>predicted {pct(p)}"
                 f"<br>actual {pct(a)}<br>z = {z:+.1f}"
                 for lo, hi, n, p, a, z in zip(d["band_lo"], d["band_hi"], d["entries"],
                                               d["predicted"], d["actual"], d["z"])]
        fig.add_trace(go.Scatter(
            x=d["predicted"], y=d["actual"], mode="lines+markers",
            name=g if g != "all" else OUTCOME_TITLES[outcome],
            showlegend=len(groups) > 1, line=dict(color=PALETTE[i], width=2),
            marker=dict(size=8), text=hover, hovertemplate="%{text}<extra></extra>",
            error_y=dict(type="data", array=2 * d["se"], thickness=1, width=0)))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text=OUTCOME_TITLES[outcome], x=0.02, font=dict(size=15)),
                      xaxis_title="predicted", yaxis_title="actual",
                      legend=dict(orientation="h", y=-0.25))
    fig.update_xaxes(range=[0, top], tickformat=".0%")
    fig.update_yaxes(range=[0, top], tickformat=".0%", scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, width="stretch")


def scores_tables(scores: pd.DataFrame) -> None:
    s = scores.copy()
    s["label"] = s["metric"].map(METRICS)
    order = [m for m in METRICS if m in set(s["metric"])]
    preds = list(dict.fromkeys(s["predictor"]))
    s["cell"] = [f"{v:.4f} ({lo:.4f}–{hi:.4f})" if pd.notna(lo) else f"{v:.4f}"
                 for v, lo, hi in zip(s["value"], s["ci_lo"], s["ci_hi"])]
    wide = (s.pivot_table(index="metric", columns="predictor", values="cell", aggfunc="first")
             .reindex(index=order, columns=preds))
    wide.index = wide.index.map(METRICS)
    st.dataframe(wide.rename_axis("Score").fillna("–"), width="stretch")
    st.caption("Lower is better (except the variance ratio: 1 is right). In brackets: "
               "95% interval from resampling races.")

    d = s[(s["predictor"] != "model") & s["diff"].notna() & (s["metric"] != "fin_var_ratio")]
    if d.empty:
        return
    d = d.assign(
        cell=[f"{x:+.4f} ({lo:+.4f} to {hi:+.4f})"
              for x, lo, hi in zip(d["diff"], d["diff_lo"], d["diff_hi"])],
        verdict=np.where(d["diff_lo"] > 0, "model",
                         np.where(d["diff_hi"] < 0, "baseline", "")))
    rows = [m for m in order if m in set(d["metric"])]
    cols = [p for p in preds if p in set(d["predictor"])]
    cells = d.pivot_table(index="metric", columns="predictor", values="cell",
                          aggfunc="first").reindex(index=rows, columns=cols).fillna("–")
    verdict = d.pivot_table(index="metric", columns="predictor", values="verdict",
                            aggfunc="first").reindex(index=rows, columns=cols)
    colour = {"model": "background-color: rgba(46, 145, 229, 0.18)",
              "baseline": "background-color: rgba(220, 20, 60, 0.18)"}
    cells.index = cells.index.map(METRICS)
    verdict.index = cells.index
    styler = cells.rename_axis("Score").style.apply(
        lambda _: verdict.map(lambda v: colour.get(v, "")), axis=None)
    st.dataframe(styler, width="stretch")
    st.caption("Each baseline's score minus the model's, on the same races, with its 95% "
               "interval: positive = the model is better. Blue: the model is clearly "
               "better (the whole interval above 0); red: the baseline is clearly better; "
               "no colour: no clear difference.")


def finishers_chart(fin: pd.DataFrame, scores: pd.DataFrame) -> None:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=fin["retirements"], y=fin["actual_races"], name="actual races",
                         marker_color=PALETTE[0],
                         hovertemplate="%{x} retirements: %{y} races<extra></extra>"))
    fig.add_trace(go.Scatter(x=fin["retirements"], y=fin["predicted_races"],
                             name="predicted races", mode="lines+markers",
                             line=dict(color=PALETTE[1], width=2), marker=dict(size=8),
                             hovertemplate="%{x} retirements: %{y:.1f} predicted<extra></extra>"))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="retirements in the race", yaxis_title="races",
                      legend=dict(orientation="h", y=1.1), bargap=0.2)
    st.plotly_chart(fig, width="stretch")
    v = scores[(scores["metric"] == "fin_var_ratio") & (scores["predictor"] == "model")]
    if len(v):
        st.caption(f"How many cars retire per race, real races vs the model's prediction "
                   f"(summed over races). Variance ratio {v['value'].iloc[0]:.2f} "
                   "(1 = the model's spread of finishers matches real races).")


def cal_page(sel: dict) -> None:
    st.title("How far to trust the predictions")
    trust_notes()
    stage, data = sel["stage"], sel["data"]
    if data is None and sel.get("model") == "ml":
        st.info("The ML model's calibration isn't in `output/` yet. Create it from the "
                "f1_elo_app folder (about a minute; it needs the ML table, see the "
                "Predictions view if that is missing too):")
        st.code("py backtest_ml_calibration.py", language="powershell")
        return
    if data is None:
        flag = "" if stage == "pre" else " --stage post_quali"
        st.info("The calibration results aren't in `output/` yet. Create them from the "
                "f1_elo_app folder (a few minutes; add `--experiments none` to skip the "
                "experiment grids):")
        st.code(f"py backtest_calibration.py{flag}", language="powershell")
        return
    period, predictor = sel["period"], sel["predictor"]
    who = ("ML model (XGBoost finishing order + hazard retirements), every race from 2004 "
           "predicted by models trained on earlier seasons only"
           if sel.get("model") == "ml" else "ELO rating simulation")
    st.caption(f"{who} · Stage: {STAGE_TEXT[stage]} · period {period}. Every race scored "
               "from information available before it (Indy 500 excluded).")

    st.subheader("Predicted vs actual")
    bands = data["bands"]
    bands = bands[(bands["period"] == period) & (bands["predictor"] == predictor)]
    outcomes = [o for o in OUTCOME_TITLES if o in set(bands["outcome"])]
    for i in range(0, len(outcomes), 2):
        cols = st.columns(2)
        for col, outcome in zip(cols, outcomes[i:i + 2]):
            with col:
                reliability_diagram(bands, outcome)
    st.caption(f"{predictor}: cars grouped into bands by their predicted chance; each "
               "point is a band's average prediction against how often it happened "
               "(bars: ±2 standard errors). On the dashed line = right on average. "
               "Points is split by the season's scoring places (top 6 / 8 / 10).")

    st.subheader("Model vs baselines")
    sc = data["scores"]
    scores_tables(sc[sc["period"] == period])

    st.subheader("Number of finishers")
    fin = data["finishers"]
    finishers_chart(fin[fin["period"] == period], sc[sc["period"] == period])
