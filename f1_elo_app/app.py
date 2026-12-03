"""F1 ELO viewer: driver and constructor ratings over time, plus race
predictions and their calibration (drawn by predictions_app.py).

Run from the f1_elo_app folder (after `py run_elo.py`):

    py -m streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import predictions_app
from app_common import PALETTE, choice
from f1elo import config, expected_score, updater

RESULTS = config.OUTPUT_DIR / "results_with_elo.csv"

# Everything that differs between the two views.
VIEWS = {
    "drivers": {"title": "F1 driver ELO", "one": "driver", "many": "drivers",
                "column": "Driver", "id": "driverId", "rating": "DriverEloRating",
                "names": config.DATA_DIR / "drivers.csv"},
    "constructors": {"title": "F1 constructor ELO", "one": "team", "many": "teams",
                     "column": "Constructor", "id": "constructorId", "rating": "EloRating",
                     "names": config.DATA_DIR / "constructors.csv"},
}
# The other views: race predictions and how far to trust them (predictions_app.py).
PAGES = ["predictions", "calibration"]
STATE_KEYS = ("sel", "seasons", "from", "to", "columns",
              "min_on", "min_races", "top_on", "top_n",
              "h2h", "h2h_ratings", "h2h_basis")
# Filter defaults: both off; the numbers are what each box starts at.
FILTER_DEFAULTS = {"min_on": False, "min_races": 10, "top_on": False, "top_n": 20}

st.set_page_config(page_title="F1 ELO", layout="wide")


# -- data -------------------------------------------------------------------
def _with_years(names: pd.DataFrame, frame: pd.DataFrame, name_col: pd.Series) -> pd.DataFrame:
    span = frame.groupby("id")["year"].agg(first="min", last="max")
    names = names.join(span, on="id", how="inner")
    years = names["first"].astype(str).where(
        names["first"] == names["last"],
        names["first"].astype(str) + "–" + names["last"].astype(str))
    names["label"] = name_col.loc[names.index] + " (" + years + ")"
    return names


@st.cache_data
def load(mtimes: tuple):
    """Ratings for both views plus the race calendar. The mtimes refresh the cache."""
    res = pd.read_csv(RESULTS, low_memory=False, parse_dates=["date"],
                      usecols=["raceId", "driverId", "constructorId", "date", "year",
                               "round", "name", "DriverEloRating", "EloRating"])
    res = res.dropna(subset=["date"]).sort_values(["date", "round"])

    races = (res.drop_duplicates("raceId")[["raceId", "date", "year", "round", "name"]]
                .reset_index(drop=True))
    races["pos"] = races.index  # chronological position
    races["label"] = (races["year"].astype(str) + " · R" + races["round"].astype(str)
                      + " · " + races["name"])
    races = races.set_index("raceId")

    # The grid's typical team in each race: the median team rating after the
    # race, each team counted once (a 15-car make is still one team). Median
    # rather than mean: ratings are right-skewed (a dominant team or two sits
    # far above the rest), which pulls the mean up by 8-38 points on average
    # and makes the dominant car itself look less dominant. Being above the
    # median means being expected to beat more than half the teams.
    # The same for drivers: the median driver rating after each race, each
    # driver counted once. grid_medians[view] is the view's own grid.
    grid_medians = {
        view: (res.drop_duplicates(["raceId", cfg["id"]])
                  .groupby("raceId")[cfg["rating"]].median())
        for view, cfg in VIEWS.items()
    }
    team_median = grid_medians["constructors"]

    out = {}
    for view, cfg in VIEWS.items():
        # One row per driver (or team) per race: teammates share the team rating,
        # and 1950s shared drives duplicate drivers.
        frame = res.drop_duplicates(["raceId", cfg["id"]])
        frame = frame.assign(grid_median=frame["raceId"].map(grid_medians[view]))
        cols = ["raceId", "id", "date", "year", "round", "name", "rating", "grid_median"]
        if view == "drivers":
            # The team the driver raced for in each race, its rating then, and
            # the grid's median team rating in that race.
            frame = frame.assign(team=frame["constructorId"], team_rating=frame["EloRating"],
                                 team_grid_median=frame["raceId"].map(team_median))
            cols += ["team", "team_rating", "team_grid_median"]
        frame = frame.rename(columns={cfg["id"]: "id", cfg["rating"]: "rating"})[cols]
        frame["pos"] = frame["raceId"].map(races["pos"])
        names = pd.read_csv(cfg["names"]).rename(columns={cfg["id"]: "id"})
        if view == "drivers":
            names = _with_years(names, frame, names["forename"] + " " + names["surname"])
            names = names.sort_values(["surname", "forename"])
        else:
            names = _with_years(names, frame, names["name"]).sort_values("name")
        out[view] = (frame, dict(zip(names["id"], names["label"])))
    team_names = (pd.read_csv(VIEWS["constructors"]["names"])
                    .set_index("constructorId")["name"].to_dict())
    latest_medians = {view: m.loc[races.index[-1]] for view, m in grid_medians.items()}
    return out, races, team_names, latest_medians


# Table columns that can be shown or hidden, in display order. Only
# DEFAULT_COLUMNS start shown (and come back with "Default columns"); the
# grid comparisons and the team ones (drivers view only) start hidden.
BASE_COLUMNS = ["Start", "End", "Grid median at end", "End vs grid", "End vs grid %",
                "End pos score", "Change", "Peak", "Grid median at peak", "Peak vs grid",
                "Peak vs grid %", "Peak pos score", "Peak at",
                "Best season", "Best season avg", "Grid median (best season)",
                "Best season vs grid", "Best season vs grid %", "Season pos score",
                "Period avg", "Grid median (period)", "Period vs grid",
                "Period vs grid %", "Period pos score", "Overall pos score", "Races"]

# Positional scores: the average of a row's positions (1 = highest) by a
# rating and its gap to the grid median, within the list as shown (after the
# filters), so they change with the list's boundary. Lower = better. The
# rating (first) is also what the top-N cut uses when ranking by the score.
# The grid median itself is left out: the gap already measures the rating
# against it, and adding it would reward the opposite (a high median at the
# same rating means a smaller gap), mostly reflecting who was on a run then.
POS_SCORES = {
    "End pos score": ("End", "End vs grid"),
    "Peak pos score": ("Peak", "Peak vs grid"),
    "Peak team pos score": ("Peak team rating", "Peak team vs grid"),
    "Season pos score": ("Best season avg", "Best season vs grid"),
    "Period pos score": ("Period avg", "Period vs grid"),
}
POS_HELP = ("The average of this row's positions in the list shown (1 = highest) "
            "by {a} and {b}: how high the rating was, and how far above the "
            "typical one on the grid at the time. Lower = better; 1.0 = first in "
            "both. It's relative to the list, so it changes with the filters.")
# The combined score: the plain average of the pos scores over three time
# spans (one race, one season, the whole period), so no single one decides.
# Equal weights, as there's no ground truth to tune them on. Blank when any
# part is (no qualifying best season). The top-N cut uses Best season avg,
# the middle span.
OVERALL = "Overall pos score"
OVERALL_PARTS = ["Peak pos score", "Season pos score", "Period pos score"]
OVERALL_HELP = ("The average of Peak, Season and Period pos score: the best "
                "single race, the best season and the whole period (by default "
                "the career), weighted equally. Lower = better. Blank without a "
                "qualifying best season. Relative to the list, like the other "
                "pos scores.")
# What the top-N cut ranks by when ranking by each score (all rank lowest first).
SCORE_CUT = {s: cols[0] for s, cols in POS_SCORES.items()} | {OVERALL: "Best season avg"}
RANK_OPTIONS = ["End", "Peak", "Change"]
DEFAULT_COLUMNS = ["Start", "End", "Change", "Peak", "Peak at", "Races"]
BASE_HELP = {
    "Grid median at end": "The median rating of the grid after the race where End "
                          "was taken (the row's last race in the period), each "
                          "{one} counted once.",
    "End vs grid": "End minus Grid median at end: how far above (+) or below (-) "
                   "the typical {one} on the grid at that moment.",
    "Grid median at peak": "The median rating of the grid after the race where the "
                           "peak was reached, each {one} counted once.",
    "Peak vs grid": "Peak minus Grid median at peak: how far above the typical "
                    "{one} they stood at their best.",
    "Best season": "The season with the highest average rating (within the "
                   "period). A season only counts if the {one} took part in at "
                   "least half of its races; blank if none qualifies.",
    "Best season avg": "The average rating after each race of the best season: "
                       "how high they stayed for a whole season, not just one race.",
    "Grid median (best season)": "The grid median averaged over the same races "
                                 "(each {one} counted once per race).",
    "Best season vs grid": "Best season avg minus Grid median (best season): how "
                           "far above the typical {one} they stood across that "
                           "season.",
    "Period avg": "The average rating after each of their races in the whole period "
                  "shown (every season, not just the best). With no seasons picked "
                  "and the period left at its default, that's the whole career. "
                  "Few races make it noisy: use Minimum races.",
    "Grid median (period)": "The grid median averaged over the same races (each "
                            "{one} counted once per race), so each race counts as "
                            "much as in Period avg.",
    "Period vs grid": "Period avg minus Grid median (period): how far above the "
                      "typical {one} they stood on average across the period. "
                      "Fairer than Period avg across eras, because the grid level "
                      "changes over time.",
}
# A season counts for "best season" only with at least this share of its
# races (within the period), so a one-off drive can't be someone's best.
MIN_SEASON_SHARE = 0.5
# The "%" columns turn a gap to the grid median into the model's own win
# chance: expected_score on the engine's 400 scale. For drivers the cars
# cancel (same car), so it reads as head-to-head driver skill.
WIN_HELP = {
    "drivers": "The chance of beating the grid's median driver in the same car, "
               "from the rating gap {when} (the model's own win chance: 50% = "
               "typical, 76% = wins about 3 in 4, 90% = 9 in 10).",
    "constructors": "The chance of beating the grid's median team, from the rating "
                    "gap {when} (the model's own win chance: 50% = typical, 76% = "
                    "wins about 3 in 4, 90% = 9 in 10).",
}
WIN_WHEN = {"End vs grid %": "at the end", "Peak vs grid %": "at the peak",
            "Best season vs grid %": "averaged over the best season",
            "Period vs grid %": "averaged over the whole period"}


def win_chance(gap: float) -> int | None:
    """Chance, in whole percent, of beating someone rated `gap` points lower
    (None when there is no gap, e.g. no qualifying best season)."""
    if pd.isna(gap):
        return None
    return round(100 * expected_score(gap, 0.0, config.DEFAULT_CONFIG.elo_scale))


def best_season(g: pd.DataFrame, season_races: dict) -> dict:
    """The season with the highest average rating among those where this
    driver (or team) did at least MIN_SEASON_SHARE of the races; blank values
    when none qualifies."""
    by = g.groupby("year").agg(n=("rating", "size"), avg=("rating", "mean"),
                               grid=("grid_median", "mean"))
    by = by[by["n"] >= MIN_SEASON_SHARE * by.index.map(season_races)]
    if by.empty:
        return {"Best season": None, "Best season avg": None,
                "Grid median (best season)": None, "Best season vs grid": None,
                "Best season vs grid %": None}
    year = by["avg"].idxmax()
    avg, grid = by.loc[year, "avg"], by.loc[year, "grid"]
    return {"Best season": str(year), "Best season avg": round(avg),
            "Grid median (best season)": round(grid),
            "Best season vs grid": round(avg - grid),
            "Best season vs grid %": win_chance(avg - grid)}


TEAM_COLUMNS = ["Current team", "Current team: peak", "Current team: end",
                "Current team: change", "Peak team", "Peak team rating",
                "Team grid median at peak", "Peak team vs grid", "Peak team vs grid %",
                "Peak team pos score"]
TEAM_HELP = {
    "Current team": "The team in the driver's last race of the period.",
    "Current team: peak": "That team's highest rating during the driver's current "
                          "stint with it (within the period).",
    "Current team: end": "That team's rating after the driver's last race of the period.",
    "Current team: change": "How much that team's rating moved during the driver's "
                            "current stint (within the period).",
    "Peak team": "The team the driver was racing for when they reached their peak.",
    "Peak team rating": "That team's rating at the moment the driver peaked "
                        "(after the same race).",
    "Team grid median at peak": "The median team rating of the grid after the race "
                                "where the driver peaked, each team counted once.",
    "Peak team vs grid": "Peak team rating minus Team grid median at peak: how far "
                         "above (+) or below (-) the typical team that car was. "
                         "Positive = a better car than the typical one.",
    "Peak team vs grid %": "The chance of that car beating the grid's median car "
                           "at the driver's peak, from the rating gap (the model's "
                           "own win chance: 50% = typical, 90% = 9 in 10).",
}


def _stint_figures(stint: pd.DataFrame) -> tuple:
    """Team rating peak, end and change over one stint (rows in race order)."""
    r = stint["team_rating"]
    return round(r.max()), round(r.iloc[-1]), round(r.iloc[-1] - r.iloc[0])


def summary(view: pd.DataFrame, labels: dict, column: str,
            team_names: dict | None = None,
            season_races: dict | None = None) -> pd.DataFrame:
    """One row per driver (or team). season_races: races per season within
    the period, for the best-season rule."""
    rows = []
    for eid, g in view.groupby("id"):
        peak = g.loc[g["rating"].idxmax()]
        start, end = g["rating"].iloc[0], g["rating"].iloc[-1]
        grid = g["grid_median"].iloc[-1]  # the grid when End was taken
        peak_gap = peak["rating"] - peak["grid_median"]
        row = {column: labels[eid], "Start": round(start), "End": round(end),
               "Grid median at end": round(grid), "End vs grid": round(end - grid),
               "End vs grid %": win_chance(end - grid),
               "Change": round(end - start), "Peak": round(peak["rating"]),
               "Grid median at peak": round(peak["grid_median"]),
               "Peak vs grid": round(peak_gap), "Peak vs grid %": win_chance(peak_gap),
               "Peak at": f"{peak['name']} {peak['year']}", "Races": len(g)}
        # The whole period: every race of theirs in it, each counted once.
        avg, avg_grid = g["rating"].mean(), g["grid_median"].mean()
        row.update({"Period avg": round(avg), "Grid median (period)": round(avg_grid),
                    "Period vs grid": round(avg - avg_grid),
                    "Period vs grid %": win_chance(avg - avg_grid)})
        if season_races is not None:
            row.update(best_season(g, season_races))
        if "team" in g.columns:
            # Stints: runs of consecutive races (in this period) with one team.
            g = g.sort_values("pos")
            stint = (g["team"] != g["team"].shift()).cumsum()
            current = g[stint == stint.iloc[-1]]
            top, last, change = _stint_figures(current)
            row["Current team"] = team_names.get(current["team"].iloc[0],
                                                 current["team"].iloc[0])
            row["Current team: peak"] = top
            row["Current team: end"] = last
            row["Current team: change"] = change
            # The team at the driver's peak race, and its rating after that race.
            row["Peak team"] = team_names.get(peak["team"], peak["team"])
            row["Peak team rating"] = round(peak["team_rating"])
            team_gap = peak["team_rating"] - peak["team_grid_median"]
            row["Team grid median at peak"] = round(peak["team_grid_median"])
            row["Peak team vs grid"] = round(team_gap)
            row["Peak team vs grid %"] = win_chance(team_gap)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("End", ascending=False)


# -- head to head -------------------------------------------------------------
# Head to head in rating points, below the table. Positional scores rank, so
# they can't say how big a gap is (ranks 1 and 2 by Peak are ~20 points
# apart, ranks 400 and 410 only ~4); this works in points instead. Each
# row's chosen ratings are averaged in points first, equal weights, and only
# the gap between two averages becomes a chance, with the engine's own
# expected_score. Averaging the per-rating chances instead would distort
# large gaps, because the conversion is S-shaped.
H2H_RATINGS = {  # picker name -> (raw column, "vs grid" column) in the table
    "Peak": ("Peak", "Peak vs grid"),
    "Best season avg": ("Best season avg", "Best season vs grid"),
    "Period avg": ("Period avg", "Period vs grid"),
}
H2H_BASES = ["vs grid", "Raw"]
H2H_DEFAULT_N = 4   # first visit: the table's top 4 (as ranked and filtered)
H2H_MAX = 20        # beyond this the matrix's labels get unreadable
H2H_NOISE = 20      # points: gaps below this are within the ratings' noise
H2H_HELP = {
    "ratings": "The ratings to compare on, averaged in rating points with equal "
               "weights before the gap is turned into a chance. Peak: the best "
               "single race. Best season avg: the best season. Period avg: the "
               "whole period (by default the career). At least one stays picked.",
    "basis": "**vs grid** (default): each rating minus the grid's median {one} "
             "rating at the time (for the averages, the median averaged over the "
             "same races), as in the table's \"vs grid\" columns. Fairer across "
             "eras, because the level of the whole grid drifts over time. "
             "**Raw**: the ratings as they are. Either way the gap between two "
             "{many} is in rating points, so the same formula turns it into a chance.",
}


def keep_some(key):
    # Deselecting the last pill would leave nothing to compare; undo that.
    if not state[key]:
        state[key] = state[f"_{key}"]
    state[f"_{key}"] = state[key]


def short_names(labels: list) -> list:
    """Names without the years, unless that makes two the same."""
    short = [lab.rsplit(" (", 1)[0] for lab in labels]
    return [s if short.count(s) == 1 else lab for s, lab in zip(short, labels)]


def h2h_matrix(combined: np.ndarray, scale: float) -> np.ndarray:
    """P[i, j]: chance that i beats j, from the gap in combined rating."""
    return expected_score(combined[:, None], combined[None, :], scale)


def head_to_head(table: pd.DataFrame, v: str, cfg: dict) -> None:
    one, many, name_col = cfg["one"], cfg["many"], cfg["column"]
    scale = config.DEFAULT_CONFIG.elo_scale
    st.subheader("Head to head")

    # The ratings and basis, read before drawing so the picker can offer
    # only the rows that have every chosen rating.
    rkey, bkey, key = f"{v}:h2h_ratings", f"{v}:h2h_basis", f"{v}:h2h"
    state.setdefault(rkey, list(H2H_RATINGS))
    state.setdefault(f"_{rkey}", state[rkey])
    basis = state.get(bkey, H2H_BASES[0])
    cols = [H2H_RATINGS[r][basis == "vs grid"] for r in H2H_RATINGS if r in state[rkey]]

    has_all = table[cols].notna().all(axis=1)
    options = table.loc[has_all, name_col].tolist()     # in the table's order
    lacking = table.loc[~has_all, name_col].tolist()
    removed = []
    if key not in state:
        state[key] = options[:H2H_DEFAULT_N]
    else:
        removed = [x for x in state[key] if x not in options]
        if removed:
            kept = [x for x in state[key] if x in options]
            state[key] = kept or options[:H2H_DEFAULT_N]

    st.multiselect(f"{many.capitalize()} to compare", options, key=key,
                   max_selections=H2H_MAX, placeholder=f"Pick two or more {many}…",
                   help=f"Any {many} in the table above: the same period and filters. "
                        f"Starts with the table's top {H2H_DEFAULT_N}. Up to {H2H_MAX}.")
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        st.pills("Ratings", list(H2H_RATINGS), selection_mode="multi", key=rkey,
                 on_change=keep_some, args=(rkey,), help=H2H_HELP["ratings"])
        choice("Basis", H2H_BASES, bkey,
               help=H2H_HELP["basis"].format(one=one, many=many))

    notes = []
    no_season = [x for x in removed if x in lacking]
    gone = [x for x in removed if x not in lacking]
    if no_season:
        notes.append(f"Removed {', '.join(no_season)}: no qualifying best season.")
    if gone:
        notes.append(f"Removed {', '.join(gone)}: not in the table above (period "
                     "or filters).")
    if lacking:
        sample = ", ".join(lacking[:5]) + (f" and {len(lacking) - 5} more"
                                           if len(lacking) > 5 else "")
        notes.append(f"{len(lacking)} {many} in the table have no qualifying best "
                     "season (at least half of a season's races in the period), so "
                     f"they can't be picked while Best season avg is used: {sample}.")
    if notes:
        st.caption(" ".join(notes))

    picked = state[key]
    if len(picked) < 2:
        st.info(f"Pick at least two {many} to compare.")
        return

    rows = table.set_index(name_col).loc[picked, cols]
    combined = rows.mean(axis=1).sort_values(ascending=False)
    rows = rows.loc[combined.index]
    labels = combined.index.tolist()
    names = short_names(labels)
    r = combined.to_numpy(float)
    p = h2h_matrix(r, scale)
    n = len(r)

    pct = np.floor(100 * p + 0.5).astype(int)            # rounded half up
    diag = np.eye(n, dtype=bool)
    text = np.where(diag, "–", np.char.add(pct.astype(str), "%"))
    gap = r[:, None] - r[None, :]
    hover = np.array([[f"<b>{names[i]}</b> vs <b>{names[j]}</b>: –" if i == j else
                       f"<b>{names[i]}</b> beats <b>{names[j]}</b> {100 * p[i, j]:.1f}%"
                       f"<br>gap {gap[i, j]:+.0f} points" for j in range(n)]
                      for i in range(n)])
    fig = go.Figure(go.Heatmap(
        z=np.where(diag, 50.0, 100 * p), x=names, y=names, text=text,
        texttemplate="%{text}", customdata=hover, colorscale="RdBu",
        zmin=0, zmid=50, zmax=100, hovertemplate="%{customdata}<extra></extra>",
        colorbar=dict(title="%", thickness=12), xgap=1, ygap=1))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(side="top", title=None)
    fig.update_layout(height=140 + 40 * n, margin=dict(l=10, r=10, t=10, b=10))

    if n == 2:
        a, b = names
        chance = pct[0, 1]
        what = (f"**{a}** beats **{b}** {chance}% of the time in the same car"
                if v == "drivers" else
                f"**{a}**'s car finishes ahead of **{b}**'s {chance}% of the time")
        ra, rb, apart = (int(np.floor(x + 0.5)) for x in (r[0], r[1], r[0] - r[1]))
        line = (f"{what} (combined vs grid rating {ra:+d} vs {rb:+d}"
                if basis == "vs grid" else f"{what} (combined rating {ra} vs {rb}")
        line += f", {apart} points apart)."
        if r[0] - r[1] < H2H_NOISE:
            line += " That gap is within the ratings' normal noise: close to even."
        st.markdown(line)
    st.plotly_chart(fig, width="stretch")

    examples = ", ".join(f"{g} ≈ {100 * expected_score(g, 0.0, scale):.0f}%"
                         for g in (20, 50, 100, 200))
    if v == "drivers":
        meaning = ("Each cell is the chance the **row** driver finishes ahead of the "
                   "**column** driver **in the same car**. The engine predicts a "
                   f"driver from D + {config.DEFAULT_CONFIG.driver_car_weight:g} × C "
                   "(C = the car's rating), so with equal cars C cancels and only the "
                   "driver ratings matter.")
    else:
        meaning = ("Each cell is the chance the **row** team's car finishes ahead of "
                   "the **column** team's.")
    st.caption(f"{meaning} Each {one}'s chosen ratings are averaged in rating points "
               "first, with equal weights; the gap between two averages becomes a "
               f"chance with the ELO formula 1 / (1 + 10^(−gap / {scale:g})): "
               f"{examples}. Gaps under about 10–20 points (under about 53%) are "
               "within the ratings' normal noise.")

    fmt = "%+d" if basis == "vs grid" else "%d"
    out = rows.reset_index()
    out["Combined"] = combined.to_numpy()
    out["Behind top"] = combined.iloc[0] - combined.to_numpy()
    col_config = {c: st.column_config.NumberColumn(format=fmt) for c in cols}
    col_config["Combined"] = st.column_config.NumberColumn(
        format="%+.0f" if basis == "vs grid" else "%.0f",
        help="The average of the chosen ratings, in rating points (equal weights).")
    col_config["Behind top"] = st.column_config.NumberColumn(
        format="%.0f", help=f"Rating points behind the top {one} in this selection.")
    st.dataframe(out, hide_index=True, width="stretch", column_config=col_config)


# -- setup ------------------------------------------------------------------
missing = [p.name for p in [RESULTS, *(c["names"] for c in VIEWS.values())] if not p.exists()]
if missing:
    st.error(f"Missing {', '.join(missing)}. Run `py run_elo.py` in this folder first.")
    st.stop()

data, races, team_names, latest_medians = load(tuple(p.stat().st_mtime for p in
                         [RESULTS, *(c["names"] for c in VIEWS.values())]))
all_seasons = sorted(races["year"].unique(), reverse=True)
state = st.session_state

# Streamlit forgets a widget's value when the widget isn't drawn, which would wipe
# the hidden view's selection. Re-saving the values each run keeps both views.
for _key in ([f"{v}:{k}" for v in VIEWS for k in STATE_KEYS] + ["line_style", "rank_by"]
             + list(predictions_app.STATE_KEYS)):
    if _key in state:
        state[_key] = state[_key]


# -- period helpers ---------------------------------------------------------
def race_options(v) -> list:
    """Races offered in the From/To pickers: the picked seasons, or all of them."""
    seasons = state[f"{v}:seasons"]
    pool = races[races["year"].isin(seasons)] if seasons else races
    return pool.index.tolist()


def span_races(v, ids) -> tuple:
    """First and last race of the selection (whole history if nothing selected)."""
    frame = data[v][0]
    pos = frame.loc[frame["id"].isin(ids), "pos"]
    lo, hi = (pos.min(), pos.max()) if len(pos) else (0, len(races) - 1)
    return races.index[lo], races.index[hi]


def visible_races(v) -> pd.DataFrame:
    """Races between From and To, limited to the picked seasons if any."""
    lo, hi = races.loc[state[f"{v}:from"], "pos"], races.loc[state[f"{v}:to"], "pos"]
    out = races[(races["pos"] >= lo) & (races["pos"] <= hi)]
    seasons = state[f"{v}:seasons"]
    return out[out["year"].isin(seasons)] if seasons else out


def set_period(v, first, last):
    state[f"{v}:from"], state[f"{v}:to"] = first, last


# -- callbacks: each control decides what happens to the period --------------
def on_selection_change(v):
    if not state[f"{v}:seasons"]:
        set_period(v, *span_races(v, state[f"{v}:sel"]))
    # Picked seasons stay put while the selection changes.


def on_seasons_change(v):
    seasons = state[f"{v}:seasons"]
    if seasons:
        pool = races[races["year"].isin(seasons)]
        set_period(v, pool.index[0], pool.index[-1])
    else:
        set_period(v, *span_races(v, state[f"{v}:sel"]))


def on_race_change(v):
    first, last = state[f"{v}:from"], state[f"{v}:to"]
    if races.loc[first, "pos"] > races.loc[last, "pos"]:
        set_period(v, last, first)


def add_from_period(v):
    frame = data[v][0]
    ids = frame.loc[frame["raceId"].isin(visible_races(v).index), "id"].unique().tolist()
    sel = state[f"{v}:sel"]
    state[f"{v}:sel"] = sel + [e for e in ids if e not in sel]


def clear_selection(v):
    state[f"{v}:sel"] = []


def reset_period(v):
    state[f"{v}:seasons"] = []
    set_period(v, *span_races(v, state[f"{v}:sel"]))


# First visit: open each view on the latest season's top 3, over their full span.
for v in VIEWS:
    if f"{v}:sel" not in state:
        frame = data[v][0]
        latest = frame[frame["year"] == frame["year"].max()]
        state[f"{v}:sel"] = latest.groupby("id")["rating"].last().nlargest(3).index.tolist()
        state[f"{v}:seasons"] = []
        set_period(v, *span_races(v, state[f"{v}:sel"]))

# After an update, stretch each view's period to take in any new races.
if state.pop("refresh_period", False):
    for v in VIEWS:
        on_seasons_change(v)

# -- sidebar -----------------------------------------------------------------
with st.sidebar:
    v = st.radio("View", list(VIEWS) + PAGES, format_func=str.capitalize,
                 horizontal=True, key="view")
    if v == "predictions":
        page_sel = predictions_app.sidebar()
    elif v == "calibration":
        page_sel = predictions_app.cal_sidebar()
    else:
        cfg = VIEWS[v]
        frame, labels = data[v]

        st.header(cfg["many"].capitalize())
        st.multiselect("Choose one or more", options=list(labels), format_func=labels.get,
                       placeholder="Type a name…", key=f"{v}:sel",
                       on_change=on_selection_change, args=(v,))

        st.header("Period")
        st.multiselect("Seasons", options=all_seasons, key=f"{v}:seasons",
                       placeholder="All seasons", on_change=on_seasons_change, args=(v,))
        options = race_options(v)
        race_label = races["label"].to_dict()
        st.selectbox("From race", options=options, format_func=race_label.get,
                     key=f"{v}:from", on_change=on_race_change, args=(v,))
        st.selectbox("To race", options=options, format_func=race_label.get,
                     key=f"{v}:to", on_change=on_race_change, args=(v,))

        shown_races = visible_races(v)
        sel = state[f"{v}:sel"]
        in_period = frame.loc[frame["raceId"].isin(shown_races.index), "id"].unique()
        to_add = len(set(in_period) - set(sel))
        add_label = (f"All {cfg['many']} in this period are selected" if not to_add else
                     f"Add 1 more {cfg['one']} from this period" if to_add == 1 else
                     f"Add all {to_add} {cfg['many']} from this period")
        st.button(add_label, on_click=add_from_period, args=(v,), disabled=not to_add,
                  key=f"{v}:add_all", width="stretch")
        left, right = st.columns(2)
        left.button("Reset period", on_click=reset_period, args=(v,), key=f"{v}:reset",
                    width="stretch")
        right.button(f"Clear {cfg['many']}", on_click=clear_selection, args=(v,),
                     key=f"{v}:clear", width="stretch", disabled=not sel)
        st.caption(f"{len(shown_races)} races in this period.")

        # Filters on the chart and the table, both off by default.
        st.header("Filters")
        for k, default in FILTER_DEFAULTS.items():
            state.setdefault(f"{v}:{k}", default)
        st.toggle("Minimum races", key=f"{v}:min_on",
                  help=f"Hide {cfg['many']} with fewer races than this in the selected "
                       "period (the table's Races column).")
        st.number_input("At least this many races in the period", min_value=1, step=1,
                        key=f"{v}:min_races", disabled=not state[f"{v}:min_on"])
        st.toggle("Top positions only", key=f"{v}:top_on",
                  help="Keep only the top positions by the 'Rank by' choice above the "
                       "table (End, Peak or Change). Ranking by a positional score cuts "
                       "by its rating (Peak pos score: the top N by Peak; Overall pos "
                       "score: by Best season avg), then orders that list by the "
                       "score. Equal values share a position, so a "
                       "tie at the cut-off can show a few more.")
        st.number_input("Show the top", min_value=1, step=1, key=f"{v}:top_n",
                        disabled=not state[f"{v}:top_on"])

    st.header("Data")
    st.caption(f"Latest race: {races['label'].iloc[-1]}")
    if st.button("Check for new races", key="update", width="stretch",
                 help="Fetches this season from the Jolpica API, then re-exports "
                      "and recomputes all ratings if anything changed."):
        with st.status("Updating…", expanded=True) as status:
            try:
                report = updater.update(progress=status.write)
            except updater.UpdateError as exc:
                state["update_error"] = str(exc)
                state.pop("update_report", None)
            else:
                state["update_report"] = report
                state.pop("update_error", None)
                state["refresh_period"] = True
        st.rerun()


def dismiss_update():
    state.pop("update_report", None)
    state.pop("update_error", None)


# -- main area ---------------------------------------------------------------
if v in VIEWS:
    st.title(cfg["title"])
    st.caption(f"Latest race: {races['label'].iloc[-1]} · grid median after it: "
               f"**{latest_medians['drivers']:.0f}** for drivers, "
               f"**{latest_medians['constructors']:.0f}** for teams "
               "(each driver or team counted once).")

if "update_error" in state:
    st.error(f"**Update failed.** {state['update_error']}")
    st.button("Dismiss", on_click=dismiss_update, key="dismiss_error")
elif "update_report" in state:
    report = state["update_report"]
    lines = "\n".join(f"- {line}" for line in updater.describe(report))
    footer = (f"{report['requests']} API requests · {report['seconds']}s"
              + (" · ratings recomputed" if report["ratings_recomputed"] else ""))
    box = st.success if report["new"] or report["corrected"] else st.info
    box(f"**Data check for {report['seasons']}**\n\n{lines}\n\n{footer}")
    st.button("Dismiss", on_click=dismiss_update, key="dismiss_report")

if v == "predictions":
    predictions_app.page(page_sel, data["drivers"][1])
    st.stop()
if v == "calibration":
    predictions_app.cal_page(page_sel)
    st.stop()

if not sel:
    st.info(f"Pick {cfg['many']} in the sidebar, or choose seasons and press "
            f"“Add all {cfg['many']} from this period”.")
    st.stop()

view = frame[frame["id"].isin(sel) & frame["raceId"].isin(shown_races.index)].copy()
if view.empty:
    st.warning(f"None of the selected {cfg['many']} raced in this period.")
    st.stop()
view["label"] = view["id"].map(labels)

# Columns this view offers, and the ones picked (drawn below the chart).
optional = BASE_COLUMNS + (TEAM_COLUMNS if v == "drivers" else [])
state.setdefault(f"{v}:columns", list(DEFAULT_COLUMNS))
# Drop column names that no longer exist (a session from an older version).
state[f"{v}:columns"] = [c for c in state[f"{v}:columns"] if c in optional]

# Rank by offers a positional score only while its column is shown; if the
# chosen one was hidden, fall back to End.
rank_options = RANK_OPTIONS + [c for c in SCORE_CUT if c in state[f"{v}:columns"]]
state.setdefault("rank_by", "End")
if state["rank_by"] not in rank_options:
    state["rank_by"] = state["_rank_by"] = "End"
rank_by = state["rank_by"]

# The table, ranked and filtered (the Rank by control is drawn under the
# chart, but its value is known now). The chart shows the same rows.
season_races = shown_races.groupby("year").size().to_dict()  # within the period
table = summary(view, labels, cfg["column"], team_names, season_races)
in_period = len(table)
if state[f"{v}:min_on"]:
    table = table[table["Races"] >= state[f"{v}:min_races"]]
if state[f"{v}:top_on"]:
    # The list's boundary: the top N by a rating. Ranking by a positional
    # score cuts by its rating (Peak pos score -> Peak), then reorders.
    # Rows with no value to cut by (no qualifying best season) drop out.
    cut_by = SCORE_CUT.get(rank_by, rank_by)
    table = table[table[cut_by].rank(method="min", ascending=False) <= state[f"{v}:top_n"]]
# Positional scores, relative to the list as it now stands.
for score, cols in POS_SCORES.items():
    if all(c in table.columns for c in cols):
        table[score] = sum(table[c].rank(method="min", ascending=False)
                           for c in cols) / len(cols)
table[OVERALL] = table[OVERALL_PARTS].mean(axis=1, skipna=False)
low_first = rank_by in SCORE_CUT  # a lower score is better
table = table.sort_values(rank_by, ascending=low_first)  # blanks go last
table.insert(0, "#", table[rank_by].rank(method="min", ascending=low_first,
                                         na_option="bottom").astype(int))
filtered_out = in_period - len(table)
if table.empty:
    st.warning(f"The filters leave no {cfg['many']} to show. Lower the minimum "
               "races or turn the filters off in the sidebar.")
    st.stop()
view = view[view["label"].isin(table[cfg["column"]])]

# Legend in leaderboard order: highest rating at the end of the period first.
order = view.groupby("label")["rating"].last().sort_values(ascending=False).index.tolist()

smooth = choice("Line style", ["Steps", "Smooth"], "line_style",
                label_visibility="collapsed",
                help="Steps hold each rating until the next race; "
                     "Smooth curves through the post-race ratings.") == "Smooth"

fig = px.line(view, x="date", y="rating", color="label",
              line_shape="spline" if smooth else "hv",
              custom_data=["name", "year", "round"], category_orders={"label": order},
              color_discrete_sequence=PALETTE)
fig.update_traces(hovertemplate="<b>%{fullData.name}</b><br>%{customdata[1]} R%{customdata[2]}"
                                " · %{customdata[0]}<br>ELO %{y:.0f}<extra></extra>")
if smooth:
    # Gentler than Plotly's default (1.0) so curves overshoot the real ratings less.
    fig.update_traces(line_smoothing=0.6)
fig.update_layout(height=560, hovermode="closest", legend_title_text="",
                  xaxis_title=None, yaxis_title="ELO rating",
                  margin=dict(l=10, r=10, t=10, b=10))

# Cut out the years between non-consecutive picked seasons.
day = dt.timedelta(days=1)
dates, years = shown_races["date"].tolist(), shown_races["year"].tolist()
breaks = [dict(bounds=[dates[i] + day, dates[i + 1] - day])
          for i in range(len(dates) - 1) if years[i + 1] - years[i] > 1
          and state[f"{v}:seasons"]]
pad = dt.timedelta(days=7)
fig.update_xaxes(range=[dates[0] - pad, dates[-1] + pad], rangebreaks=breaks)
st.plotly_chart(fig, width="stretch")

shown = len(table)
notes = []
if in_period < len(sel):
    notes.append(f"{len(sel) - in_period} selected {cfg['many']} didn't race in this period")
if filtered_out:
    notes.append(f"{filtered_out} hidden by the filters")
if breaks:
    notes.append("years between the picked seasons are cut out")
st.caption(f"Showing {shown} {cfg['many']}" + (f" ({'; '.join(notes)})" if notes else "")
           + ". Ratings are recorded after each race. Drag across the chart to zoom, "
           "double-click to zoom back out.")

# Columns sits next to Rank by, on the left. A horizontal container sizes
# both to their content and wraps Columns onto the next line when space
# runs out, so they never overlap (fixed-ratio columns squeezed it on
# narrow pages).
with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    rank_by = choice("Rank by", rank_options, "rank_by",
                     help="Orders the table and numbers each row by this column. "
                          "Equal values share a position. A positional score "
                          "appears here while its column is shown; it ranks "
                          "lowest first.")
    with st.popover("Columns", width="content"):
        st.pills("Shown columns", optional, selection_mode="multi", key=f"{v}:columns",
                 help="Pick the columns to show. The rank and name are always shown.")
        st.button("Default columns", key=f"{v}:columns_default", width="stretch",
                  on_click=lambda key=f"{v}:columns": state.update({key: list(DEFAULT_COLUMNS)}))
# The table's hover toolbar floats just above its top edge; keep it clear of
# the controls when they span the full width (phones).
st.space("small")

shown_cols = [c for c in optional if c in state[f"{v}:columns"]]
col_config = {"#": st.column_config.NumberColumn(width="small", pinned=True)}
col_config.update({c: st.column_config.Column(help=h) for c, h in TEAM_HELP.items()})
for c in ("Grid median at end", "Grid median at peak"):
    col_config[c] = st.column_config.NumberColumn(help=BASE_HELP[c].format(one=cfg["one"]))
# Above or below the grid: show the sign (+191 / -42).
for c in ("End vs grid", "Peak vs grid"):
    col_config[c] = st.column_config.NumberColumn(
        help=BASE_HELP[c].format(one=cfg["one"]), format="%+d")
col_config["Peak team vs grid"] = st.column_config.NumberColumn(
    help=TEAM_HELP["Peak team vs grid"], format="%+d")
# Best season: can be blank, so give whole-number formats explicitly.
col_config["Best season"] = st.column_config.TextColumn(
    help=BASE_HELP["Best season"].format(one=cfg["one"]))
for c in ("Best season avg", "Grid median (best season)"):
    col_config[c] = st.column_config.NumberColumn(
        help=BASE_HELP[c].format(one=cfg["one"]), format="%d")
col_config["Best season vs grid"] = st.column_config.NumberColumn(
    help=BASE_HELP["Best season vs grid"].format(one=cfg["one"]), format="%+d")
for c in ("Period avg", "Grid median (period)"):
    col_config[c] = st.column_config.NumberColumn(
        help=BASE_HELP[c].format(one=cfg["one"]), format="%d")
col_config["Period vs grid"] = st.column_config.NumberColumn(
    help=BASE_HELP["Period vs grid"].format(one=cfg["one"]), format="%+d")
# Win chances, stored as whole percentages (0-100).
for c, when in WIN_WHEN.items():
    col_config[c] = st.column_config.NumberColumn(
        help=WIN_HELP[v].format(when=when), format="%d%%")
col_config["Peak team vs grid %"] = st.column_config.NumberColumn(
    help=TEAM_HELP["Peak team vs grid %"], format="%d%%")
for c, (a, b) in POS_SCORES.items():
    col_config[c] = st.column_config.NumberColumn(
        help=POS_HELP.format(a=a, b=b), format="%.2f")
col_config[OVERALL] = st.column_config.NumberColumn(help=OVERALL_HELP, format="%.2f")
st.dataframe(table, hide_index=True, width="stretch",
             column_order=["#", cfg["column"], *shown_cols], column_config=col_config)
# Head to head in rating points, for rows of the table as shown.
head_to_head(table, v, cfg)
