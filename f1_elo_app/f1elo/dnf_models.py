"""Retirement models (step 6c): each car's chance of not finishing a race.

The race simulation (f1elo/simulate.py) draws retirements first, with each
car's P(DNF) and a shared race factor (``dnf_race_corr``), then orders the
cars that finish. The ELO retirement model (f1elo/reliability.py, plus the
grid-slot step after qualifying, ``calibration.stage_dnf``) gives P(DNF)
from team and driver retirement counts shrunk toward the era's rate, with a
small rating step. This module tests whether machine-learned P(DNF) beats
it, on retirements and end to end in the simulation.

Models
------
  logit        logistic regression on "did not finish" (y_dnf)
  xgb          XGBoost binary:logistic on y_dnf
  hazard       discrete-time hazard model, logistic: the race is split
               into intervals of distance (lap 1 = no lap completed; then
               up to 25%, 25-50%, 50-75%, 75-100% of the winner's laps).
               In each interval the chance of retiring, given the car is
               still running, is a logistic regression with interval terms
               and interval interactions ("feature@lap1": a slope for the
               first lap only, "@later": for the rest, "@iv": one slope per
               interval). P(DNF) = 1 - prod_k (1 - h_k).
  hazard_cr    the same with competing risks: incidents (accident,
               collision, spin, damage, puncture) vs everything else
               (mechanical, plus the rare "other": disqualified, withdrew,
               did not start, injury). Two cause-specific logits per
               interval (Begg-Gray), combined as a multinomial:
               h_c = exp(eta_c) / (1 + sum exp(eta)). Retirements with an
               unknown cause ("Retired", ~all since 2023) are split
               between the causes by the model's own posterior share
               (one EM step), so they still count.
  hazard_xgb   XGBoost binary:logistic on the interval rows, with the
               interval number as a feature.

The intervals come from ``y_laps_share`` (laps completed / the winner's
laps), a label: only training uses it. "Other" retirements (disqualified,
withdrew, did not start, injured) are rare (3-5% of retirements before
2023, ~11% since, mostly disqualifications); they are kept as retirements
in the interval where the car stopped (a did-not-start in lap 1, a
disqualification after the flag in the last interval), and in hazard_cr
they are counted with the non-incident cause.

Leakage: every feature is from the step 6a table (earlier races only, plus
that weekend's qualifying after qualifying). Grid 0 also marks cars that
withdrew before the start, which isn't known after qualifying, so there is
no pit-lane flag and no grid-missing indicator: grid 0 counts as the last
slot, as in the ELO model's grid step.

Validation (as step 6b)
-----------------------
Season by season (``walk_forward``): for each season s from ``FIRST``
(2003), train on ``train_start`` .. s-1 and predict season s. The end-to-end
tables cover the order model's races: from 2004 after qualifying (6b's xgb
table), from 2003 pre-race (ELO). Settings are chosen on the 2005-2022 seasons; 2023 on is the
holdout, predicted the same way with the settings frozen. The shared race
factor is refitted for every P(DNF) on the tuning seasons
(``fit_race_corr``), by the log loss of the number of finishers.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from . import calibration as cal
from . import config
from . import rank_models as rm
from .features import _auc, _auc_within
from .simulate import N_SIMS, SEED, finishers_distribution

STAGES = ("pre", "post_quali")
TUNE = rm.SCORE_PERIOD                # 2005-2022
HOLDOUT_START = rm.HOLDOUT_START      # 2023
TRAIN_START = 1990
FIRST = 2003                          # first walk-forward season
ERA_START_RACES = 7                   # "the first 7 races of a new rules era"
MODEL_DIR = config.OUTPUT_DIR / "models"
CACHE_VERSION = 1

# Interval edges on the share of race distance completed. Interval 0 is
# "no lap completed" (lap 1 and did-not-start); then (0, 0.25], (0.25,
# 0.5], (0.5, 0.75], above 0.75.
EDGES = (0.25, 0.5, 0.75)
K = len(EDGES) + 2
INTERVALS = ("lap 1", "to 25%", "25-50%", "50-75%", "75-100%")
CAUSES = ("incident", "other")        # hazard_cr: incident vs everything else
EPS = 1e-4
CORR_GRID = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1)
# Not used by any model (see the module docstring): grid 0 also marks cars
# that withdrew before the start.
LEAKY = ("q_pit_lane", "q_grid", "q_grid_rank", "q_grid_penalty", "elo_rank")

# Level terms that are not penalised: they carry the era's retirement level
# (shrinking them pulls every prediction toward the training average).
FREE_TERMS = ("lg_elo", "lg_base")

# Term sets. A term is a column or "a*b"; in a hazard model "term@group"
# applies it to some intervals only: @all (default), @lap1, @later, @iv
# (one slope per interval). q_* terms are dropped pre-race.
_RATES = ["lg_elo", "lg_base", "lg_team_rel", "lg_driver_rel"]
_RACE = ["circ_dnf_rel", "circ_lap1_out_rel", "street", "era_early", "field_size"]
# The favourites retire less than their rates say (log of the ELO strength
# rank and of the grid rank, as in step 6b): without these the favourites'
# P(DNF) comes out too high, which costs winner log loss end to end.
_CAR = ["elo_car_rel", "elo_driver_rel", "elo_log_rank", "log_starts", "age_rel",
        "drv_finished_rel", "team_finished_rel"]
_Q = ["q_grid_slot", "q_slot2", "q_log_grid", "q_gap_pole_rel:hi", "q_penalty"]
LOGIT_SETS = {
    # ELO's own P(DNF), recalibrated (a check: how much is calibration alone?)
    "elo": ["lg_elo"],
    "rates": _RATES,
    "race": _RATES + _RACE,
    "full": _RATES + _RACE + _CAR + _Q,
}
HAZARD_SETS = {
    # ELO's chance and the era's level, split between lap 1 and the rest
    "elo": ["lg_elo@lap1", "lg_elo@later", "lg_base@lap1", "lg_base@later"],
    # + race-level effects where they act
    "race": ["lg_elo@lap1", "lg_elo@later", "lg_base@iv", "circ_lap1_out_rel@lap1",
             "circ_dnf_rel@later", "street@lap1", "street@later", "era_early@lap1",
             "era_early@later", "field_size@lap1"],
    # the default: + the car's record by phase, the grid on lap 1 and later
    "full": ["lg_elo@lap1", "lg_elo@later", "lg_base@iv", "lg_team_rel@later",
             "lg_driver_rel@lap1", "lg_driver_rel@later", "circ_lap1_out_rel@lap1",
             "circ_dnf_rel@later", "street@lap1", "street@later", "era_early@lap1",
             "era_early@later", "field_size@lap1", "elo_driver_rel@lap1",
             "elo_car_rel@later", "elo_log_rank", "log_starts@lap1",
             "team_finished_rel@later", "drv_finished_rel", "q_grid_slot@lap1", "q_slot2@lap1",
             "q_grid_slot@later", "q_log_grid@lap1", "q_log_grid@later",
             "q_gap_pole_rel:hi@later", "q_penalty@later"],
}
DEFAULT_SET = {"logit": "full", "hazard": "full", "hazard_cr": "full"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


@dataclass
class DnfData:
    """A stage's fields, ELO table, features (with the derived columns
    below) and labels, all in the same rows (race order, then finishing
    order). ``p_elo`` = the ELO model's P(DNF) at this stage
    (``calibration.stage_dnf``), ``interval`` = where a retirement happened
    (0 .. K-1; K = finished), ``cause`` = incident / other / unknown /
    finished."""
    stage: str
    base: rm.StageData
    X: pd.DataFrame
    y: np.ndarray
    interval: np.ndarray
    cause: np.ndarray

    @property
    def fields(self) -> pd.DataFrame:
        return self.base.fields

    @property
    def cfg(self):
        return self.base.cfg

    @property
    def p_elo(self) -> np.ndarray:
        return self.base.p_dnf

    @property
    def year(self) -> np.ndarray:
        return self.base.year

    @property
    def race_no(self) -> np.ndarray:
        return self.base.race_no

    @property
    def latest_year(self) -> int:
        return self.base.latest_year

    def rows(self, first: int, last: int) -> np.ndarray:
        return self.base.rows(first, last)


def add_derived(X: pd.DataFrame, stage: str) -> pd.DataFrame:
    """The columns the retirement models use beyond the 6a table:
    lg_elo = logit(ELO's P(DNF)), lg_base = logit(the field's rate),
    lg_team_rel / lg_driver_rel = logit(team / driver rate) - lg_base,
    era_early = first ERA_START_RACES races of a rules era, log_starts,
    rookie (under 10 starts); after qualifying q_slot2 = grid slot^2 and
    q_penalty = places dropped from qualifying to the grid (0 for grid 0)."""
    X = X.copy()
    X["lg_elo"] = logit(X["elo_p_dnf"])
    X["lg_base"] = logit(X["dnf_base"])
    X["lg_team_rel"] = logit(X["dnf_team"]) - X["lg_base"]
    X["lg_driver_rel"] = logit(X["dnf_driver"]) - X["lg_base"]
    X["era_early"] = (X["era_race"] < ERA_START_RACES).astype(float)
    X["log_starts"] = np.log1p(X["starts"].astype(float))
    X["rookie"] = (X["starts"] < 10).astype(float)
    if stage == "post_quali":
        X["q_slot2"] = X["q_grid_slot"] ** 2
        pen = (X["q_grid"] - X["q_pos"]).clip(lower=0)
        X["q_penalty"] = np.where(X["q_grid"].isna(), 0.0, pen)
    return X


def interval_of(laps, share) -> np.ndarray:
    """0 = no lap completed; 1 .. K-1 by the share of distance completed."""
    laps = np.asarray(laps, float)
    share = np.nan_to_num(np.asarray(share, float), nan=0.0)
    k = 1 + np.searchsorted(np.array(EDGES), share, side="left")
    return np.where(np.nan_to_num(laps, nan=0.0) <= 0, 0, np.minimum(k, K - 1))


def load(stage: str, cfg=None, progress=None) -> DnfData:
    """Everything a stage needs (cached by the earlier steps)."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    base = rm.load_stage(stage, cfg or rm.DEFAULT_CONFIG, progress)
    X = add_derived(base.X, stage)
    y = X["y_dnf"].to_numpy().astype(int)
    if not np.array_equal(y, base.fields["dnf"].to_numpy()):
        raise ValueError("features' y_dnf differs from the fields' dnf")
    iv = np.where(y == 1, interval_of(X["y_laps"], X["y_laps_share"]), K)
    c = X["y_dnf_cause"].astype(str).to_numpy()
    cause = np.where(y == 0, "finished",
                     np.where(c == "incident", "incident",
                              np.where(c == "unknown", "unknown", "other")))
    return DnfData(stage, base, X, y, iv, cause)


def with_labels(data: DnfData, y, interval, cause) -> DnfData:
    """A copy with other labels (the leakage test scrambles them)."""
    return replace(data, y=np.asarray(y), interval=np.asarray(interval),
                   cause=np.asarray(cause))


def stage_terms(terms, stage: str) -> list:
    """The terms that exist at a stage (no q_* pre-race)."""
    return [t for t in terms if stage == "post_quali" or not t.split("@")[0].startswith("q_")]


def tree_columns(data: DnfData) -> list[str]:
    """Every stage feature in its relative version where it has one, plus
    the derived columns; none of LEAKY."""
    cols = [c for c in rm.feature_columns(data.X, data.stage) if c not in LEAKY]
    extra = ["lg_elo", "lg_base", "lg_team_rel", "lg_driver_rel", "era_early",
             "log_starts", "dnf_base", "circ_dnf", "circ_lap1_out"]
    if data.stage == "post_quali":
        extra += ["q_penalty"]
    return list(dict.fromkeys(cols + [c for c in extra if c in data.X]))


# ---------------------------------------------------------------------------
# Interval ("person-period") rows
# ---------------------------------------------------------------------------
def expand(rows, interval) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(car row, interval k, event) for every interval each car was at
    risk in: a finisher has K rows with no event; a retirement in interval
    j has rows 0 .. j with the event in j."""
    rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
    last = np.minimum(np.asarray(interval)[rows], K - 1)
    count = last + 1
    car = np.repeat(rows, count)
    start = np.repeat(np.cumsum(count) - count, count)
    k = np.arange(len(car)) - start
    event = (k == np.asarray(interval)[car]).astype(float)
    return car, k, event


def life_table(data: DnfData, rows, by=None) -> pd.DataFrame:
    """Observed hazard per interval: retirements / cars still running at
    the interval's start, optionally by a grouping of the cars (``by``,
    one label per row of the data). Also each cause's share."""
    car, k, ev = expand(rows, data.interval)
    t = pd.DataFrame({"interval": k, "event": ev, "cause": np.where(ev > 0, data.cause[car], "")})
    t["group"] = "all" if by is None else np.asarray(by)[car]
    out = (t.groupby(["group", "interval"])
           .agg(at_risk=("event", "size"), retired=("event", "sum")).reset_index())
    out["hazard"] = out["retired"] / out["at_risk"]
    idx = pd.MultiIndex.from_frame(out[["group", "interval"]])
    cnt = {c: t[t["cause"] == c].groupby(["group", "interval"]).size().reindex(idx)
           .fillna(0).to_numpy() for c in ("incident", "other", "unknown")}
    known = cnt["incident"] + cnt["other"]
    # incident share among the retirements with a known cause
    out["incident_share"] = cnt["incident"] / np.where(known > 0, known, np.nan)
    out["unknown_share"] = cnt["unknown"] / out["retired"].replace(0, np.nan)
    out["interval"] = [INTERVALS[i] for i in out["interval"]]
    return out


# ---------------------------------------------------------------------------
# Penalised logistic regression
# ---------------------------------------------------------------------------
def fit_logistic(Z, y, w=None, lam: float = 0.0, free=1, b0=None) -> tuple[np.ndarray, bool]:
    """Weighted logistic regression, P = expit(Z b), minimising the mean
    weighted log loss + lam / 2 * sum(pen * b^2). ``free``: the number of
    leading columns that are not penalised (the intercept and interval
    terms), or a 0/1 penalty mask per column."""
    Z = np.asarray(Z, float)
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    W = w.sum()
    if np.ndim(free):
        pen = np.asarray(free, float)
    else:
        pen = np.ones(Z.shape[1])
        pen[:free] = 0.0

    def f(b):
        eta = Z @ b
        # log(1 + e^eta) - y eta, stably
        loss = np.logaddexp(0.0, eta) - y * eta
        p = expit(eta)
        return ((w * loss).sum() / W + 0.5 * lam * (pen * b * b).sum(),
                Z.T @ (w * (p - y)) / W + lam * pen * b)

    x0 = np.zeros(Z.shape[1]) if b0 is None or len(b0) != Z.shape[1] else b0
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "gtol": 1e-7})
    return r.x, bool(r.success)


def _parse(term: str) -> tuple[str, str]:
    t, _, g = term.partition("@")
    return t, (g or "all")


def _group_mask(group: str, k: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if group == "all":
        return [("", np.ones(len(k)))]
    if group == "lap1":
        return [("@lap1", (k == 0).astype(float))]
    if group == "later":
        return [("@later", (k >= 1).astype(float))]
    if group == "iv":
        return [(f"@iv{j}", (k == j).astype(float)) for j in range(K)]
    raise ValueError(f"unknown interval group {group!r}")


def combine(h) -> np.ndarray:
    """P(DNF) from interval hazards: 1 - prod_k (1 - h_k)."""
    h = sum(h.values()) if isinstance(h, dict) else np.asarray(h, float)
    return np.clip(1.0 - np.prod(1.0 - h, axis=1), EPS, 1 - EPS)


class LogitDnf:
    """Logistic retirement model: a classifier (``hazard`` False, one row
    per car) or a discrete-time hazard model (one row per car per interval
    at risk, with an unpenalised effect per interval). ``competing``: two
    cause-specific hazards (incident / other), see the module docstring."""

    def __init__(self, terms, lam: float = 1e-3, hazard: bool = False,
                 competing: bool = False, indicators: bool = True, clip: float = 0.02):
        self.terms, self.lam = list(terms), float(lam)
        self.hazard, self.competing = bool(hazard or competing), bool(competing)
        self.indicators, self.clip = indicators, clip
        self.kind = "hazard_cr" if competing else ("hazard" if self.hazard else "logit")
        self.design: rm.Design | None = None
        self.beta: dict = {}
        self.names: list = []
        self.converged = None

    def params(self) -> dict:
        return {"kind": self.kind, "terms": self.terms, "lam": self.lam,
                "indicators": self.indicators, "clip": self.clip}

    # -- design -------------------------------------------------------------
    def _base_terms(self) -> list:
        return list(dict.fromkeys(_parse(t)[0] for t in self.terms))

    def _matrix(self, Z0: np.ndarray, car: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, list]:
        """Interval rows: [1, interval dummies 1..K-1, term x group ...]."""
        d = self.design
        base = list(d.terms)
        ind_of = {t: i for i, t in enumerate(n[:-len(" missing")] for n in d.names
                                             if n.endswith(" missing"))}
        n_terms = len(base)
        cols, names = [np.ones(len(car))], ["intercept"]
        if self.hazard:
            for j in range(1, K):
                cols.append((k == j).astype(float))
                names.append(f"interval {INTERVALS[j]}")
        for t in self.terms:
            bt, g = _parse(t)
            j = base.index(bt)
            for suffix, m in (_group_mask(g, k) if self.hazard else [("", np.ones(len(k)))]):
                cols.append(Z0[car, j] * m)
                names.append(bt + suffix)
                if bt in ind_of:
                    cols.append(Z0[car, n_terms + ind_of[bt]] * m)
                    names.append(f"{bt} missing{suffix}")
        return np.column_stack(cols), names

    def _free(self) -> np.ndarray:
        """Penalty mask: 0 for the intercept, the interval terms and the
        FREE_TERMS (in any interval group), 1 for the rest."""
        return np.array([0.0 if (n == "intercept" or n.startswith("interval ")
                                 or n.split("@")[0] in FREE_TERMS) else 1.0
                         for n in self.names])

    # -- fit / predict -------------------------------------------------------
    def fit(self, data: DnfData, rows) -> "LogitDnf":
        rn = data.race_no
        self.design = rm.Design(self._base_terms(), self.indicators, self.clip).fit(data.X, rn, rows)
        Z0 = self.design.transform(data.X, rn)
        if self.hazard:
            car, k, ev = expand(rows, data.interval)
        else:
            car = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
            k, ev = np.zeros(len(car), int), data.y[car].astype(float)
        M, self.names = self._matrix(Z0, car, k)
        if not self.competing:
            b, ok = fit_logistic(M, ev, lam=self.lam, free=self._free())
            self.beta, self.converged = {"all": b}, ok
            return self
        # Competing risks (Begg-Gray), unknown causes split by EM.
        cz = np.where(ev > 0, data.cause[car], "none")
        unknown = cz == "unknown"
        share = {}
        for c in CAUSES:
            known = (cz == "incident") | (cz == "other")
            num = np.bincount(k[cz == c], minlength=K).astype(float)
            den = np.bincount(k[known], minlength=K).astype(float)
            share[c] = np.where(den > 0, num / np.maximum(den, 1), 0.5)
        w_unknown = {c: share[c][k] for c in CAUSES}
        oks = []
        for step in range(2):
            self.beta = {}
            for c in CAUSES:
                use = (cz == "none") | (cz == c) | unknown
                w = np.where(unknown, w_unknown[c], 1.0)[use]
                yy = (cz[use] != "none").astype(float)
                b, ok = fit_logistic(M[use], yy, w, self.lam, self._free())
                self.beta[c] = b
                oks.append(ok)
            if not unknown.any():
                break
            eta = {c: M[unknown] @ self.beta[c] for c in CAUSES}
            tot = sum(np.exp(eta[c]) for c in CAUSES)
            for c in CAUSES:
                w_unknown[c] = w_unknown[c].copy()
                w_unknown[c][unknown] = np.exp(eta[c]) / tot
        self.converged = all(oks)
        return self

    def hazards(self, data: DnfData) -> np.ndarray | dict:
        """(cars, K) chance of retiring in each interval if still running
        (classifier: one column); competing: {cause: (cars, K)}."""
        Z0 = self.design.transform(data.X, data.race_no)
        n = len(data.X)
        kk = K if self.hazard else 1
        car = np.repeat(np.arange(n), kk)
        k = np.tile(np.arange(kk), n)
        M, _ = self._matrix(Z0, car, k)
        if not self.competing:
            return expit(M @ self.beta["all"]).reshape(n, kk)
        e = {c: np.exp(np.clip(M @ self.beta[c], -30, 30)) for c in CAUSES}
        tot = 1.0 + sum(e.values())
        return {c: (e[c] / tot).reshape(n, kk) for c in CAUSES}

    def predict(self, data: DnfData, n_iter=None) -> np.ndarray:
        return combine(self.hazards(data))

    def predict_all(self, data: DnfData) -> dict:
        return {None: self.predict(data)}

    def hazards_all(self, data: DnfData) -> dict:
        h = self.hazards(data)
        return {None: sum(h.values()) if isinstance(h, dict) else h}

    def coefficients(self) -> pd.DataFrame:
        """Per column: the coefficient per standard deviation of the term
        and per raw unit (natural log-odds), per cause if competing."""
        sd = dict(zip(self.design.names, self.design.std))
        rows = []
        for c, b in self.beta.items():
            for name, v in zip(self.names, b):
                bt = name.split("@")[0]
                s = sd.get(bt, np.nan) if not bt.startswith(("intercept", "interval")) else np.nan
                rows.append({"cause": c, "term": name, "per_sd": v,
                             "per_unit": v / s if np.isfinite(s) and s > 0 else np.nan})
        return pd.DataFrame(rows)

    def to_dict(self) -> dict:
        return {"params": self.params(), "design": self.design.to_dict(), "columns": self.names,
                "beta": {c: b.tolist() for c, b in self.beta.items()},
                "intervals": list(INTERVALS), "edges": list(EDGES)}


# ---------------------------------------------------------------------------
# Gradient-boosted trees (XGBoost)
# ---------------------------------------------------------------------------
class TreeDnf:
    """XGBoost binary:logistic on y_dnf (``hazard`` False; ``offset="elo"``
    starts from logit(ELO's P(DNF)) so the trees fit the correction) or on
    the interval rows (``hazard`` True, the interval number a feature).
    Predictions at every count in ``checkpoints``."""

    def __init__(self, columns, hazard: bool = False, iterations: int = 600, depth: int = 3,
                 lr: float = 0.03, l2: float = 10.0, min_child: float = 20.0,
                 subsample: float = 0.8, colsample: float = 0.8, offset: str | None = None,
                 checkpoints=None, seed: int = 0, threads: int = -1):
        self.columns, self.hazard = list(columns), bool(hazard)
        self.kind = "hazard_xgb" if hazard else "xgb"
        self.iterations, self.depth, self.lr, self.l2 = int(iterations), int(depth), lr, l2
        self.min_child, self.subsample, self.colsample = min_child, subsample, colsample
        self.offset, self.seed, self.threads = offset, seed, threads
        self.checkpoints = sorted(set(int(c) for c in (checkpoints or [iterations])
                                      if c <= iterations))
        self.model = None

    def params(self) -> dict:
        return {"kind": self.kind, "columns": self.columns, "iterations": self.iterations,
                "depth": self.depth, "lr": self.lr, "l2": self.l2, "min_child": self.min_child,
                "subsample": self.subsample, "colsample": self.colsample,
                "offset": self.offset, "seed": self.seed}

    def _frame(self, data: DnfData, car, k) -> pd.DataFrame:
        X = data.X[self.columns].iloc[car].astype(float).reset_index(drop=True)
        if self.hazard:
            X["interval"] = k.astype(float)
        return X

    def _margin(self, data: DnfData, car) -> np.ndarray | None:
        """ELO's P(DNF) as the starting log-odds: for a hazard model spread
        evenly over the intervals, h = 1 - (1 - P)^(1/K)."""
        if self.offset != "elo":
            return None
        p = np.clip(data.p_elo[car], EPS, 1 - EPS)
        return logit(1.0 - (1.0 - p) ** (1.0 / K)) if self.hazard else logit(p)

    def fit(self, data: DnfData, rows) -> "TreeDnf":
        import xgboost as xgb
        if self.hazard:
            car, k, ev = expand(rows, data.interval)
        else:
            car = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
            k, ev = np.zeros(len(car), int), data.y[car].astype(float)
        dm = xgb.DMatrix(self._frame(data, car, k), label=ev, base_margin=self._margin(data, car))
        p = {"objective": "binary:logistic", "max_depth": self.depth, "eta": self.lr,
             "lambda": self.l2, "min_child_weight": self.min_child,
             "subsample": self.subsample, "colsample_bytree": self.colsample,
             "seed": self.seed, "nthread": self.threads if self.threads > 0 else 0,
             "tree_method": "hist",
             # start from the training rate (per interval row for a hazard
             # model, ~5%), not 0.5; ignored with the ELO offset
             "base_score": float(np.clip(ev.mean(), 0.01, 0.99))}
        self.model = xgb.train(p, dm, self.iterations)
        return self

    def hazards(self, data: DnfData, n_iter: int | None = None) -> np.ndarray:
        import xgboost as xgb
        n = len(data.X)
        kk = K if self.hazard else 1
        car = np.repeat(np.arange(n), kk)
        k = np.tile(np.arange(kk), n)
        dm = xgb.DMatrix(self._frame(data, car, k), base_margin=self._margin(data, car))
        h = self.model.predict(dm, iteration_range=(0, n_iter or self.iterations))
        return h.reshape(n, kk)

    def predict(self, data: DnfData, n_iter: int | None = None) -> np.ndarray:
        return combine(self.hazards(data, n_iter))

    def predict_all(self, data: DnfData) -> dict:
        return {c: self.predict(data, c) for c in self.checkpoints}

    def hazards_all(self, data: DnfData) -> dict:
        return {c: self.hazards(data, c) for c in self.checkpoints}

    def importance(self, data: DnfData, rows) -> pd.DataFrame:
        """Mean |SHAP| per feature (log-odds) on ``rows`` (interval rows for
        a hazard model) and XGBoost's total gain share."""
        import xgboost as xgb
        if self.hazard:
            car, k, _ = expand(rows, data.interval)
        else:
            car = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
            k = np.zeros(len(car), int)
        X = self._frame(data, car, k)
        shap = self.model.predict(xgb.DMatrix(X, base_margin=self._margin(data, car)),
                                  pred_contribs=True)[:, :-1]
        gain = self.model.get_score(importance_type="total_gain")
        own = np.array([gain.get(c, 0.0) for c in X.columns])
        own = 100 * own / own.sum() if own.sum() > 0 else own
        out = pd.DataFrame({"feature": list(X.columns), "mean_abs_shap": np.abs(shap).mean(axis=0),
                            "xgb_total_gain_pct": own})
        return out.sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    def save(self, stem) -> list:
        p = f"{stem}.ubj"
        self.model.save_model(p)
        return [p]


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
@dataclass
class WalkForward:
    """Out-of-sample P(DNF) per row (NaN outside the predicted seasons),
    per iteration checkpoint (one key, None, for the logits), and for a
    hazard model the (rows, K) interval hazards (``h``, summed over causes
    for hazard_cr)."""
    p: dict
    seasons: list
    seconds: float
    fits: list = field(default_factory=list)
    h: dict = field(default_factory=dict)


def walk_forward(data: DnfData, make_model, first: int = FIRST, last: int | None = None,
                 train_start: int = TRAIN_START, progress=None) -> WalkForward:
    """For each season s in first .. last: train ``make_model()`` on
    train_start .. s-1, predict season s."""
    say = progress or (lambda *_: None)
    last = data.latest_year if last is None else last
    y = data.year
    out: dict = {}
    t0 = time.perf_counter()
    seasons = [s for s in range(first, last + 1)
               if (y == s).any() and ((y >= train_start) & (y < s)).any()]
    fits, hz = [], {}
    for s in seasons:
        m = make_model()
        m.fit(data, (y >= train_start) & (y < s))
        r = y == s
        if getattr(m, "hazard", False):
            for k, h in m.hazards_all(data).items():
                arr = hz.setdefault(k, np.full((len(y), K), np.nan))
                arr[r] = h[r]
                pa = out.setdefault(k, np.full(len(y), np.nan))
                pa[r] = combine(h[r])
        else:
            for k, v in m.predict_all(data).items():
                arr = out.setdefault(k, np.full(len(y), np.nan))
                arr[r] = v[r]
        fits.append({"season": s, "converged": getattr(m, "converged", None)})
        say(f"    {s} [{time.perf_counter() - t0:.0f} s]")
    return WalkForward(out, seasons, time.perf_counter() - t0, fits, hz)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def entry_ll(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def race_finishers(data: DnfData, p, corr: float, rows) -> pd.DataFrame:
    """Per race in ``rows``: the exact distribution of finishers (shared
    race factor ``corr``), scored: fin_ll, expected, variance, actual."""
    f = rm.subset(data.fields, rows)
    q = np.asarray(p, float)[np.flatnonzero(rows)]
    fin = (f["finish"].to_numpy() > 0)
    starts, ends = cal.race_bounds(f)
    out = []
    for a, b in zip(starts, ends):
        d = finishers_distribution(q[a:b], corr)
        m = np.arange(len(d))
        ex = float((d * m).sum())
        act = int(fin[a:b].sum())
        out.append({"raceId": f["raceId"].iat[a], "year": f["year"].iat[a], "n": b - a,
                    "finishers": act, "expected": ex,
                    "var": float((d * (m - ex) ** 2).sum()), "sq_err": (act - ex) ** 2,
                    "fin_ll": -math.log(max(d[act], 1e-12))})
    return pd.DataFrame(out)


def fit_race_corr(data: DnfData, p, rows, grid=CORR_GRID) -> tuple[float, pd.DataFrame]:
    """The shared race factor with the lowest finisher-count log loss on
    ``rows``' races (exact distributions; refined to 0.005 around the best
    grid point)."""
    res = []

    def score(c):
        t = race_finishers(data, p, c, rows)
        res.append({"corr": c, "fin_ll": t["fin_ll"].mean(),
                    "var_ratio": t["sq_err"].sum() / t["var"].sum()})
        return res[-1]["fin_ll"]

    best = min(grid, key=score)
    fine = [c for c in np.round(np.arange(best - 0.01, best + 0.0101, 0.005), 4)
            if c >= 0 and c not in grid]
    for c in fine:
        score(c)
    t = pd.DataFrame(res).sort_values("corr").reset_index(drop=True)
    return float(t.loc[t["fin_ll"].idxmin(), "corr"]), t


def dnf_scores(data: DnfData, p, rows, corr: float | None = None) -> dict:
    """Retirement scores of P(DNF) ``p`` on ``rows``: dnf_ll, Brier, AUC
    (pooled and within race), mean predicted vs actual rate and, with
    ``corr``, the finisher count (fin_ll, variance ratio)."""
    r = np.flatnonzero(rows)
    q, y = np.asarray(p, float)[r], data.y[r]
    out = {"entries": len(r), "races": int(pd.unique(data.race_no[r]).size),
           "dnf_ll": float(entry_ll(q, y).mean()), "dnf_brier": float(((q - y) ** 2).mean()),
           "auc": _auc(q, y), "auc_race": _auc_within(q, y, data.race_no[r]),
           "predicted": float(q.mean()), "actual": float(y.mean())}
    if corr is not None:
        t = race_finishers(data, p, corr, rows)
        out.update(fin_ll=float(t["fin_ll"].mean()),
                   fin_var_ratio=float(t["sq_err"].sum() / t["var"].sum()), corr=corr)
    return out


def race_sums(data: DnfData, p, rows) -> pd.DataFrame:
    """Per race: summed dnf log loss and Brier and the entries (for the
    bootstrap)."""
    r = np.flatnonzero(rows)
    q, y = np.asarray(p, float)[r], data.y[r]
    t = pd.DataFrame({"race": data.race_no[r], "dnf_ll": entry_ll(q, y), "dnf_brier": (q - y) ** 2,
                      "entries": 1.0})
    return t.groupby("race").sum()


def bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, metric: str = "dnf_ll", reps: int = 2000,
                   seed: int = 1, level: float = 0.95) -> tuple[float, float]:
    """Interval of the difference a - b of a pooled per-entry score,
    resampling races in pairs."""
    if not reps:
        return np.nan, np.nan
    b = b.loc[a.index]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    an, ad = a[metric].to_numpy()[idx].sum(1), a["entries"].to_numpy()[idx].sum(1)
    bn, bd = b[metric].to_numpy()[idx].sum(1), b["entries"].to_numpy()[idx].sum(1)
    lo, hi = np.quantile(an / ad - bn / bd, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def groups_of(data: DnfData) -> dict:
    """Row masks for the calibration bands: every era, and the first
    ERA_START_RACES races of each rules era."""
    y = data.year
    out = {}
    for a, b in ((2003, 2008), (2009, 2013), (2014, 2016), (2017, 2021), (2022, 2025),
                 (2026, 2100)):
        out[f"{a}-{b if b < 2100 else ''}".rstrip("-") + ("+" if b == 2100 else "")] = \
            (y >= a) & (y <= b)
    out["era start (first 7 races)"] = data.X["era_early"].to_numpy() > 0
    return out


DNF_BANDS = (0.0, 0.05, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0)


def dnf_bands(data: DnfData, preds: dict, masks: dict, edges=DNF_BANDS) -> pd.DataFrame:
    """Calibration bands of P(DNF) per predictor, period and group (all,
    era, era start)."""
    out = []
    for name, p in preds.items():
        for label, m in masks.items():
            groups = {"all": m, **{g: m & gm for g, gm in groups_of(data).items()}}
            for g, gm in groups.items():
                ok = gm & ~np.isnan(p)
                if not ok.any():
                    continue
                t = cal.calibration_bands(p[ok], data.y[ok], edges)
                t.insert(0, "group", g)
                t.insert(0, "period", label)
                t.insert(0, "predictor", name)
                out.append(t)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# End to end: the race simulation with another P(DNF)
# ---------------------------------------------------------------------------
def order_model(data: DnfData, order: str) -> tuple[np.ndarray, dict, np.ndarray]:
    """(x_main per row, {season: Temperature}, rows) of a finishing-order
    model: "elo" (ELO's strengths, its scale 525 and top scale 400 over 3
    places, every race from FIRST) or a step 6b model's cached table
    (strength = t x score x 525 / ln 10 with its season temperatures from
    rank_models_temperatures_<stage>.csv)."""
    cfg = data.cfg
    if order == "elo":
        x = cal.strength_of(data.fields, cfg.finish_car_weight) * rm.LN10 / cfg.finish_scale
        rows = data.year >= FIRST
        t = rm.Temperature(1.0, cfg.finish_scale / cfg.finish_top_scale, cfg.finish_top_places)
        return x, {int(s): t for s in np.unique(data.year[rows])}, rows
    table = rm.read_table(order, data.stage)
    if table is None:
        raise FileNotFoundError(f"no {order} table for {data.stage}: run train_rank_models.py")
    path = config.OUTPUT_DIR / f"rank_models_temperatures_{data.stage}.csv"
    tt = pd.read_csv(path)
    tt = tt[tt["model"] == order]
    temps = {int(r.season): rm.Temperature(r.t, r.t_top, int(r.top_places), int(r.fit_places))
             for r in tt.itertuples()}
    first = int(table["year"].min())
    rows = data.year >= first
    f = data.fields[rows]
    if not (np.array_equal(table["raceId"].to_numpy(), f["raceId"].to_numpy())
            and np.array_equal(table["driverId"].to_numpy(), f["driverId"].to_numpy())):
        raise ValueError(f"the {order} table's rows differ from the fields (rerun step 6b)")
    x = np.full(len(data.fields), np.nan)
    x[rows] = table["strength"].to_numpy(float) * rm.LN10 / cfg.finish_scale
    return x, temps, rows


def simulate(data: DnfData, p, corr: float, order: tuple, rows=None, n_sims: int = N_SIMS,
             seed: int | None = SEED) -> tuple[pd.DataFrame, cal.Pred]:
    """The race simulation of ``rows`` (default: the order model's rows)
    with retirement chances ``p`` and shared race factor ``corr``, and the
    finishing order of ``order`` (from ``order_model``). Every race has its
    own seed and its cars in ELO's pre-race order (rank_models.
    simulate_model), so the same p gives exactly the order model's table."""
    x, temps, orows = order
    rows = orows if rows is None else rows
    base = replace(data.base, p_dnf=np.asarray(p, float), cfg=replace(data.cfg, dnf_race_corr=corr))
    return rm.simulate_model(base, x, temps, rows, n_sims, seed)


# ---------------------------------------------------------------------------
# Saved models and tables
# ---------------------------------------------------------------------------
def table_name(order: str, dnf: str) -> str:
    """'xgb+hazard': a finishing-order model plus a retirement model."""
    return f"{order}+{dnf}"


def save_model(model, name: str, stage: str, info: dict) -> list:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    stem = MODEL_DIR / f"dnf_{name}_{stage}"
    meta = {"name": name, "stage": stage, **info}
    files = []
    if isinstance(model, LogitDnf):
        meta["model"] = model.to_dict()
    elif model is not None:
        meta["model"] = model.params()
        files += model.save(stem)
    p = f"{stem}.json"
    with open(p, "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    return [p] + files


def read_table(order: str, dnf: str, stage: str) -> pd.DataFrame | None:
    """A cached order + retirement prediction table (cached_predictions'
    columns), or None if it hasn't been built (``py train_dnf_models.py``)."""
    return rm.read_table(table_name(order, dnf), stage)


__all__ = ["load", "LogitDnf", "TreeDnf", "walk_forward", "dnf_scores", "fit_race_corr",
           "simulate", "order_model", "life_table", "expand", "read_table", "asdict"]
