"""Train and score the retirement models (step 6c) against the ELO
retirement model, on retirements and end to end in the race simulation.

    py train_dnf_models.py                                  # both stages, every model (~23 min)
    py train_dnf_models.py --stage post_quali --models logit,hazard
    py train_dnf_models.py --stage pre --models hazard --hazard-sets full --lam 0.001
    py train_dnf_models.py --models logit,hazard --train-start 1970 1980 1990 --no-save
    py train_dnf_models.py --models logit --no-sim --boot 0 --no-save    # a quick look

What it does, per stage ("post_quali" first, then "pre")
--------------------------------------------------------
1. Loads the calibration fields, ELO's prediction table and the step 6a
   features (cached by the earlier steps), with each car's retirement label,
   the interval of the race it stopped in and the cause.
2. For every model and every setting in its grid (term set, penalty,
   trees, training start): a season-by-season walk-forward (train on
   --train-start .. s-1, predict season s, from --first to the latest
   season). The setting with the lowest retirement log loss on --score
   (2005-2022) is chosen; 2023 on is the holdout.
3. Refits the shared race factor (dnf_race_corr) for every P(DNF), ELO's
   included, on the --score races by the log loss of the number of
   finishers (exact distributions).
4. Scores retirements: log loss, Brier, AUC (pooled and within race),
   mean predicted vs actual, the number of finishers (fin_ll, variance
   ratio), over the tuning seasons, the holdout and the first 7 races of a
   rules era; calibration bands by era.
5. End to end: simulates every race of the order model's table (2004 on
   after qualifying, 2003 on pre-race) with each P(DNF) and its race
   factor and the finishing order of --order (default: 6b's xgb after
   qualifying, ELO pre-race), same seeds; scores win / podium / points log
   loss and Brier and RPS against the same order with ELO's retirements.
6. Verdict. A model is kept if it beats ELO's retirement chance on log
   loss over the tuning seasons, is no worse on the holdout, and doesn't
   hurt the end-to-end scores (no win / podium / points / RPS score
   significantly worse, 95% paired interval above 0, in either period).
   The kept model with the lowest tuning log loss is recommended.
7. Fits the final models on --train-start .. the latest season, saves
   them and their prediction tables, and reports what the hazard model
   learned (hazard by interval and era, lap-1 risk by grid slot).

Options
-------
  --stage pre|post_quali|both       (both)
  --models LIST                     logit,hazard,hazard_cr,xgb,hazard_xgb (default: all)
  --logit-sets A B                  term sets for logit (f1elo/dnf_models.py LOGIT_SETS;
                                    default: elo rates race full)
  --hazard-sets A B                 term sets for hazard / hazard_cr (HAZARD_SETS;
                                    default: elo race full for hazard, full for hazard_cr)
  --terms a,b@lap1,c*d              custom terms (replaces the sets for every logit model)
  --lam X [X ...]                   L2 penalty grid (0.0003 0.001 0.003 0.01)
  --clip X                          winsorising quantile (0.02)
  --depth N [N ...]                 tree depth grid (2)
  --lr X                            learning rate (0.02)
  --l2 X, --min-child X             leaf L2 (10), min child weight (20)
  --iterations N, --checkpoints N   most trees (1000) and the counts predicted at
                                    (100 200 300 500 700 1000)
  --offset elo|none                 trees start from ELO's P(DNF) (elo)
  --train-start Y [Y ...]           training start grid (1990)
  --first Y                         first walk-forward season (2003)
  --score Y1-Y2                     tuning seasons (2005-2022)
  --order elo|xgb|logit|...         finishing order for the end-to-end check (xgb after
                                    qualifying, elo pre-race); any 6b model with a table
  --corr X [X ...]                  race-factor grid (0 .01 .02 .03 .04 .05 .06 .08 .1)
  --sims N, --seed N                simulations per race (10000), seed (0)
  --boot N                          bootstrap resamples (2000; 0 = none)
  --no-sim                          skip the end-to-end simulation
  --no-save                         don't write anything
  --threads N                       CPU threads for the trees (all)

Writes (output/, gitignored)
----------------------------
  race_predictions_<order>+<model>_<stage>.parquet (+ .json)  the order model's table
                      with this P(DNF) and race factor: exactly cached_predictions'
                      columns, races from 2004 (post_quali) / 2003 (pre); the .json has the settings and
                      `recommended`
  dnf_models_tuning_<stage>.csv       every setting tried, walk-forward scores
  dnf_models_scores_<stage>.csv       retirement scores: predictor x period, with
                                      the log-loss difference vs ELO (95% CI)
  dnf_models_sim_scores_<stage>.csv   end-to-end scores (rank_models.compare format)
  dnf_models_corr_<stage>.csv         finisher-count log loss per race factor
  dnf_models_bands_<stage>.csv        calibration bands of P(DNF), by era and era start
  dnf_models_finishers_<stage>.csv    retirements per race: actual vs predicted counts
  dnf_models_hazard_<stage>.csv       observed vs predicted hazard per interval and era
  dnf_models_grid_<stage>.csv         lap-1 and later hazard by grid slot (post_quali)
  dnf_models_importance_<stage>.csv   logit coefficients, tree mean |SHAP|
  models/dnf_<model>_<stage>.json (+ .ubj)  the final models, with their race factor
"""
from __future__ import annotations

import argparse
import itertools
import time
import warnings

import numpy as np
import pandas as pd

from f1elo import calibration as cal
from f1elo import config
from f1elo import dnf_models as dm
from f1elo import rank_models as rm
from f1elo.backtest import parse_period
from f1elo.simulate import finishers_distribution

MODELS = ("logit", "hazard", "hazard_cr", "xgb", "hazard_xgb")
SIMPLE = {m: i for i, m in enumerate(MODELS)}
SHOW = rm.SHOW
HEAD = {"win_ll": "win ll", "podium_ll": "podium ll", "podium_brier": "podium br",
        "points_ll": "points ll", "points_brier": "points br", "rps": "rps"}
DNF_SHOW = ["dnf_ll", "dnf_brier", "auc", "auc_race", "predicted", "actual", "fin_ll",
            "fin_var_ratio"]


# ---------------------------------------------------------------------------
# Candidates and tuning
# ---------------------------------------------------------------------------
def candidates(kind: str, data: dm.DnfData, args) -> list[tuple[dict, callable]]:
    out = []
    if kind in ("logit", "hazard", "hazard_cr"):
        if args.terms:
            sets = {"custom": args.terms.split(",")}
        elif kind == "logit":
            sets = {s: dm.LOGIT_SETS[s] for s in args.logit_sets}
        else:
            names = args.hazard_sets or (["elo", "race", "full"] if kind == "hazard" else ["full"])
            sets = {s: dm.HAZARD_SETS[s] for s in names}
        for (sname, terms), lam, ts in itertools.product(sets.items(), args.lam, args.train_start):
            terms = dm.stage_terms(terms, data.stage)
            s = {"set": sname, "lam": lam, "train_start": ts, "terms": ",".join(terms)}
            out.append((s, lambda terms=terms, lam=lam: dm.LogitDnf(
                terms, lam, hazard=kind != "logit", competing=kind == "hazard_cr",
                clip=args.clip)))
        return out
    cols = dm.tree_columns(data)
    offset = None if args.offset == "none" else args.offset
    for depth, ts in itertools.product(args.depth, args.train_start):
        s = {"depth": depth, "lr": args.lr, "l2": args.l2, "min_child": args.min_child,
             "offset": args.offset, "train_start": ts, "features": len(cols)}
        out.append((s, lambda depth=depth: dm.TreeDnf(
            cols, kind == "hazard_xgb", args.iterations, depth, args.lr, args.l2,
            args.min_child, offset=offset, checkpoints=args.checkpoints,
            threads=args.threads)))
    return out


def text(s: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in s.items() if k not in ("terms", "features"))


def tune(kind, data, args, tune_rows, hold_rows) -> dict:
    rows, best = [], None
    for settings, make in candidates(kind, data, args):
        t0 = time.perf_counter()
        wf = dm.walk_forward(data, make, args.first, None, settings["train_start"])
        for k, p in wf.p.items():
            a, b = dm.dnf_scores(data, p, tune_rows), dm.dnf_scores(data, p, hold_rows)
            rows.append({"model": kind, **settings, "iterations": k,
                         "tune_dnf_ll": a["dnf_ll"], "tune_auc_race": a["auc_race"],
                         "hold_dnf_ll": b["dnf_ll"], "hold_auc_race": b["auc_race"],
                         "converged": all(f["converged"] is not False for f in wf.fits),
                         "seconds": round(wf.seconds, 1)})
            if best is None or a["dnf_ll"] < best["tune_dnf_ll"]:
                best = {"settings": settings, "make": make, "n_iter": k, "p": p,
                        "h": wf.h.get(k), "tune_dnf_ll": a["dnf_ll"]}
        got = min(r["tune_dnf_ll"] for r in rows[-len(wf.p):])
        print(f"    {kind} {text(settings)}: tune log loss {got:.4f} "
              f"[{time.perf_counter() - t0:.0f} s]", flush=True)
    best["tuning"] = rows
    return best


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def print_dnf(scores: pd.DataFrame) -> None:
    for label in dict.fromkeys(scores["period"]):
        t = scores[scores["period"] == label]
        print(f"\n{label}: {int(t['races'].iloc[0])} races, {int(t['entries'].iloc[0])} entries "
              "(log loss diff vs ELO, 95% CI)")
        w = max(len(n) for n in t["predictor"]) + 2
        print(" " * w + f"{'dnf ll':>30}{'brier':>9}{'auc':>8}{'auc race':>9}{'pred':>8}"
              f"{'actual':>8}{'fin ll':>8}{'var ratio':>10}{'corr':>7}")
        for r in t.itertuples():
            cell = f"{r.dnf_ll:.4f}"
            if pd.notna(r.diff):
                cell += f" [{r.diff:+.4f} {r.diff_lo:+.4f}..{r.diff_hi:+.4f}]"
            print(f"{r.predictor:<{w}}{cell:>30}{r.dnf_brier:>9.4f}{r.auc:>8.3f}{r.auc_race:>9.3f}"
                  f"{r.predicted:>8.3f}{r.actual:>8.3f}{r.fin_ll:>8.3f}{r.fin_var_ratio:>10.2f}"
                  f"{r.corr:>7.3f}")


def print_sim(scores: pd.DataFrame, ref: str) -> None:
    for label in dict.fromkeys(scores["period"]):
        t = scores[scores["period"] == label]
        print(f"\n{label}: {int(t['races'].iloc[0])} races (lower is better; [diff vs {ref}, 95% CI])")
        names = list(dict.fromkeys(t["predictor"]))
        w = max(len(n) for n in names) + 2
        print(" " * w + "".join(f"{HEAD[m]:>26}" for m in SHOW))
        for n in names:
            line = f"{n:<{w}}"
            for m in SHOW:
                r = t[(t["predictor"] == n) & (t["metric"] == m)].iloc[0]
                cell = f"{r['value']:.4f}"
                if "diff" in r and pd.notna(r.get("diff")):
                    cell += f" [{r['diff']:+.4f} {r['diff_lo']:+.3f}..{r['diff_hi']:+.3f}]"
                line += f"{cell:>26}"
            print(line)


def verdict(dnf_scores, sim_scores, names, tune_label, hold_label, ref_sim) -> tuple:
    def val(p, label):
        r = dnf_scores[(dnf_scores["predictor"] == p) & (dnf_scores["period"] == label)]
        return float(r["dnf_ll"].iloc[0])

    lines, ok = [], []
    for p in names:
        why = []
        if val(p, tune_label) >= val("elo", tune_label):
            why.append(f"not better than ELO on log loss ({tune_label})")
        if val(p, hold_label) > val("elo", hold_label):
            why.append(f"worse than ELO on log loss ({hold_label})")
        if sim_scores is not None:
            s = sim_scores[(sim_scores["predictor"] == p) & (sim_scores["reference"] == ref_sim)]
            bad = s[s["diff_lo"] > 0] if "diff_lo" in s else s.iloc[0:0]
            if len(bad):
                why.append("end to end significantly worse on "
                           + ", ".join(f"{r.metric} ({r.period.split(' ')[0]})"
                                       for r in bad.itertuples()))
        if why:
            lines.append(f"  {p}: no - {'; '.join(why)}")
        else:
            ok.append(p)
            lines.append(f"  {p}: kept (log loss {val(p, tune_label):.4f} / {val(p, hold_label):.4f} "
                         f"vs ELO {val('elo', tune_label):.4f} / {val('elo', hold_label):.4f})")
    best = min(ok, key=lambda p: val(p, tune_label)) if ok else None
    return best, lines, ok


def hazard_report(data, wf_p, hz_wf, rows_all) -> pd.DataFrame:
    """Observed hazard per interval by era, next to the walk-forward
    model's mean predicted hazard over the cars at risk."""
    era = pd.cut(data.year, [2002, 2004, 2013, 2021, 2100],
                 labels=["2003-2004", "2005-2013", "2014-2021", "2022+"]).astype(str)
    obs = dm.life_table(data, rows_all, era)
    if hz_wf is None:
        return obs
    car, k, _ = dm.expand(rows_all & ~np.isnan(wf_p), data.interval)
    t = pd.DataFrame({"group": era[car], "interval": [dm.INTERVALS[i] for i in k],
                      "predicted": hz_wf[car, k]})
    pred = t.groupby(["group", "interval"])["predicted"].mean().reset_index()
    return obs.merge(pred, on=["group", "interval"], how="left")


def grid_report(data, hz, rows) -> pd.DataFrame:
    """Lap-1 and later hazard by grid slot (fifths of the grid): observed
    and the model's mean (walk-forward hazards)."""
    slot = data.X["q_grid_slot"].to_numpy(float)
    bins = pd.cut(slot, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0],
                  labels=["front fifth", "2nd", "3rd", "4th", "back fifth"]).astype(str)
    r = rows & ~np.isnan(hz[:, 0])
    out = []
    for b in ["front fifth", "2nd", "3rd", "4th", "back fifth"]:
        m = r & (bins == b)
        lap1_obs = float((data.interval[m] == 0).mean())
        later_risk = m & (data.interval > 0)
        later_obs = float(((data.interval[later_risk] < dm.K)).mean())
        later_pred = float((1 - np.prod(1 - hz[later_risk][:, 1:], axis=1)).mean())
        out.append({"grid": b, "cars": int(m.sum()), "lap1_observed": lap1_obs,
                    "lap1_predicted": float(hz[m, 0].mean()),
                    "later_observed": later_obs, "later_predicted": later_pred})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# One stage
# ---------------------------------------------------------------------------
def run_stage(stage, args) -> None:
    t0 = time.time()
    print(f"\n{'=' * 28} {stage.upper()} {'=' * 28}")
    data = dm.load(stage, progress=print)
    latest = data.latest_year
    tune_rows = data.rows(*args.score)
    hold_rows = data.rows(dm.HOLDOUT_START, latest)
    tune_label = f"{args.score[0]}-{args.score[1]} (walk-forward)"
    hold_label = f"{dm.HOLDOUT_START}-{latest} (holdout)"
    early = data.X["era_early"].to_numpy() > 0
    periods = {tune_label: tune_rows, hold_label: hold_rows,
               f"{args.score[0]}-{args.score[1]} era starts (first 7 races)": tune_rows & early,
               f"{dm.HOLDOUT_START}-{latest} era starts (first 7 races)": hold_rows & early}

    # ----- tune every model -----
    tuning, chosen = [], {}
    for kind in args.models:
        print(f"\n--- {kind}: walk-forward {args.first}-{latest}, settings chosen on "
              f"{args.score[0]}-{args.score[1]} ---")
        best = tune(kind, data, args, tune_rows, hold_rows)
        tuning += best["tuning"]
        print(f"  chosen: {text(best['settings'])}"
              + (f", {best['n_iter']} trees" if best["n_iter"] else ""))
        chosen[kind] = best

    preds = {"elo": data.p_elo, "base rate": data.X["dnf_base"].to_numpy(float)}
    for kind, b in chosen.items():
        preds[kind] = b["p"]
    scored = data.year >= args.first
    for k in preds:
        preds[k] = np.where(scored, preds[k], np.nan)

    # ----- race factor -----
    print(f"\n  shared race factor, refitted on {args.score[0]}-{args.score[1]} by the "
          "finisher-count log loss:")
    corr, corr_rows = {}, []
    for name, p in preds.items():
        c, t = dm.fit_race_corr(data, p, tune_rows, args.corr)
        corr[name] = c
        corr_rows.append(t.assign(predictor=name))
        r = t.set_index("corr")
        print(f"    {name:<12} {c:.3f}  (fin ll {r.loc[c, 'fin_ll']:.4f}, var ratio "
              f"{r.loc[c, 'var_ratio']:.2f}; at 0 {r.loc[0.0, 'fin_ll']:.4f} / "
              f"{r.loc[0.0, 'var_ratio']:.2f}; at 0.04 {r.loc[0.04, 'fin_ll']:.4f} / "
              f"{r.loc[0.04, 'var_ratio']:.2f})")

    # ----- retirement scores -----
    rows_out = []
    sums = {n: {lab: dm.race_sums(data, p, m) for lab, m in periods.items()}
            for n, p in preds.items()}
    for label, m in periods.items():
        for name, p in preds.items():
            s = dm.dnf_scores(data, p, m, corr[name])
            row = {"predictor": name, "period": label, **s}
            if name != "elo":
                row["diff"] = s["dnf_ll"] - dm.dnf_scores(data, preds["elo"], m)["dnf_ll"]
                row["diff_lo"], row["diff_hi"] = dm.bootstrap_diff(
                    sums[name][label], sums["elo"][label], reps=args.boot)
            rows_out.append(row)
    dnf_table = pd.DataFrame(rows_out)
    for c in ("diff", "diff_lo", "diff_hi"):
        if c not in dnf_table:
            dnf_table[c] = np.nan
    print(f"\n=== {stage}: retirement scores (each P(DNF) with its own race factor) ===")
    print_dnf(dnf_table)
    bands = dm.dnf_bands(data, preds, {tune_label: tune_rows, hold_label: hold_rows})

    # Retirements per race, actual vs predicted.
    fin_rows = []
    for name, p in preds.items():
        for label, m in ((tune_label, tune_rows), (hold_label, hold_rows)):
            f = rm.subset(data.fields, m)
            q = p[np.flatnonzero(m)]
            starts, ends = cal.race_bounds(f)
            act = np.zeros(30)
            pr = np.zeros(30)
            for a, b in zip(starts, ends):
                d = finishers_distribution(q[a:b], corr[name])[::-1]   # retirements
                pr[:len(d)] += d
                act[int((f["finish"].to_numpy()[a:b] == 0).sum())] += 1
            for i in range(30):
                fin_rows.append({"predictor": name, "period": label, "retirements": i,
                                 "actual_races": act[i], "predicted_races": pr[i]})
    fin_table = pd.DataFrame(fin_rows)

    # ----- end to end -----
    sim_scores, tables, sim_preds = None, {}, {}
    order = args.order or ("xgb" if stage == "post_quali" else "elo")
    if not args.no_sim:
        om = dm.order_model(data, order)
        rows = om[2] & (data.year >= args.first)
        full_table = bool(np.array_equal(rows, om[2]))
        f = rm.subset(data.fields, rows)
        masks = {tune_label: cal.race_mask(f, args.score),
                 hold_label: cal.race_mask(f, (dm.HOLDOUT_START, latest))}
        print(f"\n  simulating {f['race_no'].nunique()} races x {args.sims:,} with the {order} "
              "finishing order and each P(DNF) ...", flush=True)
        ref = f"{order} order, elo retirements"
        tables["elo"], sim_preds[ref] = dm.simulate(data, data.p_elo, data.cfg.dnf_race_corr, om,
                                                    rows, args.sims, args.seed)
        # The same with ELO's P(DNF) and its refitted factor (what the refit alone does).
        _, sim_preds[f"elo retirements, corr {corr['elo']:.3f}"] = dm.simulate(
            data, data.p_elo, corr["elo"], om, rows, args.sims, args.seed)
        for name in chosen:
            tables[name], sim_preds[name] = dm.simulate(data, preds[name], corr[name], om,
                                                        rows, args.sims, args.seed)
        if full_table:
            cached = (rm.read_table(order, stage) if order != "elo"
                      else data.base.elo[rows].reset_index(drop=True))
            same = float(np.abs(cached["DNF"].to_numpy() - tables["elo"]["DNF"].to_numpy()).max())
            print(f"  check: {order} with ELO's retirements reproduces its cached table "
                  f"(max |DNF diff| {same:.1e})")
        sim_scores = rm.compare(f, sim_preds, masks, ref, args.boot)
        sim_scores.insert(0, "reference", ref)
        print(f"\n=== {stage}: end to end, {order} finishing order, each P(DNF) with its own "
              "race factor ===")
        print_sim(sim_scores, ref)

    # ----- verdict -----
    names = list(chosen)
    best, lines, ok = verdict(dnf_table, sim_scores, names, tune_label, hold_label,
                              f"{order} order, elo retirements")
    print("\nVerdict (beats ELO's retirement chance on tuning log loss, no worse on the "
          "holdout, end to end not significantly worse anywhere):")
    print("\n".join(lines))
    if best and len(ok) > 1:
        others = sorted(ok, key=lambda p: SIMPLE[p])
        for o in others:
            if o == best:
                continue
            lo, hi = dm.bootstrap_diff(sums[best][tune_label], sums[o][tune_label],
                                       reps=args.boot or 2000)
            d = (dnf_table.query("predictor == @best and period == @tune_label")["dnf_ll"].iloc[0]
                 - dnf_table.query("predictor == @o and period == @tune_label")["dnf_ll"].iloc[0])
            print(f"  {best} vs {o} (tuning log loss): {d:+.4f} ({lo:+.4f} .. {hi:+.4f})")
    print(f"  -> recommended retirement model ({stage}): {best or 'none (keep ELO)'}")

    # ----- final models, what they learned -----
    imp, hz_rows, grid_rows = [], [], []
    finals = {}
    for kind, b in chosen.items():
        ts = b["settings"]["train_start"]
        m = b["make"]()
        if isinstance(m, dm.TreeDnf):
            m.iterations, m.checkpoints = b["n_iter"], [b["n_iter"]]
        m.fit(data, (data.year >= ts) & (data.year <= latest))
        finals[kind] = m
        if isinstance(m, dm.LogitDnf):
            co = m.coefficients()
            co.insert(0, "model", kind)
            imp.append(co)
        else:
            im = m.importance(data, data.rows(args.score[0], latest))
            im.insert(0, "model", kind)
            imp.append(im)
    rows_all = data.rows(args.first, latest)
    for kind in [k for k in ("hazard", "hazard_cr", "hazard_xgb") if k in chosen]:
        hz = chosen[kind]["h"]
        hz_rows.append(hazard_report(data, chosen[kind]["p"], hz, rows_all).assign(model=kind))
        if stage == "post_quali":
            grid_rows.append(grid_report(data, hz, rows_all).assign(model=kind))
    if not hz_rows:
        hz_rows.append(hazard_report(data, None, None, rows_all).assign(model="observed"))
    hz_table = pd.concat(hz_rows, ignore_index=True)
    show = "hazard" if "hazard" in chosen else None
    if show:
        print(f"\n--- what {show} learned ({stage}): hazard per interval (walk-forward, "
              f"{args.first}-{latest}), observed vs predicted ---")
        t = hz_table[hz_table["model"] == show]
        piv = t.pivot(index="group", columns="interval", values=["hazard", "predicted"])
        piv = piv.reindex(columns=pd.MultiIndex.from_product([["hazard", "predicted"],
                                                              dm.INTERVALS]))
        print(piv.to_string(float_format=lambda v: f"{v:.4f}"))
        print("  share of retirements by cause (known causes), per interval:")
        print(t.pivot(index="group", columns="interval", values="incident_share")
              .reindex(columns=list(dm.INTERVALS)).to_string(float_format=lambda v: f"{v:.2f}"))
        if grid_rows:
            g = pd.concat(grid_rows)
            print("  by grid slot:")
            print(g[g["model"] == show].drop(columns="model").to_string(
                index=False, float_format=lambda v: f"{v:.4f}"))
        co = [c for c in imp if c["model"].iloc[0] == show][0]
        print(f"  coefficients (final model, per sd of each term, log-odds):")
        print(co[["cause", "term", "per_sd", "per_unit"]].to_string(
            index=False, float_format=lambda v: f"{v:+.4f}"))

    if not args.no_save:
        out = config.OUTPUT_DIR
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(tuning).assign(stage=stage).to_csv(out / f"dnf_models_tuning_{stage}.csv",
                                                        index=False)
        dnf_table.insert(0, "stage", stage)
        dnf_table.to_csv(out / f"dnf_models_scores_{stage}.csv", index=False)
        pd.concat(corr_rows).assign(stage=stage).to_csv(out / f"dnf_models_corr_{stage}.csv",
                                                        index=False)
        bands.insert(0, "stage", stage)
        bands.to_csv(out / f"dnf_models_bands_{stage}.csv", index=False)
        fin_table.assign(stage=stage).to_csv(out / f"dnf_models_finishers_{stage}.csv", index=False)
        hz_table.assign(stage=stage).to_csv(out / f"dnf_models_hazard_{stage}.csv", index=False)
        if grid_rows:
            pd.concat(grid_rows).assign(stage=stage).to_csv(out / f"dnf_models_grid_{stage}.csv",
                                                            index=False)
        if imp:
            pd.concat(imp, ignore_index=True).assign(stage=stage).to_csv(
                out / f"dnf_models_importance_{stage}.csv", index=False)
        if sim_scores is not None:
            sim_scores.insert(0, "stage", stage)
            sim_scores.to_csv(out / f"dnf_models_sim_scores_{stage}.csv", index=False)
        saved = []
        for kind, b in chosen.items():
            info = {"stage": stage, "type": kind, "settings": b["settings"],
                    "iterations": b["n_iter"], "dnf_race_corr": corr[kind],
                    "train": [b["settings"]["train_start"], latest], "first": args.first,
                    "score_period": list(args.score), "order": order, "sims": args.sims,
                    "seed": args.seed, "data": data.base.fingerprint,
                    "recommended": kind == best}
            saved += dm.save_model(finals[kind], kind, stage, info)
            if kind in tables and full_table:
                rm.write_table(tables[kind], dm.table_name(order, kind), stage, info)
        print(f"\nWrote output/dnf_models_*_{stage}.csv, output/race_predictions_{order}+<model>_"
              f"{stage}.parquet and {len(saved)} model files in output/models/")
    print(f"[{stage}: {time.time() - t0:.0f} s]")


def main() -> None:
    p = argparse.ArgumentParser(description="Train and score the retirement models.")
    p.add_argument("--stage", choices=("pre", "post_quali", "both"), default="both")
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--logit-sets", nargs="+", default=["elo", "rates", "race", "full"])
    p.add_argument("--hazard-sets", nargs="+")
    p.add_argument("--terms")
    p.add_argument("--lam", type=float, nargs="+", default=[0.0003, 0.001, 0.003, 0.01])
    p.add_argument("--clip", type=float, default=0.02)
    p.add_argument("--depth", type=int, nargs="+", default=[2])
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--l2", type=float, default=10.0)
    p.add_argument("--min-child", type=float, default=20.0, dest="min_child")
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--checkpoints", type=int, nargs="+", default=[100, 200, 300, 500, 700, 1000])
    p.add_argument("--offset", choices=("elo", "none"), default="elo")
    p.add_argument("--train-start", type=int, nargs="+", default=[dm.TRAIN_START])
    p.add_argument("--first", type=int, default=dm.FIRST)
    p.add_argument("--score", default=f"{dm.TUNE[0]}-{dm.TUNE[1]}")
    p.add_argument("--order")
    p.add_argument("--corr", type=float, nargs="+", default=list(dm.CORR_GRID))
    p.add_argument("--sims", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--no-sim", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--threads", type=int, default=-1)
    args = p.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in args.models if m not in MODELS]
    if bad:
        p.error(f"unknown models {bad}; choose from {MODELS}")
    if 0.04 not in args.corr or 0.0 not in args.corr:
        args.corr = sorted(set(args.corr) | {0.0, 0.04})
    args.score = parse_period(args.score)[1]
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    stages = ("post_quali", "pre") if args.stage == "both" else (args.stage,)
    for s in stages:
        run_stage(s, args)


if __name__ == "__main__":
    main()
