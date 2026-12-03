# F1 ELO

An ELO rating system for Formula 1 drivers and constructors, built on the
Kaggle "Formula 1 World Championship" dataset. This is the algorithm from the
original `F1_ELO.ipynb` notebook, reorganised into a clean Python project you
can open in VS Code, run from the terminal, and later wrap with a UI.

## Project layout

```
f1_elo_app/
├── f1elo/                  # the package (importable)
│   ├── config.py           # paths + all tunable model constants
│   ├── data_loader.py      # load + merge the raw CSVs
│   ├── elo_engine.py       # the core pairwise ELO algorithm  <-- the heart
│   ├── analysis.py         # leaderboards, histories, percentiles
│   ├── strength.py         # pre-race strengths D + w*C, for race predictions
│   ├── reliability.py      # each car's chance of not finishing
│   ├── simulate.py         # race simulation: chance of every finishing position
│   ├── calibration.py      # scores, baselines and calibration of the race predictions
│   ├── features.py         # race feature table for the step 6 models
│   ├── rank_models.py      # finishing-order models (rank-ordered logit, CatBoost, XGBoost)
│   ├── dnf_models.py       # retirement models (logit, discrete-time hazard, XGBoost)
│   └── ml_predict.py       # the chosen ML models for the app, incl. the next race after qualifying
├── app.py                  # Streamlit app: ratings, race predictions, calibration
├── predictions_app.py      # the app's Predictions and Calibration views
├── app_common.py           # helpers shared by the app's views
├── run_elo.py              # CLI: load -> compute -> save -> print summaries
├── predict_race.py         # CLI: a race's prediction table (next or past race)
├── backtest_*.py           # backtests that choose the settings in config.py
├── update_laps.py          # CLI: lap times and pit stops (Jolpica or the Kaggle files)
├── build_features.py       # CLI: the feature table + coverage and signal reports
├── test_features_leakage.py # CLI: checks no feature uses its own race or later
├── train_rank_models.py    # CLI: train + score the finishing-order models vs ELO
├── test_rank_models.py     # CLI: checks for the finishing-order models (leakage, format)
├── train_dnf_models.py     # CLI: train + score the retirement models vs ELO's, end to end
├── test_dnf_models.py      # CLI: checks for the retirement models (fits, leakage, format)
├── quali_grid_check.py     # CLI: what predicting on the qualifying order (no official grid) costs
├── backtest_ml_calibration.py # CLI: the ML model's calibration, for the app's Calibration view
├── make_sample_data.py     # generates fake CSVs so you can test immediately
├── requirements.txt
└── data/                   # <-- put the Kaggle CSVs here (see below)
```

## Setup (VS Code)

1. Open the `f1_elo_app` folder in VS Code.
2. Create and select a virtual environment, then install deps:
   ```bash
   python -m venv .venv
   # Windows:  .venv\Scripts\activate
   # macOS/Linux:  source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Data

Put these four files from the Kaggle F1 dataset into the `data/` folder
(this is your old `archive2` folder):

```
data/races.csv
data/results.csv
data/constructors.csv
data/drivers.csv
```

No data yet? Generate a small synthetic set to test the pipeline:

```bash
python make_sample_data.py
```

## Run

```bash
python run_elo.py                 # uses ./data
python run_elo.py --data ./archive2 --out ./output
```

This writes `output/results_with_elo.csv` (every result row tagged with the
constructor and driver ELO *after* that race) and prints the top constructors
and drivers by peak rating.

## The app

```bash
py -m streamlit run app.py        # after py run_elo.py
```

The sidebar's View picks one of four pages. "Check for new races" (under
Data) pulls new results from the Jolpica API and recomputes everything; every
page's caches are keyed on the data files, so they refresh after an update.

- **Drivers / Constructors**: ratings over time, with a summary table.
  - **Head to head** (below the table): the chance each picked driver
    (or team) beats each other one, as an N × N heatmap. Each cell is the
    chance the row beats the column; the rows and columns are ordered by
    combined rating.
    - Pick any drivers in the table above. The section uses the same
      period and filters, and starts with the table's top 4. Up to 20.
    - Ratings: any of Peak, Best season avg and Period avg (at least one).
      Basis: "vs grid" (default: each rating minus the grid median at the
      time, as in the table's "vs grid" columns, fairer across eras) or Raw.
    - How: each driver's chosen ratings are averaged in rating points
      first, with equal weights. The gap between two averages then goes
      through the engine's own `expected_score` at scale 400:
      1 / (1 + 10^(−gap/400)). For example, 20 points ≈ 53%, 50 ≈ 57%,
      100 ≈ 64% and 200 ≈ 76%. Averaging the per-rating chances instead
      would distort large gaps, because the curve is S-shaped.
    - Why points, not the pos scores: ranks can't say how big a gap is.
      Among about 820 drivers' peaks, ranks 1 and 2 are about 20 points
      apart, but ranks 400 and 410 only about 4.
    - Meaning: for drivers, the chance of finishing ahead **in the same
      car**. The engine predicts a driver from D + 0.875 × C, so with
      equal cars only the driver ratings matter. For teams, the chance one
      team's car finishes ahead of the other's.
    - Gaps under about 10–20 points (under about 53%) are within the
      ratings' normal noise.
    - With exactly two picked, a one-line result is shown, e.g. "Max
      Verstappen beats Lewis Hamilton 53% of the time in the same car".
      Below the matrix, a table gives each driver's chosen ratings, the
      combined rating and the points behind the top driver.
    - A driver without a qualifying best season (at least half of a
      season's races in the period) can't be picked while Best season avg
      is used. If they were picked, they are removed with a note. So are
      picks that a period or filter change removes from the table.
- **Predictions**: one race's chances from the race simulation below.
  - Race: the next race (default) or any past race by season and round.
    Stage: before or after qualifying. The next race has both stages once
    its qualifying is in the data ("Check for new races" fetches it);
    before that, before qualifying only.
  - Model: "ML" (default) or "ELO", at both stages (see "The ML models in
    the app (step 6d)"). "Compare with the other model" adds both models' win, podium,
    points and DNF chances side by side, with the differences. The page
    says which model made the numbers and how (walk-forward, final
    models, or the next race from qualifying), and falls back to ELO with
    a note where the ML model can't predict (before 2004, missing model
    files).
  - Main table, in projected order: win, podium, points and DNF chances,
    plus two position columns (`predictions_app.finish_summary`):
    - **Projected**: the predicted finishing order 1 ... n. Cars are ranked
      by their average position over all the simulated races, a
      retirement counted behind every finisher, ties by win chance. It is
      the single best guess at the order; that exact order almost never
      happens. It can differ from the win order: a car that retires less
      can be projected ahead of one with a slightly higher win chance.
    - **Likely finish**: the middle half of the simulated outcomes (25th to
      75th percentile, retirements included as DNF), e.g. "P2–P5". The
      one-driver section adds the 80% range (10th to 90th) and the old
      average position when classified.

    These replaced "Exp. position (if classified)", an average that left out
    retirements and gave the top drivers near-identical numbers (about 3
    for both Antonelli and Verstappen), which read as "both finish 3rd". A
    90% or 80% range in the table was too wide to tell drivers apart (the
    top eight all P1–P7 to P2–DNF), and the most likely position misled
    (both top drivers "P1"; a midfielder with spread-out chances "DNF").
    The points column names the season's scoring places, e.g. "Points (top
    6)" before 2003. Tiny chances show as "<0.1%", not 0.0%. Win is the exact
    chance per simulated set of finishers (the `win` column). For past
    races, the actual result is highlighted.
  - Inputs (collapsed): D, C, strength, P(DNF), the grid slot after
    qualifying, and the retirement counts.
  - Heatmap of every driver × P1 ... Pn plus DNF, with the actual results
    outlined. Below it, one driver's chance of each position, and why their
    P(DNF) is what it is: the team's and driver's recent retirements next to
    the era rate.
  - Next race before qualifying: the entry list is copied from the latest
    race. "Change a seat" puts another driver from the data in a car.
  - Next race after qualifying: the entry list and grid come from
    qualifying. "Grid penalties" moves cars back (places dropped, or the
    back of the grid / pit lane).
  - Past races come from the calibration cache,
    `output/race_predictions_<stage>.parquet`. Loading it takes under a
    second; after new data it is rebuilt once, in about 75 s. The next race
    is simulated on demand, in a few seconds. The numbers are identical to
    `py predict_race.py` for the same race.
- **Calibration**: how far to trust the predictions, read from the CSVs
  `backtest_calibration.py` (ELO) and `backtest_ml_calibration.py` (ML,
  after qualifying: Model "ML") write. It has plain-language trust notes,
  predicted-vs-actual diagrams for win, podium, points and DNF, the model
  vs baselines with 95% intervals, and the number of finishers per race.
  Pick the stage, the period (1990-2022 tuning or 2023-2026 holdout) and
  the predictor. If the CSVs are missing, the page says how to create them
  (`py backtest_calibration.py`, plus `--stage post_quali`).

The Predictions view reads every race through one function,
`predictions_app.load_predictions`, which returns a standard table: one row
per car with the inputs, P1 ... Pn, DNF, win, podium, points, exp_pos and
actual. The model behind it is looked up in `predictions_app.SOURCES`
(ELO and ML), so another model that produces the same table needs only an
entry there and a "Model" option.

## Using it as a library

The same functions a UI will call:

```python
from f1elo import build_race_frame, EloEngine, load_data, analysis
from f1elo.simulate import predict_race, predict_next_race

raw = load_data()                 # {'races','results','constructors','drivers'}
df  = build_race_frame()          # merged, chronological
df  = EloEngine().run(df)         # fills EloRating / DriverEloRating

analysis.top_drivers_by_peak(df, raw["drivers"], n=20)
analysis.driver_rating_history(df, raw["drivers"], ["Lewis Hamilton", "Max Verstappen"])

predict_next_race()               # chance of every position, next race
predict_race(1170)                # the same for a past race, pre-race data only
```

## How the model works

For each race, in chronological order:

1. **Qualifying pass** (low K-factor), entries ordered by the real qualifying
   result from `qualifying.csv` (1994 onwards), otherwise by the starting grid
   (grid 0 = last). The grid includes engine and gearbox penalties, so it's
   only the fallback.
2. **Race pass** (high K-factor), entries ordered by finishing position
   (`\N` = DNF = last).

Each pass does a full pairwise comparison — every entry "beats" everyone
classified below it. Deltas are summed per entity, averaged over its n − 1
opponents and scaled by 19/20 (`reference_field_size` = 20), so a race moves a
rating by the same amount whatever the grid size, and exactly as much as the
original divide-by-n on a 20-car grid. For drivers, the expected result of a pair includes the
car: driver A vs driver B is predicted from `D_a + lam*C_a` vs `D_b + lam*C_b`
(driver plus weighted constructor rating, `driver_car_weight` = 0.875). A win
the car explains earns little, so car strength doesn't leak into driver
ratings; teammates share a car, so for them only the drivers count. Each
side of a driver pair is also weighted by the other driver's confidence
(0.6 against a newcomer, rising to 1 against a 100%-confidence driver), so
results against part-timers with unsettled ratings count less, for wins and
losses alike.

Before about 1980 a make often ran many cars (works and privateer Maseratis
share one constructor id, up to 15 in a race). A make's constructor update is
the average over its cars (scaled to two cars) rather than the sum, and
driver pairs within one make are weighted 1 / (cars − 1), so they add up to
one teammate's worth. Each driver's race is averaged over the weight of
comparisons they had, so it still moves them as far as anyone's race.
Two-car teams are unaffected. All K-factors and the car
weight live in `config.py`.

## Pre-race strengths (for race predictions)

`f1elo/strength.py` gives every car one number before a race,
`strength = D + w*C` (driver rating plus weighted car rating, as they stood
before that race), and P(A finishes ahead of B) =
`expected_score(S_a, S_b, s)`:

```python
from f1elo.strength import pre_race_strengths, next_race_strengths, add_names

past = pre_race_strengths(1170)      # one past race (or a list, or None = all)
nxt = add_names(next_race_strengths())  # the next race, latest race's field
```

`w` and `s` are `prediction_car_weight` (1.875) and `prediction_scale`
(1175), tuned on every pair of cars in 1990-2022 races with
`backtest_strength.py`. They differ from the engine's 0.875 / 400 (tuned for
the rating updates, on teammates) mainly because 43% of whole-field pairs
are decided by a retirement: those are hard to predict (a flatter scale)
and mostly down to the car (a larger car weight). On pairs where both cars
finished, the best is 1.25 / 525.

```bash
py backtest_strength.py                       # wide grid, candidates, variance shares
py backtest_strength.py --pairs classified    # only pairs where both finished
py backtest_strength.py --stage post_quali    # ratings after qualifying
```

Two settings, for two uses:

| setting | value | tuned on | use it for |
|---|---|---|---|
| `prediction_car_weight` / `prediction_scale` | 1.875 / 1175 | all pairs, a retirement losing to every finisher | a one-step view of who finishes ahead of whom, retirements included |
| `finish_car_weight` / `finish_scale` | 1.25 / 525 | pairs where both cars finished (`--pairs classified`) | the finishing order of the race simulation, which draws retirements separately |

## Race predictions (simulation)

`f1elo/simulate.py` turns the strengths into each driver's chance of every
finishing position. Each simulated race has three steps:

1. **Retirements**: every car retires with its own chance P(DNF)
   (`f1elo/reliability.py`, below). The cars share a race factor
   (`dnf_race_corr` = 0.04, a Gaussian copula): each car keeps exactly its
   own chance, but in some races many retire together (a first-lap
   pile-up, rain), so the number of finishers varies as much as in real
   races.
2. **Order of the finishers**: Plackett-Luce on `S = D + 1.25*C`. Places
   are filled one by one, each by a remaining car with probability
   proportional to its weight: `10^(S/400)` for the first 3 places
   (`finish_top_scale` / `finish_top_places`), `10^(S/525)` for the rest
   (`finish_scale`). The front of a race is more predictable than the
   midfield, and one scale can't fit both (see the calibration section).
   It is sampled with the Gumbel-max trick (sort `S*ln(10)/scale + Gumbel
   noise`, the top places one at a time), which is exactly Plackett-Luce
   and fully vectorised.
3. **Retired cars** get the `DNF` outcome instead of a position.

By default it runs 10,000 races, which takes a few hundredths of a second
for a 22-car field. Each race has its own seed (seed 0 combined with the
raceId), and its cars are simulated strongest first, so results are
repeatable and don't depend on how the rows were sorted. `win` is the exact
chance given each simulated set of finishers, which has less Monte Carlo
noise than counting wins; `P1` is the share of simulated wins.

```python
from f1elo.simulate import predict_race, predict_next_race, summary

t = predict_next_race()           # next race on the calendar, latest race's field
t = predict_race(1170)            # a past race: pre-race ratings and counts only
summary(t, positions=10)          # the readable columns
```

The table has one row per car, strongest first, with these columns:
- **Positions**: `P1` ... `Pn` and `DNF`. Each row sums to 1.
- **Summaries**: `win`, `podium`, `points` and `exp_pos`, the expected
  position if classified.
- **Inputs**: `driver_elo` (D), `constructor_elo` (C), `strength` and
  `p_dnf`. The retirement counts behind `p_dnf` are included too.
- **Past races only**: `actual`, the real result.

**Points** means finishing inside the season's points positions. These
come from `results.csv`: the lowest classified position that scored, using
the most common value over the season's races. That is the top 5 in
1950-59, 6 in 1960-2002, 8 in 2003-09 and 10 from 2010. Sprint points
aren't counted.

```bash
py predict_race.py                  # the next race
py predict_race.py --latest         # the latest race, next to its actual result
py predict_race.py --year 2026 --round 21 --positions 10 --csv
py predict_race.py --check          # sanity checks on the same field
```

`--check` runs these checks:
- Every row sums to 1.
- Each position column sums to the exact chance that at least k cars finish.
- Every pair's simulated head-to-head, when both finish, matches
  `expected_score` within Monte Carlo error.
- The same seed gives an identical table.
- It reports the time one run takes.

### Retirement model

`f1elo/reliability.py` gives each car a chance of not finishing, counting a
retirement the way the engine does (`position` = `\N`). It uses only races
before the one predicted:

```
base   = field DNF share over its last 40 races (follows the era: ~50% in the 1980s, ~12% now)
team   = team DNF share over its last 20 races, all its cars (shrinkage k_t = 0)
driver = (driver DNFs + 60 * base) / (driver entries + 60), last 50 races
blend  = 0.4 * team + 0.6 * driver
logit P(DNF) = -0.116 + 0.939 * logit(blend) - 0.020 * car_rel - 0.086 * driver_rel
```

`car_rel` and `driver_rel` are the pre-race ratings minus the field's mean,
per 100 points. Better drivers retire a little less than their record
alone suggests.

The settings were tuned by log loss on "did this car retire", on 1990-2022,
with 2023 onwards held out:

| model | 1990-2022 | 2023-2026 (holdout) |
|---|---|---|
| base rate alone | 0.5665 | 0.3808 |
| blend of team and driver | 0.5560 | 0.3762 |
| blend + rating step (chosen) | 0.5534 | 0.3744 |

Fitting the rating step on 1990-2009 only and scoring it on 2010-2022 still
beats the blend (0.4491 vs 0.4494, base rate 0.4537). The grid is flat:
many nearby settings are within 0.0005.

```bash
py backtest_reliability.py          # base-rate baseline, full grid, rating step, calibration
py backtest_reliability.py --team-races 10 40 --team-races-increment 5 --no-ratings
```

## How far to trust the race predictions (calibration)

`backtest_calibration.py` scores every race from 1990 on, from information
available beforehand, against fair baselines. Settings are chosen on
1990-2022; 2023-2026 is the holdout. The engine is replayed once, not per
race (`f1elo/calibration.py`), and the per-race prediction tables are cached
in `output/race_predictions_<stage>.parquet`. A cached table is identical to
what `predict_race` gives.

```bash
py backtest_calibration.py                      # pre-race: scores, baselines, calibration, experiments (~9 min)
py backtest_calibration.py --experiments none   # just the scores and calibration (~2 min first time, then seconds)
py backtest_calibration.py --stage post_quali   # after qualifying, vs results by grid slot
py backtest_calibration.py --stage both --no-save
py backtest_calibration.py --experiments finish --top-scale 300 500 --top-scale-increment 25
```

```python
from f1elo.calibration import cached_predictions, race_table
preds = cached_predictions("pre")     # every race; "post_quali" for after qualifying
race_table(preds, 1170)               # one race, like predict_race
```

It writes, for the app's calibration page, `output/calibration_scores_<stage>.csv`
(every predictor × period × score, with intervals), `calibration_bands_<stage>.csv`,
`calibration_finishers_<stage>.csv` (races with k retirements, predicted vs actual)
and `calibration_experiments_<stage>.csv` (the experiment grids).

**Scores** (lower is better):
- winner log loss (per race)
- podium and points log loss and Brier score (per car). Points means the
  season's scoring places.
- ranked probability score (RPS) over P1 ... Pn then DNF
- DNF log loss
- log loss of the number of finishers

Chances from simulation counts are floored at 0.5 / sims (5e-05) before
taking logs; the exact win chance needs no floor. Intervals are 95%, from
resampling races; a baseline's interval is for its difference from the
model.

**Pre-race, model vs baselines** (log loss unless marked):

| predictor | win 1990-2022 | podium | points | RPS | win 2023-26 | podium | points | RPS |
|---|---|---|---|---|---|---|---|---|
| **model** | **1.728** | **0.2481** | **0.4720** | **0.1606** | 1.581 | **0.2597** | 0.4948 | **0.1291** |
| uniform (all cars alike, base DNF rate) | 3.083 | 0.3984 | 0.6378 | 0.1970 | 3.017 | 0.4169 | 0.6921 | 0.1781 |
| base DNF rate + the model's order | 1.751 | 0.2496 | 0.4778 | 0.1639 | 1.598 | 0.2597 | **0.4943** | 0.1292 |
| all pairs 1.875 / 1175, no retirement model | 2.123 | 0.2806 | 0.4861 | 0.1697 | 2.048 | 0.2971 | 0.5079 | 0.1355 |
| strength rank (results of the k-th strongest car) | 1.747 | 0.2519 | 0.4840 | 0.1636 | **1.537** | 0.2677 | 0.5290 | 0.1351 |

- In 1990-2022 the model beats every baseline on points and RPS, with
  intervals clear of zero. It also beats every baseline on podium; only
  the gap to "base DNF rate + order" (+0.0015) has an interval touching
  zero.
- On the holdout it beats uniform, all pairs and strength rank on podium,
  points and RPS. It ties with "base DNF rate + order", which differs only
  in the retirement chance. That model's gain is real in 1990-2022
  (points +0.006, RPS +0.003) and in DNF log loss on both periods (0.3744
  vs 0.3807). It is too small to show in the race scores of 91 holdout
  races.
- The strength-rank table is fitted on 1990-2022, so it is scored
  in-sample there. On holdout winners it is 0.044 better than the model,
  but the interval is -0.121 to +0.039: no clear difference. It is clearly
  worse on podium, points and RPS.
- Splitting retirements from the order is clearly better than the single
  all-pairs model on every score.
- Holdout intervals for the model: winner 1.43-1.73, podium 0.242-0.278,
  points 0.462-0.529.

**After qualifying** (ratings after that weekend's qualifying pass, and the
grid slot in the retirement chance), against the historical results from
each grid slot:

| predictor | win 1990-2022 | podium | points | RPS | win 2023-26 | podium | points | RPS |
|---|---|---|---|---|---|---|---|---|
| model | 1.675 | 0.2408 | **0.4625** | **0.1589** | 1.523 | 0.2498 | **0.4805** | **0.1254** |
| grid slot | **1.567** | 0.2408 | 0.4850 | 0.1638 | **1.265** | **0.2364** | 0.5198 | 0.1295 |

Qualifying helps the model: points 0.4720 → 0.4625 before vs after. But the
grid slot predicts the winner better (1990-2022 by 0.107, interval 0.016 to
0.197; holdout by 0.26, interval crosses zero). Pole position carries race
pace that the ratings don't fully absorb. On points and RPS the model is
clearly better.

**Calibration** (`output/calibration_bands_<stage>.csv`): predicted vs actual
frequency in 10 bands, for win, podium, points (per points era: top 6 /
8 / 10) and DNF.
- **DNF and points**: well calibrated, mostly within 2 standard errors. The
  exception is the safest points finishers in the top-10 era (predicted
  88%, actual 84%): a front-runner's bad day is a little more likely than
  the model says.
- **Win**: good from 2% up, apart from a 30-40% band that won a little
  more often (42%). Long shots below 2% win less often than predicted
  (0.5% vs 0.2%). On the holdout, a dominant car is under-rated: chances of
  50-60% won 11 of 12 times.
- **Podium**: the least well calibrated. Long shots are a little too high
  and strong favourites too confident: podium chances above 80% came off
  73% of the time in 1990-2022, 85% on the 39 holdout cases.
- **Number of finishers**: mean right; spread right with the shared factor
  (variance ratio 0.97 tune, 1.01 holdout).

**How far to trust them**: points chances most, then podium, then win.
Points are well calibrated in every era and clearly beat every baseline. On
podium the model is the best pre-race predictor, but favourites are a bit
overconfident. Win chances are sound in the 5-50% range, but 2023-2026 has
only 91 winners, so holdout differences of 0.1 in winner log loss are
within noise. After qualifying, the grid alone is as good or better for
who wins.

**Experiments**, each kept only if it improved 1990-2022 and didn't hurt
2023-2026:

1. **Shared race factor for retirements: kept** (`dnf_race_corr` 0.04).
   Fitted to the variance of finishers per race (matched at 0.037).
   - Finisher-count log loss 2.302 → 2.261 / 1.939 → 1.914 (tuning /
     holdout).
   - Race scores unchanged within Monte Carlo noise.
2. **Finishing order tuned on whole results: kept** (first 3 places at
   400, the rest at 525, car weight 1.25).
   - The exact Plackett-Luce likelihood of real finishing orders wants a
     scale of about 300 for the winner, 400 for the top 3 and 650+ for the
     whole order. The pairwise 525 left win chances too flat.
   - Tuning / holdout: winner 1.802 → 1.728 / 1.700 → 1.582; podium
     0.2524 → 0.2481 / 0.2648 → 0.2607.
   - Points and RPS unchanged or slightly better.
   - One sharper scale for the whole order would cost points (0.4733).
3. **Extra spread for newcomers: not kept** (`finish_newcomer_spread` 0).
   - Every amount made the scores worse, rookies' own included (first 20
     starts).
   - Rookies do beat their ratings slightly: 88 podiums vs 78 predicted.
     That is a level bias, not missing spread.
4. **Grid slot in the retirement chance (after qualifying): kept**
   (`dnf_grid_a` / `dnf_grid_b`).
   - The front of the grid retires a little less. DNF log loss 0.5531 →
     0.5528 / 0.3737 → 0.3726, and every race score improves slightly.
   - A pit-lane flag was dropped: grid 0 also marks cars that withdrew
     before the start, which isn't known after qualifying.
5. **Era starts: not changed.**
   - The first 7 races of a new regulation era have more retirements than
     predicted: 25.5% vs 20.3% (1998-2026), 23% vs 13% in 2026.
   - A fitted shift didn't help when tested on each tuning-period era start
     in turn (2009 went the other way), so the retirement chance is
     probably too low at the next era start.

Data quirks: "did not start" counts as a retirement, as in the engine.
Sprints aren't modelled. A classified car's place is its rank among the
classified cars (3 races in the 2023-24 data give a disqualified car a
classified place at the back). The 1950s Indianapolis 500 is left out.

## Race features (step 6 data)

`f1elo/features.py` builds one row per car per race for the step 6
models, with only what was known at that point of the weekend. Nothing is
trained here; this is the data.

```powershell
py update_laps.py --plan                 # what lap / pit data is missing
py update_laps.py --kaggle "C:\path\to\unzipped\kaggle"   # history, in seconds
py update_laps.py                        # the rest from Jolpica (resumable)
py build_features.py                     # all stages + reports (cached)
py build_features.py --stage post_quali --form-races 5
py test_features_leakage.py              # the leakage test (add --no-elo to skip the replays)
```

### Lap times and pit stops

- **Sources.** `lap_times.csv` (1996 on) and `pit_stops.csv` (2011 on) in
  `data/`, written from the f1_data database like the other CSVs.
  - The quick way to get the history is the Kaggle "Formula 1 World
    Championship" download. Unzip it anywhere and pass the folder to
    `--kaggle`. Its race and driver numbers differ from this project's
    (Hamilton is 1 there, 336 here), so rows are matched on
    (year, round) and `driverRef`. Only races with no data yet are filled,
    and unmatched rows are reported, never guessed.
  - `py update_laps.py` fetches only the races that are still missing from
    Jolpica: about 12 requests per race for laps, 1 for pit stops. The
    full lap history from the API alone is about 7,000 requests, roughly
    17 hours at the default 400 an hour.
- **Kept apart from "Check for new races".** The quick update doesn't fetch
  laps or pit stops and doesn't rewrite their CSVs, so it stays fast and
  can't be broken by them. `cli.py update` also leaves them out now.
- **Safe to stop.** Every race is saved as soon as it arrives, so Ctrl+C,
  `--max-requests` or an error loses nothing; run it again to carry on. A
  race that came back empty is retried only while it is under 14 days old.
  Fetches are logged in the database's `fetch_log` table.

### Stages

| stage | adds | rows |
|---|---|---|
| `pre` | before the weekend: earlier races only | every race, 1950 on |
| `post_quali` | that weekend's qualifying and starting grid | every race |
| `post_sprint` | the sprint result | sprint weekends, 2021 on |

- In 2021-22 the sprint set the race grid, so on those weekends the
  `post_quali` grid already includes the sprint.
- The ELO columns after a sprint are the post-qualifying ones: the engine
  has no sprint pass.

### The table

- **Where.** `output/features_<stage>.parquet`, cached with a key of every
  setting (`FeatureConfig` and `EloConfig` in `config.py`) and a
  fingerprint of every input table. A full build takes about 3 s per stage
  once the ELO predictions are cached; a cached load about 1 s.
- **Joining.** Same rows and order as `calibration.cached_predictions`;
  join on raceId + driverId (unique from 1965). For the 1950s shared drives
  add constructorId and `entry`.
- **Missing values.** Values not recorded in an era are NaN, never 0.
- **Relative versions.** `<feature>_rel` is the value minus the mean of
  the cars in that race that have it, because the levels drift with the
  era.
- **Labels.** Columns starting `y_` are what happened in the race. They
  are labels, never features.

Ids: `raceId, year, round, name, circuitId, driverId, constructorId,
entry, n` (n = cars in the race).

"Years" says where values exist. The form features average earlier races,
so the lap features start from the second race of 1996 (98-99% of rows from
1996 on, with the full lap history in `data/`), and the pit-stop feature
from the second race of 2011. Qualifying times are sparse in 1994-2003
(32-37% of rows): Jolpica has qualifying for only 1-10 races a year in
1996-2002.

| feature | stage | years | meaning |
|---|---|---|---|
| `elo_driver`, `elo_car`, `elo_strength`, `elo_confidence` | all | 1950+ | the engine's D, C, D + 1.25 C and driver confidence (post_quali: after the weekend's qualifying pass) |
| `elo_p_dnf` | all | 1950+ | the retirement model's chance (post_quali: with the grid-slot step) |
| `elo_win`, `elo_podium`, `elo_points`, `elo_exp_pos` | all | 1950+ | the ELO simulation's chances and expected position if classified |
| `elo_rank` | all | 1950+ | 1 = strongest car in the race |
| `dnf_base`, `dnf_team`, `dnf_driver` | all | 1950+ | the retirement model's field / team / driver rates (reliability.py) |
| `drv_deficit`, `team_deficit` | all | 1950+ | mean gap to the winner when classified, % of the race (lead lap: time; lapped: laps down / race laps), over the last `form_races` (10) races |
| `drv_laps_down`, `team_laps_down` | all | 1950+ | mean laps behind the winner when classified |
| `drv_gained`, `team_gained` | all | 1950+ | mean places gained from grid to finish when classified |
| `drv_finished`, `team_finished` | all | 1950+ | finishing rate |
| `drv_fastlap`, `team_fastlap` | all | 2004+ | mean fastest-lap gap to the race's fastest, % |
| `drv_pace`, `team_pace` | all | 1996+ | mean race pace: median clean lap vs each lap's field median, % (rule below) |
| `drv_consistency`, `team_consistency` | all | 1996+ | mean robust spread of clean laps, % |
| `drv_lap1_gain`, `team_lap1_gain` | all | 1996+ | mean places gained on lap 1 (grid rank − position after lap 1) |
| `team_pit` | all | 2011+ | team's median stop vs the race's median stop, s (stops over 2× the median, or 2 min, left out) |
| `drv_races`, `team_races` | all | 1950+ | races in the form window (0 = no history) |
| `circ_grid_corr` | all | 1950+ | how well grid order holds: grid-to-finish rank correlation of classified cars |
| `circ_lap1_out` | all | 1950+ | share of starters out on lap 1 (results.laps = 0) |
| `circ_dnf` | all | 1950+ | retirement rate |
| `circ_pole_win` | all | 1950+ | share of races won from pole |
| `circ_*_rel` | all | 1950+ | the circuit's difference from the field at the time (the `circ_*` value = the field's level over its last 40 races + this) |
| `circ_races`, `street` | all | 1950+ | earlier races at the circuit; street / temporary circuit (`STREET_CIRCUITS` in config.py) |
| `era_start`, `era_race` | all | 1950+ | the regulation era's first season; races since it began (0 = first race) |
| `round`, `season_progress`, `field_size`, `sprint_weekend` | all | 1950+ | round, round / rounds in the season, cars in the race, sprint weekend (from the calendar) |
| `age`, `starts`, `team_starts` | all | 1950+ | age at the race, earlier starts, earlier starts with this team |
| `home`, `team_home` | all | 1950+ | driver's / team's nationality is the circuit's country (`NATIONALITY_COUNTRY`) |
| `q_pos` | post_quali | 1994+ | qualifying position |
| `q_gap_pole` | post_quali | 1994+ | best session time vs the fastest, % |
| `q_gap_tm` | post_quali | 1994+ | vs the team's fastest other car, in the deepest session both set a time in, % |
| `q_grid`, `q_grid_rank`, `q_grid_slot`, `q_pit_lane` | post_quali | 1950+ | grid (NaN = pit lane), rank with pit lane last, (rank − 1) / (n − 1), pit-lane start |
| `q_grid_penalty` | post_quali | 1994+ | grid − qualifying position (+ = dropped back) |
| `s_finish`, `s_dnf`, `s_gained`, `s_grid` | post_sprint | 2021+ | sprint place among classified, sprint retirement, places gained, sprint grid rank |
| `*_rel` | as above | as above | relative versions of the ELO, retirement, driver, form and qualifying-gap features |

Labels: `y_finish` (place among the classified cars, 0 = DNF, as
calibration counts it), `y_dnf`, `y_win`, `y_podium`, `y_points` (with
`points_positions`), `y_laps`, `y_laps_share` (laps / the winner's laps),
`y_dnf_cause`, `y_status`, `y_deficit`, `y_gained`, `y_pace`,
`y_lap1_gain`, `y_grid_order` (that race's grid-to-finish correlation).
- `y_dnf_cause` sorts retirements into incident (accident, collision,
  spun off, damage, puncture), other (disqualified, withdrew, did not
  start, driver unwell), unknown ("Retired", which is almost every
  retirement since 2023) and mechanical (everything else). The lists are
  `DNF_*` in config.py.

**Clean laps** (race pace, consistency). Per race:
1. Lap 1 is dropped, and so are each driver's pit in-laps and out-laps
   (2011 on, from `pit_stops`).
2. A lap whose field median is more than 5% slower than the race's median
   lap is neutralised and dropped for everyone (safety car, VSC, a shower).
3. A driver's lap more than 10% off that lap's field median is dropped
   (pit laps before 2011, spins, damage, timing glitches).
4. Pace is the median of what's left, relative to each lap's field median;
   consistency is 1.4826 × the median absolute deviation. Each needs at
   least 5 clean laps.

All thresholds are in `FeatureConfig`.

**Circuit history.**
- Only the circuit's last 10 visits count (`circuit_visits`): Monaco held
  its grid order like an average track until the 2000s, and better than
  any track since 2015.
- Each visit is measured against the field over the 40 races up to it, so
  the measure is era-neutral.
- The circuit's average difference is shrunk toward 0 by 3 races' worth
  (`circuit_shrink`), so a circuit with little history counts as average.
- With the current data the order looks right: Monaco and Barcelona hold
  grid order most, and Interlagos, Monza, Spa, Austin and Las Vegas least.

### Checks

- **Leakage** (`test_features_leakage.py`). For 11 races from 1965 to
  2026, a copy of the data is made with every later race removed and the
  race's own result scrambled. Its laps and pit stops are deleted. Its
  qualifying, grid and sprint are deleted or scrambled too, unless the
  stage may see them. Each stage's features must come out identical (to
  1e-9). The engine is replayed on the same copy, so the ELO ratings,
  confidence and retirement chances are checked the same way. A planted
  leak (form averages including the race itself) is caught.
- **Coverage.** `output/features_coverage_<stage>_by_era.csv` and
  `_by_year.csv` give the share of rows with a value, per feature.
  `build_features.py` prints a summary by group.
- **Signal** (`output/features_signal_<stage>.csv`, default 1990-2022). No
  fitting, just rank correlations and AUCs:
  - `finish_rho`: within-race rank correlation with the finishing place.
  - `beyond_elo`: the same, partial on the ELO model's expected position.
    It shows what a feature says about the order that the ratings don't,
    and is 0 for ELO's own expected position.
  - `dnf_auc` and `dnf_beyond`: the AUC for retirements, overall and
    within tenths of the ELO model's P(DNF). P(DNF) itself scores 0.53 on
    `dnf_beyond`, because tenths are coarse; that is the bar to beat.
  - Race-level correlations for one-value-per-race features (circuit,
    era).

## Finishing-order models (step 6b)

`f1elo/rank_models.py` trains models for the finishing order among the cars
that finish, and plugs their strengths into the race simulation in place of
ELO's `D + 1.25*C`. Retirements stay with the ELO retirement model (P(DNF),
`dnf_race_corr` and, after qualifying, `dnf_grid_*`), with the same seeds:
each model's table has exactly the same retirement draws as ELO's, and
only the order of the finishers differs.

```powershell
py train_rank_models.py                                    # both stages, every model (~25 min)
py train_rank_models.py --stage post_quali --models logit  # one model (~1 min)
py train_rank_models.py --stage pre --models logit --logit-set form --lam 1 3 10
py train_rank_models.py --stage post_quali --models xgb --depth 2 3 --iterations 1500 --checkpoints 500 1000 1500
py train_rank_models.py --models logit,xgb --no-save --boot 0   # a quick look, nothing written
py test_rank_models.py --trees                             # checks (leakage, format), ~2 min
```

### The models

| model | what | settings chosen |
|---|---|---|
| `logit` | rank-ordered logit (Plackett-Luce with features): strength = a linear combination of the features, fitted by maximum likelihood over each race's classified order, L2 penalty on the standardised coefficients | after qualifying: ELO strength, qualifying gap, grid slot, log grid rank, pit lane, gap to teammate, driver and team race pace, team gap to the winner, fastest-lap gap; λ 10. Pre-race: driver ELO, car ELO and the same four form features; λ 3 |
| `catboost` | CatBoost YetiRank ranker, grouped by race, starting from ELO's strength | depth 3, lr 0.05, l2 10; 800 trees after qualifying, 200 pre-race |
| `xgb` | XGBoost `rank:pairwise`, from scratch | depth 2, lr 0.03, l2 10; 1,200 trees after qualifying, 600 pre-race |
| `xgb_pl` | XGBoost with the exact Plackett-Luce loss as a custom objective, starting from ELO's strength | depth 2, lr 0.02, min_child_weight 100; 600 / 100 trees |
| `lgbm` | LightGBM lambdarank, graded on the top 10 (P1 = 10 ... P10 = 1, linear gain), starting from ELO's strength; chosen by the top-3 loss | depth 3, lr 0.03, min_data_in_leaf 20; 300 / 200 trees |

- Trees get every stage feature (60 after qualifying), in the relative
  (`_rel`) version where one exists, and handle missing values
  themselves. The logit fills a missing value with the race's average car
  and adds a missing-value indicator.
- A tiny neural network was not built. The plan made it conditional on
  the trees showing clear non-linear gains over the logit, and they
  don't: after qualifying the best tree is 0.0025 better on podium log
  loss, and pre-race the trees lose on the holdout.

### Validation

- **Walk-forward.** For every season s from 2000, train on 1990 to s-1 and
  predict season s. Only classified cars are trained on; every car gets a
  strength. Settings (penalty, depth, number of trees) are chosen on the
  2005-2022 seasons. The 2023-2026 holdout is predicted the same way,
  season by season, with those settings frozen.
- **From scores to strengths.** A model's scores are multiplied by a
  temperature `t`, and the first 3 places get their own `t_top` (like
  ELO's `finish_top_scale`). For season s both are fitted on the
  walk-forward predictions of the seasons before s, so the tables (from
  2003) are fully out of sample. In the table, `strength` is in rating
  points at ELO's scale (`S = t * x * 525 / ln 10`, top scale
  `525 * t / t_top`), so `simulate.simulate_race` runs unchanged.
- **Checks** (`test_rank_models.py`). The gradient matches finite
  differences. ELO's likelihood matches `calibration.pl_order_loglik`
  exactly. Scrambling the results of season s and later leaves every
  model's predictions for s unchanged, while scrambling s-1 changes
  them. The table has exactly `cached_predictions`' 61 columns. The
  retirements are identical to ELO's table.

### Results

Lower is better. 2005-2022: 348 races, walk-forward. 2023-2026: 91
races, holdout. 95% intervals come from resampling races, 2,000 times;
they are in `output/rank_models_scores_<stage>.csv`.

**After qualifying**

| predictor | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| ELO | 1.677 / 1.523 | 0.2422 / 0.2498 | 0.4854 / 0.4805 | 0.1389 / 0.1254 |
| grid slot (step 4, fitted 1990-2022) | 1.405 / 1.265 | 0.2379 / 0.2364 | 0.5144 / 0.5198 | 0.1432 / 0.1295 |
| grid slot (walk-forward) | 1.378 / 1.272 | 0.2424 / 0.2350 | 0.5309 / 0.5167 | 0.1466 / 0.1289 |
| logit | 1.367 / 1.190 | 0.2166 / 0.2147 | 0.4665 / 0.4496 | 0.1343 / 0.1162 |
| catboost | 1.388 / 1.188 | 0.2156 / 0.2141 | **0.4636** / 0.4480 | 0.1342 / 0.1169 |
| **xgb** | **1.355 / 1.119** | **0.2140 / 0.2072** | 0.4646 / **0.4474** | **0.1341** / 0.1165 |
| xgb_pl | 1.368 / 1.152 | 0.2175 / 0.2188 | 0.4697 / 0.4554 | 0.1349 / 0.1180 |

- **Every model beats ELO** on every score in both periods. The
  intervals of the differences exclude 0: for `xgb` on 2005-2022, win
  -0.32 (-0.39 to -0.25), podium -0.028, points -0.021, RPS -0.005.
- **Winners.** `xgb` beats the grid-slot table that beat ELO in step 4:
  1.355 vs 1.405 on 2005-2022 and 1.119 vs 1.265 on 2023+. That is ahead
  in both periods, but not significantly: the differences are -0.050
  (interval -0.114 to +0.016) and -0.146 (-0.323 to +0.007). It beats the
  grid table on every other score by a wide margin.
- **xgb vs logit.** Better on podium in both periods (+0.0025 for the
  logit on 2005-2022, interval 0.000 to 0.005; +0.0075 on 2023+) and on
  2023+ winners (+0.07). Equal on points and RPS.
- **Calibration** (`output/rank_models_bands_post_quali.csv`, 2005-2022).
  Podium favourites above 80% are still overconfident, though less than
  ELO: 0.866 predicted vs 0.813 actual for `xgb`, against 0.857 vs 0.766
  for ELO. The win bands are within a few points everywhere.

**Pre-race**

| predictor | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| ELO | 1.741 / **1.581** | 0.2505 / 0.2597 | 0.4967 / 0.4948 | 0.1410 / 0.1291 |
| logit | 1.745 / 1.616 | 0.2489 / 0.2603 | 0.4958 / **0.4930** | 0.1407 / **0.1286** |
| catboost | 1.744 / 1.595 | 0.2480 / **0.2592** | **0.4950** / 0.4941 | **0.1406** / 0.1289 |
| xgb | **1.719** / 1.605 | **0.2476** / 0.2624 | 0.4951 / 0.4944 | 0.1407 / 0.1295 |
| xgb_pl | 1.736 / 1.607 | 0.2490 / 0.2611 | 0.4964 / 0.4948 | 0.1408 / 0.1291 |

- **The gains are about 1% at most and don't hold up.** The best on
  2005-2022 is `xgb` on podium (-0.0030, interval -0.006 to 0.000), and
  it is worse than ELO on the 2023+ podium (+0.0027).
- **No model beats ELO on every score in both periods.** Before
  qualifying, ELO's ratings already hold most of what the form features
  know.

### Seed check, ensembles and LightGBM

A second pass tested whether XGBoost's small lead is real, and whether
averaging models or a fifth ranker does better.

```powershell
py train_rank_models.py --stage post_quali --models logit,catboost,xgb,lgbm --model-seeds 0 1 2 3 4 --ensembles logit+xgb logit+xgb_seeds logit+xgb+catboost logit+lgbm logit+xgb+lgbm   # ~55 min
py train_rank_models.py --stage pre --models logit,catboost,xgb,lgbm --model-seeds 0 1 2 --ensembles logit+xgb logit+catboost logit+xgb+catboost logit+xgb+lgbm   # ~40 min
```

- **Seeds** (`--model-seeds`).
  - Each tree model's walk-forward is repeated with other random seeds,
    which change the row and column sampling. Every seed is simulated with
    the same random numbers, so the differences come from the models.
  - The spread is in `output/rank_models_seeds_<stage>.csv`.
  - `<model>_seeds` is the mean of the seeds' scores, put through the
    same temperature step.
- **Ensembles** (`--ensembles`).
  - The mean of the models' calibrated scores: each season's main
    temperature times the score, both fitted on earlier seasons only.
    The ensemble then gets its own temperatures, from 2004.
  - For two models, the script also prints the 25/75 and 75/25 weights.
- **LightGBM** (`lgbm`).
  - A lambdarank ranker graded on the top 10: P1 = 10, ..., P10 = 1,
    and 0 behind.
  - Its settings are chosen by the top-3 loss, because it doesn't try to
    order the back of the field.
  - Tuning: the linear gain beat `2^grade - 1`, and starting from ELO's
    strength beat starting from scratch. The top-3 loss is best within
    about 200-300 trees.
- **Tie-break.** A seed average or an ensemble replaces the best single
  model only if it is significantly better on 2005-2022 podium log loss.
  It is several models to keep and run, for a gain that has to be real.

**After qualifying** (2005-2022 / 2023-2026).

| predictor | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| ELO | 1.677 / 1.523 | 0.2422 / 0.2498 | 0.4854 / 0.4805 | 0.1389 / 0.1254 |
| logit | 1.367 / 1.190 | 0.2166 / 0.2147 | 0.4665 / 0.4496 | 0.1343 / 0.1162 |
| catboost | 1.388 / 1.188 | 0.2156 / 0.2141 | 0.4636 / 0.4480 | 0.1342 / 0.1169 |
| lgbm | 1.380 / 1.155 | 0.2148 / 0.2130 | 0.4677 / 0.4509 | 0.1345 / 0.1172 |
| **xgb** | 1.355 / **1.119** | **0.2140 / 0.2072** | 0.4646 / 0.4474 | 0.1341 / 0.1165 |
| xgb, 5 seeds averaged | 1.354 / 1.118 | 0.2138 / 0.2078 | 0.4640 / 0.4478 | 0.1340 / 0.1165 |
| logit + xgb | **1.346** / 1.123 | 0.2150 / 0.2096 | 0.4640 / 0.4464 | 0.1339 / 0.1159 |
| logit + xgb + catboost | 1.351 / 1.129 | 0.2146 / 0.2102 | **0.4632 / 0.4463** | 0.1339 / 0.1160 |
| logit + xgb + lgbm | 1.348 / 1.122 | 0.2144 / 0.2101 | 0.4643 / 0.4470 | 0.1340 / 0.1161 |

- **XGBoost's lead over the logit is not seed luck.** Across 5 seeds,
  XGBoost minus the logit on podium log loss is -0.0025 ± 0.0002
  (sd across seeds) on 2005-2022 and -0.0073 ± 0.0007 on 2023+.
  - Every seed is ahead on both periods.
  - The seed-to-seed sd of podium log loss is about 0.0002 for every
    tree model, roughly a tenth of the gaps between models.
  - Winner log loss varies more between seeds (sd about 0.005), so
    differences of 0.01 or less in win ll between tree models are noise.
- **Averaging seeds gains nothing real.** XGBoost's 5-seed average is
  0.0002 better on 2005-2022 podium (interval -0.001 to +0.000), so plain
  XGBoost stays.
- **The ensembles trade podium for winners.**
  - logit + XGBoost has the best 2005-2022 winner score: 1.346, against
    1.355 for XGBoost and 1.354 for its seed average. Against the seed
    average that is -0.008, interval -0.020 to +0.004.
  - It is slightly worse on podium (+0.0012) and on the 2023+ winners
    (+0.005).
  - Its 2023+ points and RPS are a little better (RPS -0.0006,
    significant).
  - None of this is a clear, consistent gain over XGBoost alone, and
    none passes the tie-break.
- **LightGBM** is behind XGBoost on every score in both periods: winner
  +0.025 on 2005-2022, podium +0.006 on 2023+. As an ensemble member it
  adds nothing over logit + XGBoost.
- **Recommendation after qualifying: unchanged, `xgb`.**

**Pre-race** (2005-2022 / 2023-2026).

| predictor | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| ELO | 1.741 / 1.581 | 0.2505 / 0.2597 | 0.4967 / 0.4948 | 0.1410 / 0.1291 |
| logit | 1.745 / 1.616 | 0.2489 / 0.2603 | 0.4958 / **0.4930** | 0.1407 / **0.1286** |
| catboost | 1.744 / 1.595 | 0.2480 / 0.2592 | 0.4950 / 0.4941 | 0.1406 / 0.1289 |
| lgbm | 1.742 / 1.604 | 0.2481 / **0.2590** | 0.4978 / 0.4945 | 0.1409 / 0.1289 |
| xgb | 1.719 / 1.605 | 0.2476 / 0.2624 | 0.4951 / 0.4944 | 0.1407 / 0.1295 |
| **logit + catboost** | 1.730 / **1.569** | 0.2480 / 0.2593 | 0.4945 / 0.4944 | 0.1406 / 0.1288 |
| logit + xgb | **1.715** / 1.579 | 0.2477 / 0.2620 | 0.4946 / 0.4946 | 0.1406 / 0.1291 |
| logit + xgb + catboost | 1.718 / 1.571 | **0.2475** / 0.2606 | **0.4944** / 0.4947 | **0.1405** / 0.1290 |

- **Only logit + CatBoost passes the rule,** and narrowly.
  - On 2005-2022 it is better than ELO on podium (-0.0025, interval
    -0.005 to -0.000) and points (-0.0023). It is level on winners
    (-0.011, interval -0.033 to +0.010).
  - On 2023+ it is level everywhere: winners -0.012, podium -0.0003,
    points -0.0004, RPS -0.0003, none significant.
  - No single model qualifies, so the tie-break leaves it as the rule's
    pick (`recommended` in its `.json`).
- **XGBoost's worse 2023+ podium is not seed luck.** It is worse than the
  logit by +0.0027 ± 0.0002 across 3 seeds. So every ensemble that
  includes it fails the 2023+ podium check too.
- **Seed averages** change nothing that matters, as after qualifying.
- **My recommendation pre-race: still keep ELO.**
  - logit + CatBoost is one pass out of 11 candidates tried, on gains
    of 1% or less that vanish on 2023+.
  - That is what one would expect by luck from that many tries.
  - It would add two models and the feature pipeline to the pre-race
    path for no measurable gain.
  - It is ready (`race_predictions_ens_logit_catboost_pre.parquet`) if
    you would rather follow the rule strictly.

### Recommendation for the app (step 6d)

- **After qualifying: `xgb`** (`race_predictions_xgb_post_quali.parquet`,
  `models/xgb_post_quali.*`).
  - It is best or tied best on every score in both periods.
  - Its lead over the logit holds across seeds.
  - No seed average or ensemble is significantly better.
  - The logit is the runner-up: almost as good, and readable, if a
    transparent model is preferred.
- **Pre-race: keep ELO.**
  - Of the single models, none passes the rule: better than ELO on every
    score on 2005-2022 and no worse on the 2023+ podium, points and RPS.
  - Only the logit + CatBoost ensemble passes, narrowly and with no
    measurable gain on 2023+ (above).
- **For 6d.**
  - `rank_models.read_table(model, stage)` returns a table in exactly
    `cached_predictions`' format, so `calibration.race_table` works on it
    unchanged.
  - It covers the races from 2003 only (out of sample).
  - The next, unrun race has no feature row yet, so the app's next-race
    prediction needs the features built for it, plus the saved model and
    its temperature (in `output/models/<model>_<stage>.json`).
  - Rerun `py train_rank_models.py --stage post_quali --models xgb` after
    new races (a few minutes).

### What the evidence chose, and why

Walk-forward losses per race on 2005-2022, after qualifying: the whole
classified order, the first three places, and the winner among the
finishers. All use the same temperatures, fitted on the whole order.

| model | order | top 3 | winner |
|---|---|---|---|
| ELO, its own settings (525 / 400 top 3) | 27.97 | 5.02 | 1.538 |
| ELO strengths with a fitted temperature | 27.46 | 5.03 | 1.542 |
| logit: ELO + qualifying (straight-line grid slot) | 26.55 | 4.51 | 1.306 |
| ... + race-pace form | 26.44 | 4.49 | 1.312 |
| ... gaps clipped at the 2% / 98% quantiles | 26.37 | 4.49 | 1.302 |
| ... + log grid rank (the chosen set) | 26.37 | 4.38 | 1.212 |

- **Qualifying is most of the gain.** This matches 6a's signal check.
- **The log grid rank fixes the winners.** With only a straight line in
  the grid slot, pole is worth too little.
  - A pole dummy (26.49) or a front-row dummy (26.53) was worse.
- **Gaps are clipped at the 2% / 98% quantiles.** Wet qualifying gives
  gaps of 10-37%, which dominate a linear term unclipped.
  - Clipping 5% or 10% was worse.
  - So was clipping only the slow tail.
- **Missing qualifying times** (the qualifying set, before clipping).
  Training from 1990 with a race-average fill and indicators was best:
  26.55. Without the indicators: 26.55.
  From 1996: 26.56. From 2004: 27.40. On 2008-2022, where every variant
  has a fair start, the 2004 start is still worst (27.40 vs 27.32). The
  extra seasons beat cleaner data.
- **Not kept.**
  - Grid × circuit terms (`circ_grid_corr_rel × grid slot`,
    `circ_pole_win_rel × pole`, `street × grid slot`) were slightly worse,
    as 6a's signal check suggested.
  - Splitting ELO into D and C was worse after qualifying (26.48 vs
    26.44), but better pre-race.
- **Pre-race,** ELO with its own settings: 28.41 / 5.19 / 1.596. The
  "split" set: 27.56 / 5.15 / 1.602. A log ELO-rank term was worse.
- **Trees.**
  - Each tree model was tuned over the learning rate, depth and number
    of trees.
  - `xgb_pl` overfits within 100-300 trees, so it got a slow learning
    rate and large leaves.
  - CatBoost PairLogit was only timed, never scored: it is about 4 times
    slower than YetiRank (a full walk-forward would take about 25
    minutes) and does the same pairwise job, so it is off by default.
  - CatBoost and `xgb_pl` are best starting from ELO's strength; `xgb`
    is best from scratch.
- **Two temperatures, and where the main one is fitted.**
  - How predictable a place is falls steadily down the order.
    Fitted on P4-P5, `t_top` is about 1.3 × `t`, the same ratio as
    ELO's 525 / 400. Against a `t` fitted on the whole order it is about
    2 ×.
  - With one temperature for P4 to the last car, fitting it on the
    whole order makes it too flat for the points places.
    - It was fitted instead on P4-P5 (`--temp-places`, chosen by
      simulated points log loss: P4-P5, P4-P6, P4-P8 and the whole
      order were tried).
    - This improves points log loss by 0.01 after qualifying and 0.008
      pre-race, and leaves win and podium unchanged.
  - Rescaling ELO's own strengths this way gains nothing (`elo +
    temperature`), so the models' gains come from the features, not the
    rescaling.
  - 3 top places was best on the top-3 loss for every model. 1 top place
    is better for the winner alone (1.185 vs 1.217 for the logit), so the
    podium choice costs a little on win log loss.

### What the models learned

**Logit after qualifying** (final model, 1990-2026). Each effect is in ELO
points: how much ELO strength the model treats as equal to it.

- **Grid slot, in a 20-car field:**
  - pole vs P2: 369 points
  - P2 vs P3: 238
  - P5 vs P6: 137
  - P10 vs P11: 98
  - a pit-lane start: a further 354
- **Qualifying gap:** 0.1% is worth 16 points.
- **Race pace form:** 1% of driver race pace is worth 274 points, and 1%
  of team race pace another 274. Team gap to the winner: 178 per 1%.
  Fastest lap: 81 per 1%.
- **Gap to the teammate:** 1% slower than the teammate costs 75 points,
  beyond the grid and the pole gap. This is small, and the opposite sign
  to 6a's raw beyond-grid correlation, which didn't hold the pole gap
  fixed.
- **ELO's own weight after qualifying is small.** One ELO point is worth
  0.26 rating points of simulation strength, against 1 in the ELO
  simulation: qualifying already shows most of the car's pace.

**Logit pre-race.**
- D and C get almost equal weight per point (0.00195 vs 0.00185), so the
  model puts less weight on the car than ELO's 1.25 does.
- 1% of driver race pace is worth 107 driver-ELO points; team pace 115,
  team gap to the winner 69, fastest lap 21 (per 1%).

**Trees** (mean |SHAP|, `output/rank_models_importance_<stage>.csv`).
- **After qualifying:**
  - the grid slot and rank, ELO strength and the car's ELO, the
    qualifying gap, driver and team race pace and log ELO rank;
  - then a long tail: age, team consistency and starts.
- **Pre-race:**
  - ELO strength, the car's ELO, the log ELO rank, race pace and ELO's
    podium chance;
  - CatBoost leans more on team race pace and finishing rate.

### Files (output/, gitignored)

- `race_predictions_<model>_<stage>.parquet` (+ `.json`): the model's
  prediction table, with exactly the columns of
  `race_predictions_<stage>.parquet`, for 2003 on. The `.json` records the
  settings, the temperatures' setup and whether the model is the
  recommended one.
- `rank_models_scores_<stage>.csv`: model × period × metric with
  intervals. The `reference` column says what `diff` is against: `elo`,
  or the recommended model, so the models are compared with each other.
- `rank_models_bands_<stage>.csv`: calibration bands for win, podium and
  points (per points era), for every predictor.
- `rank_models_tuning_<stage>.csv`: every setting and number of trees
  tried, with the walk-forward losses.
- `rank_models_importance_<stage>.csv`: logit coefficients (per unit,
  per sd, in ELO points and in rating points) and the trees' mean |SHAP|
  (plus CatBoost's PredictionValuesChange and XGBoost's total gain).
- `rank_models_temperatures_<stage>.csv`: each season's `t` / `t_top`.
- `rank_models_seeds_<stage>.csv`: the seed check, every seed's scores
  next to the logit's.
- `models/<model>_<stage>.json` (+ `.cbm` CatBoost / `.ubj` XGBoost /
  `.lgb.txt` LightGBM): the final models, trained on 1990 to the latest
  season, with their temperatures and settings.
  - A seed average's members are `models/<model>_seeds_<stage>_seed<N>.*`.
  - An ensemble's `.json` names its components and how they are
    combined.
- The scores CSVs now come from the seed / ensemble runs, which left out
  `xgb_pl`. Its earlier table and model files are still in `output/`, and
  its scores are in the tables above.

## Retirement models (step 6c)

`f1elo/dnf_models.py` trains machine-learned retirement models. It tests
whether they beat the ELO retirement model (`f1elo/reliability.py`, plus
the grid-slot step after qualifying), first on retirements, then end to
end in the race simulation.

```powershell
py train_dnf_models.py                                      # both stages, every model (~23 min)
py train_dnf_models.py --stage post_quali --models hazard   # one model (~3 min)
py train_dnf_models.py --stage pre --models logit,hazard --hazard-sets full --lam 0.001 0.003
py train_dnf_models.py --models logit,hazard --train-start 1970 1980 1990 --no-sim --no-save
py test_dnf_models.py --trees                               # checks (fits, leakage, format), ~3 min
```

### The models

| model | what |
|---|---|
| `logit` | logistic regression on "did not finish" |
| `xgb` | XGBoost `binary:logistic`, starting from ELO's P(DNF) (the trees fit the correction) |
| `hazard` | **discrete-time hazard model**, logistic: the chance of retiring in each part of the race, given the car is still running |
| `hazard_cr` | the same with competing risks: incidents vs everything else |
| `hazard_xgb` | XGBoost on the interval rows, the interval a feature, starting from ELO's P(DNF) spread evenly over the intervals |

- **Intervals.** Each race is split by the share of the winner's laps
  completed (`y_laps_share`):
  - lap 1 (no lap completed);
  - up to 25%;
  - 25-50%;
  - 50-75%;
  - 75-100%.

  A finisher is at risk in all five intervals; a car that retires is at
  risk up to the interval it stopped in. P(DNF) = 1 - Π(1 - h_k).
- **Interval terms.** A term can act on every interval, on lap 1 only
  (`@lap1`), on the rest only (`@later`), or with one slope per interval
  (`@iv`). So the grid slot can matter on lap 1 differently from later,
  and the era's level can differ by phase.
- **Competing risks** (`hazard_cr`). One logit per cause per interval
  (Begg-Gray), combined as a multinomial: incidents (accident, collision,
  spin, damage, puncture) and everything else (mechanical plus "other").
  - Retirements with an unknown cause ("Retired", nearly all of them since
    2023) are split between the causes by the model's own posterior share
    (one EM step), so they still count.
- **"Other" retirements** are rare: 3-5% of retirements before 2023, about
  11% since, mostly disqualifications. Examples: disqualified, withdrew,
  did not start, injured.
  - They stay retirements, in the interval where the car stopped. A
    did-not-start falls in lap 1; a disqualification after the flag in
    the last interval.
  - `hazard_cr` counts them with the non-incident cause.
- **Features.** From the step 6a table:
  - ELO's P(DNF) (as a logit);
  - the field's retirement rate (the era's level);
  - team and driver retirement rates relative to that level;
  - the circuit's retirement and lap-1 retirement history (relative);
  - street circuit;
  - the first 7 races of a rules era;
  - field size;
  - ELO driver and car ratings, the log of the ELO strength rank;
  - starts, age, and driver and team finishing form;
  - after qualifying, grid slot, slot², log grid rank, the gap to pole
    (slow tail clipped), and places lost to a grid penalty.

  Clipped at the 2% / 98% quantiles. A missing value takes the race's
  average and gets a missing-value indicator.
  - The trees get every stage feature (relative versions) plus these.
- **Leakage.** Grid 0 also marks cars that withdrew before the start,
  which isn't known after qualifying. So there is no pit-lane flag, grid
  rank or grid-missing indicator: grid 0 counts as the last slot, as in
  the ELO grid step. `test_dnf_models.py` checks that no `y_` column or
  one of these is an input.
- **Penalty.** L2 on the standardised terms. ELO's P(DNF), the field's
  rate, the intercept and the interval terms are not penalised: shrinking
  them pulled every prediction toward the training average, and the
  hazard models then over-predicted 2023+ (0.159 vs 0.127).

### Validation

- **As in step 6b.**
  - Walk-forward season by season: for every season from 2003 (where the
    6b tables start), train on 1990 to the season before, and predict it.
  - Settings (term set, penalty, trees) are chosen on retirement log loss
    over 2005-2022.
  - 2023-2026 is the holdout, predicted the same way with the settings
    frozen.
- **Training start.** Tested, not assumed. 1990 was best or tied in both
  stages, against 1980 and 1970. Tuning log loss after qualifying:
  - hazard: 0.4679 (1990), 0.4684 (1980), 0.4697 (1970);
  - logit: 0.4693 (1990), 0.4693 (1980), 0.4700 (1970).
- **The shared race factor** (`dnf_race_corr`) is refitted for every
  P(DNF), ELO's included, on 2005-2022, by the log loss of the number of
  finishers per race (exact distributions).
- **End to end.**
  - Every race in the order model's table is simulated with each P(DNF)
    and its race factor, with the same seeds: from 2004 after qualifying
    (6b's `xgb` table starts there), from 2003 pre-race.
  - The finishing order is 6b's `xgb` after qualifying and ELO's
    pre-race, as 6d will use them.
  - Each is scored against the same order with ELO's retirements. With
    ELO's P(DNF) the simulation reproduces the cached `xgb` and ELO
    tables exactly.
- **The rule.** Keep a model only if it:
  - beats ELO's retirement chance on log loss over 2005-2022;
  - is no worse on 2023+;
  - is not significantly worse end to end on win, podium or points log
    loss or Brier, or RPS, in either period (95% paired interval above 0).

  The kept model with the lowest tuning log loss is recommended.

### Results: retirements

Retirement log loss, 2005-2022 (walk-forward) / 2023-2026 (holdout), with
the difference from ELO (95% interval, races resampled 2,000 times).
`auc race` is the AUC within each race: how well the model ranks the cars
of one race. Every row uses its own refitted race factor.

**After qualifying**

| predictor | log loss | vs ELO, 2005-2022 | vs ELO, 2023+ | AUC race | finishers ll | race factor |
|---|---|---|---|---|---|---|
| ELO (with the grid step) | 0.4719 / 0.3726 | | | 0.597 / 0.607 | 2.154 / 1.914 | 0.06 |
| base rate | 0.4795 / 0.3808 | +0.0076 | +0.0082 | 0.5 / 0.5 | 2.159 / 1.911 | 0.055 |
| logit | 0.4687 / **0.3691** | -0.0032 (-0.0055..-0.0007) | -0.0035 (-0.0084..+0.0004) | 0.604 / 0.628 | 2.136 / 1.891 | 0.05 |
| **hazard** | **0.4679** / 0.3696 | **-0.0040 (-0.0062..-0.0017)** | -0.0030 (-0.0078..+0.0010) | 0.603 / **0.634** | 2.131 / 1.897 | 0.05 |
| hazard_cr | 0.4681 / 0.3696 | -0.0038 | -0.0030 | 0.601 / 0.631 | 2.130 / 1.896 | 0.05 |
| xgb | 0.4696 / 0.3721 | -0.0023 | -0.0005 | 0.598 / 0.615 | 2.131 / 1.914 | 0.05 |
| hazard_xgb | 0.4695 / 0.3716 | -0.0024 | -0.0010 | 0.598 / 0.617 | 2.133 / 1.910 | 0.05 |

**Pre-race**

| predictor | log loss | vs ELO, 2005-2022 | vs ELO, 2023+ | AUC race | finishers ll |
|---|---|---|---|---|---|
| ELO | 0.4723 / 0.3744 | | | 0.591 / 0.588 | 2.154 / 1.915 |
| logit | 0.4696 / **0.3724** | -0.0028 (-0.0051..-0.0004) | -0.0020 (-0.0067..+0.0019) | 0.597 / 0.593 | 2.133 / 1.892 |
| **hazard** | **0.4689** / 0.3726 | **-0.0034 (-0.0054..-0.0013)** | -0.0018 (-0.0061..+0.0019) | 0.594 / 0.598 | 2.128 / 1.895 |
| hazard_cr | 0.4690 / 0.3726 | -0.0033 | -0.0018 | 0.593 / 0.600 | 2.127 / 1.895 |
| xgb | 0.4702 / 0.3743 | -0.0022 | -0.0002 | 0.596 / 0.597 | 2.130 / 1.911 |
| hazard_xgb | 0.4703 / 0.3738 | -0.0020 | -0.0006 | 0.592 / 0.593 | 2.133 / 1.905 |

- **The gains are modest, as 6a's signal checks said they would be.**
  - About 0.7-0.9% of the log loss on 2005-2022, significant for every
    model.
  - Smaller on 2023+, where every interval crosses 0. The direction is the
    same.
- **The logistic models beat the trees.** The XGBoost versions gain about
  half as much on 2005-2022 and almost nothing on 2023+.
- **The hazard structure helps a little.**
  - The hazard model is the best on 2005-2022 in both stages, but only
    just ahead of the plain logit: -0.0009 after qualifying (interval
    -0.0018..+0.0001) and -0.0006 pre-race (-0.0015..+0.0003).
  - On 2023+ the logit is marginally ahead.
  - Competing risks add nothing over the single hazard (±0.0002).
- **Era starts** (the first 7 races of a rules era, a weakness of the ELO
  model since step 4). Predicted vs actual retirement rate:

  | | ELO | hazard | actual |
  |---|---|---|---|
  | 2009, 2014, 2017, 2022 (28 races) | 16.7% | 19.1% | 20.9% |
  | 2026 (7 races) | 13.2% | 14.8% | 23.4% |

  - In 2026 the log loss improves by 0.029 (interval -0.058..-0.003)
    after qualifying, and by 0.024 pre-race.
  - So the `era_early` term (+0.26 / +0.23 log-odds on lap 1 / later)
    helps, but under-predicts a big rule change like 2026.
- **The number of finishers.**
  - Every new P(DNF) predicts it better: finishers log loss 2.131 vs
    2.154 on 2005-2022, 1.897 vs 1.914 on 2023+.
  - Part of the race-to-race spread is now explained, so the refitted
    race factor is a little lower: 0.05 vs 0.06 for ELO's P(DNF).
  - Refitted on 2005-2022, ELO's own factor comes out at 0.06, not
    step 4's 0.04 (fitted on 1990-2022). At 0.04 its variance ratio is
    1.11.
  - Retirement counts per race, predicted vs actual, are in
    `dnf_models_finishers_<stage>.csv`.
- **Calibration** (`dnf_models_bands_<stage>.csv`). The hazard model is
  within 3 points of the actual rate in every band from 5% to 40% on
  2005-2022 (the 25-30% band: 0.27 predicted vs 0.24 actual). Its 40-50%
  band is 0.43 predicted vs 0.39 actual (130 cars).
  - The level follows the era as well as ELO's: 19.8% predicted vs 18.8%
    actual on 2005-2022, and 13.0% vs 12.7% on 2023+. ELO gives 19.5%
    and 12.8%.

### Results: end to end

The race simulation with each P(DNF) and its race factor, against the
same finishing order with ELO's retirements: `xgb` after qualifying, ELO
pre-race. 2005-2022 / 2023-2026, differences with 95% intervals
(`dnf_models_sim_scores_<stage>.csv`).

**After qualifying (xgb order)**

| retirements | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| ELO (as the 6b `xgb` table) | 1.3550 / 1.1186 | 0.2140 / 0.2072 | 0.4646 / 0.4474 | 0.1341 / 0.1165 |
| ELO, race factor 0.06 | +0.0001 / -0.0000 | +0.0000 / -0.0000 | +0.0000 / +0.0001 | 0.0000 / 0.0000 |
| logit | -0.0007 / -0.0022 | +0.0004 / -0.0001 | -0.0009 / -0.0017 | -0.0003 / -0.0005 |
| **hazard** | -0.0005 / -0.0007 | +0.0002 / -0.0001 | **-0.0016** (-0.003..-0.001) / -0.0018 | **-0.0005** / -0.0006 |
| hazard_cr | -0.0004 / +0.0001 | +0.0001 / -0.0002 | -0.0017 / -0.0019 | -0.0005 / -0.0006 |
| xgb | +0.0002 / +0.0003 | +0.0002 / -0.0001 | -0.0001 / -0.0005 | -0.0002 / -0.0001 |
| hazard_xgb | +0.0005 / +0.0008 | +0.0002 / -0.0001 | -0.0002 / -0.0010 | -0.0002 / -0.0002 |

**Pre-race (ELO order)**

| retirements | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| ELO | 1.7408 / 1.5813 | 0.2505 / 0.2597 | 0.4967 / 0.4948 | 0.1410 / 0.1291 |
| logit | -0.0027 / -0.0001 | -0.0003 / -0.0002 | -0.0010 / +0.0003 | -0.0004 / -0.0002 |
| **hazard** | -0.0021 / +0.0024 | **-0.0007** / -0.0003 | **-0.0019** / -0.0005 | **-0.0006** / -0.0003 |
| hazard_cr | -0.0020 / +0.0033 | -0.0008 / -0.0004 | -0.0021 / -0.0007 | -0.0006 / -0.0004 |
| xgb | -0.0006 / +0.0010 | +0.0001 / -0.0000 | -0.0003 / +0.0001 | -0.0002 / -0.0000 |
| hazard_xgb | -0.0000 / +0.0013 | +0.0001 / +0.0000 | -0.0003 / +0.0001 | -0.0002 / -0.0001 |

- **Retirements are a small part of the race scores.** The gains are
  0.3-0.4% of the points log loss and RPS, under a tenth of what 6b's
  finishing order gained. Changing ELO's race factor from 0.04 to 0.06
  changes nothing.
- **Points and RPS gain most.** These depend on which midfield cars
  finish.
- **Winners barely move, and can go the wrong way.** The first hazard
  model was significantly worse on 2005-2022 winners (+0.004). It put
  the favourites' P(DNF) too high: 12.6% for the top 2 cars by ELO
  strength, against 9.3% actual (ELO 10.6%).
  - Adding the log of the ELO strength rank and of the grid rank (6b's
    key term) fixed it: 11.6% for the actual winners, with ELO at 11.4%.
- **The verdict.**
  - After qualifying, `logit` fails the rule on a tiny but significant
    podium Brier rise (+0.0001). `hazard`, `hazard_cr`, `xgb` and
    `hazard_xgb` pass.
  - Pre-race, `hazard_xgb` fails (2023+ winners +0.0013, interval
    +0.000..+0.002). `logit`, `hazard`, `hazard_cr` and `xgb` pass.
  - In both stages `hazard` has the lowest tuning log loss of those that
    pass.

### What the hazard model learned

Observed hazard per interval (the share of cars still running that retire
in it) for every race from 1980. Incidents are accidents, collisions,
spins, damage and punctures; the rest is mechanical plus "other". Causes
are mostly unknown since 2023.

| era | lap 1 | to 25% | 25-50% | 50-75% | 75-100% | retired | incident | rest |
|---|---|---|---|---|---|---|---|---|
| 1980-89 | 0.046 | 0.168 | 0.173 | 0.180 | 0.124 | 52.8% | 12.8% | 38.7% |
| 1990-99 | 0.056 | 0.124 | 0.153 | 0.164 | 0.092 | 46.8% | 16.6% | 30.0% |
| 2000-08 | 0.045 | 0.077 | 0.084 | 0.096 | 0.061 | 31.4% | 11.2% | 20.1% |
| 2009-16 | 0.033 | 0.043 | 0.047 | 0.042 | 0.029 | 18.0% | 6.9% | 9.7% |
| 2017-22 | 0.029 | 0.039 | 0.032 | 0.039 | 0.030 | 15.7% | 6.9% | 8.6% |
| 2023+ | 0.030 | 0.031 | 0.026 | 0.033 | 0.014 | 12.7% | (unknown) | |

- **Mechanical risk collapsed; lap 1 didn't.**
  - The non-incident hazard per quarter of the race fell from 0.12-0.14 in
    the 1980s to about 0.02-0.03 since 2009.
  - The lap-1 hazard, three-quarters incidents, only fell from about 0.05
    to 0.03.
  - So lap 1 is now as risky as any quarter of the race. The model needs
    the era's level per interval (`lg_base@iv`): its slope on lap 1 is a
    third of the later intervals' (0.32 vs 0.75-0.96 log-odds per unit).
- **Lap 1 and the grid.** The final model (1990-2026), with every 2025 car
  moved to each grid slot:

  | grid | 1 | 2 | 3 | 5 | 8 | 10 | 15 | 20 |
  |---|---|---|---|---|---|---|---|---|
  | lap-1 retirement | 1.3% | 1.5% | 1.7% | 2.0% | 2.4% | 2.6% | 3.3% | 4.2% |
  | later retirement | 6.8% | 7.3% | 7.6% | 8.1% | 8.7% | 9.0% | 9.7% | 10.3% |
  | P(DNF) | 8.0% | 8.7% | 9.2% | 10.0% | 10.8% | 11.4% | 12.6% | 14.0% |

  - The grid matters most on lap 1: from pole to P20 the lap-1 risk
    triples, the rest of the race rises by half. The log grid rank makes
    the front of the grid safest.
  - Observed 2014-2026 lap-1 retirement rates: pole 1.5%, P2-P3 2.2%,
    P7-P10 3.1%, P16 and back 3.7%.
  - Pre-race the log ELO rank plays the same role.
- **Other terms** (final model, log-odds).
  - The circuit's lap-1 history acts on lap 1: +2.3 per unit of the
    relative lap-1 retirement share, i.e. +0.023 for a circuit 1 point
    above the field.
  - Its retirement history acts later: +1.7 per unit.
  - Street circuits: +0.16 on lap 1, +0.20 later.
  - Era start: +0.26 on lap 1, +0.23 later.
  - The team's rate relative to the era acts later (+0.13); the driver's
    on both (+0.18 / +0.21).
  - Experienced drivers retire less on lap 1 (-0.10 per log start).
  - ELO's own P(DNF) gets little weight once these are in (0.01 on lap 1,
    0.07 later).
  - All coefficients: `dnf_models_importance_<stage>.csv`.
- **Competing risks on 2023+.** Here the causes are unknown. The cause
  model, fitted on the known causes, estimates 5.6% of cars per race
  retiring from an incident and 7.6% from anything else. For 2017-2022,
  where causes are known, it gives 6.7% / 9.7%, against 6.9% / 8.6%
  actual.
- **Weak spot.** Lap 1 is over-predicted on 2005-2013 (0.049 vs 0.037).
  The lap-1 rate fell faster than the era's level suggests. Later
  intervals are close in every era.

### Recommendation for the app (step 6d)

- **After qualifying: `hazard`**, with `xgb`'s finishing order
  (`race_predictions_xgb+hazard_post_quali.parquet`,
  `models/dnf_hazard_post_quali.json`, race factor 0.05).
  - It is the best retirement model on 2005-2022 (-0.0040, interval
    -0.0062..-0.0017) and better than ELO on 2023+ (-0.0030).
  - End to end it improves points log loss and RPS in both periods and
    leaves winners and podium level.
  - The plain logit is a near-equal alternative on retirements, but it
    failed the end-to-end rule on podium Brier.
- **Pre-race: keep ELO's retirement model** (decided 2026-12-01).
  - `hazard` passes the rule pre-race too (with ELO's order:
    `race_predictions_elo+hazard_pre.parquet`,
    `models/dnf_hazard_pre.json`, race factor 0.05). Its `.json` files
    are set to `recommended: false`.
  - The gain is small. On 2005-2022, points log loss is -0.0019, podium
    -0.0007 and RPS -0.0006. On 2023+, the retirement gain has an
    interval across 0, and winners are +0.0024 (-0.001..+0.005, not
    significant).
  - Using it would mean building a pre-race feature row for the unrun
    race. ELO's finishing order doesn't need one.
- **How much the app's numbers change** (2023-2026 races, hazard vs ELO's
  retirements, percentage points):

  | | average change | 90% of cars within |
  |---|---|---|
  | P(DNF) | 2 | 4.5 |
  | points chance | 1 | 2 |
  | podium chance | 0.2 | 0.6 |
  | win chance | 0.05 | 0.15 |

  - The cost is negligible: about 1 ms per race for the hazard P(DNF),
    against about 60 ms to simulate the race 10,000 times.
- **For 6d.**
  - `dnf_models.read_table(order, dnf, stage)` returns the table, in
    exactly `cached_predictions`' format.
    - It covers 2004 on after qualifying and 2003 on pre-race, all out of
      sample.
    - The `.json` has the settings and `recommended`.
    - `strength` is the order model's, as in 6b.
  - To predict a new race:
    - Build its feature row, plus the derived columns of
      `dnf_models.add_derived`.
    - Load the model from `models/dnf_hazard_<stage>.json`: its design
      (terms, clip bounds, means, sds), coefficients and interval edges.
    - P(DNF) = 1 - Π(1 - h_k).
    - Simulate with `dnf_race_corr` 0.05, the cars in ELO's pre-race
      order.
  - Rerun `py train_dnf_models.py --stage post_quali --models hazard`
    after new races (a few minutes). A rerun sets `recommended` by the
    rule again, so after a pre-race rerun, set the pre-race flag back to
    false.

### Files (output/, gitignored)

- `race_predictions_<order>+<model>_<stage>.parquet` (+ `.json`): the
  order model's prediction table with this P(DNF) and race factor:
  `xgb+<model>` after qualifying, `elo+<model>` pre-race. Exactly the
  columns of `race_predictions_<stage>.parquet`, races from 2004 after
  qualifying and 2003 pre-race.
- `dnf_models_scores_<stage>.csv`: retirement scores per predictor and
  period (2005-2022, 2023+, and the era starts in each), with the log
  loss difference from ELO and its interval, and the race factor.
- `dnf_models_sim_scores_<stage>.csv`: end-to-end scores, in the format
  of `rank_models_scores_<stage>.csv`.
- `dnf_models_bands_<stage>.csv`: calibration bands of P(DNF) per
  predictor, period and group (all, era, era start).
- `dnf_models_corr_<stage>.csv`: finisher-count log loss and variance
  ratio per race factor, per predictor.
- `dnf_models_finishers_<stage>.csv`: retirements per race, actual vs
  predicted number of races.
- `dnf_models_hazard_<stage>.csv`: observed vs walk-forward predicted
  hazard per interval and era, with the incident share among known
  causes.
- `dnf_models_grid_post_quali.csv`: lap-1 and later retirement by fifth
  of the grid, observed vs predicted.
- `dnf_models_tuning_<stage>.csv`: every setting tried.
- `dnf_models_importance_<stage>.csv`: logit coefficients (per sd and
  per unit, per cause for `hazard_cr`), trees' mean |SHAP|.
- `models/dnf_<model>_<stage>.json` (+ `.ubj` for XGBoost): the final
  models, trained on 1990 to the latest season, with their race factor.

## The ML models in the app (step 6d)

The Predictions view offers two models at both stages, "ML" (the default)
and "ELO", so they can be compared. ML is a finishing-order model from 6b
plus the `hazard` retirement model from 6c, in the same race simulation
(shared race factor 0.05, cars drawn in ELO's pre-race order):

| stage | finishing order | vs ELO |
|---|---|---|
| after qualifying | `xgb` (XGBoost rank:pairwise) | better on every score, both periods |
| before qualifying | `ens_logit_catboost` (the mean of the rank-ordered logit's and CatBoost's calibrated scores) | a little better: significant on 2005-2022, not on 2023+ (below) |

Before qualifying, 6b and 6c had kept ELO because the gains were small. On
2026-12-02 the user chose to offer ML there too: its win, podium and points
chances still differ from ELO's, and the two are worth seeing side by side.
`f1elo/ml_predict.py` (`CHOSEN`) does the work; the app reads it through
`predictions_app.load_predictions`, as before. A race is predicted one of
four ways, and the page says which:

| race | how | out of sample? |
|---|---|---|
| 2004 to the models' training end | the stage's cached walk-forward table, `race_predictions_xgb+hazard_post_quali.parquet` / `race_predictions_ens_logit_catboost+hazard_pre.parquet` (identical numbers in the app) | yes: each season by models trained on the seasons before it |
| after the training end, result in | the saved final models in `models/` (`xgb_post_quali.*`; `ens_logit_catboost_pre.json` with `logit_pre.json` and `catboost_pre.*`; `dnf_hazard_<stage>.json`), on the race's feature row | yes: the race came after the training data |
| the next race | the same final models, on a feature row built for the unrun race (below): before qualifying on its entry list, after qualifying from its qualifying | yes |
| before 2004 | ELO, with a note: the walk-forward needs earlier seasons to train on | – |

The final models were trained on 1990 to the latest race at training time.
The model files only record the season (`"train": [1990, 2026]`), so the
last race is read from the walk-forward table written in the same run (same
`data` fingerprint): currently 2026 R21 Las Vegas. Newer races get a
"trained through ..., N newer races" note in the sidebar; Qatar 2026 (R22)
is the first, predicted by the final models at both stages.

**A final-model race differs from its walk-forward version.** For example,
Las Vegas 2026 (the last training race, so in-sample for the final models
and only usable as a check): after qualifying, Verstappen win 52.0% final
vs 55.1% walk-forward. The final models were trained on one more season
(2026, including that race), and their temperature is fitted on every
walk-forward season rather than the seasons before 2026. For a race after
the training end, the final models are what the next walk-forward would
use anyway, except that the walk-forward refits a season at a time.

### Before qualifying

The pre-race table didn't exist as one file: 6b's ensemble table has ELO's
retirements and 6c's hazard table ELO's finishing order. `py
backtest_ml_calibration.py --stage pre --build` combines them
(`ml_predict.build_table`): the ensemble's strengths and season
temperatures with the hazard model's walk-forward P(DNF), race factor 0.05.
That is what `train_dnf_models.py --order ens_logit_catboost` would write,
for every race both tables have (it first checks that the ensemble's
strengths reproduce its own table exactly). Every race 2004 on:

| | win ll | podium ll | points ll | RPS | DNF ll |
|---|---|---|---|---|---|
| ML, 2005-2022 | **1.728** | **0.2476** | **0.4931** | **0.1401** | **0.4689** |
| ELO, 2005-2022 | 1.741 | 0.2505 | 0.4967 | 0.1410 | 0.4723 |
| ML, 2023-2026 | **1.572** | **0.2589** | **0.4934** | **0.1284** | **0.3727** |
| ELO, 2023-2026 | 1.581 | 0.2597 | 0.4948 | 0.1291 | 0.3744 |

- ELO minus ML (positive = ML better), 2005-2022: podium +0.0029
  (+0.0008..+0.0050), points +0.0037 (+0.0015..+0.0058), RPS +0.0009
  (+0.0005..+0.0013), DNF +0.0034 (+0.0013..+0.0054); winners +0.013
  (interval across 0).
- On 2023-2026 every score favours ML, but no difference is significant
  (podium +0.0008, -0.0023..+0.0041).
- The combination does better than either part did alone in 6b / 6c (the
  ensemble's 2023+ podium was level with ELO).
- Podium favourites above 80%: 0.840 predicted vs 0.754 actual (122 cases,
  2005-2022), overconfident like ELO's.

The next race before qualifying uses the same entry list as ELO's
prediction: the latest race's, with any seats changed. Its ELO columns equal
`simulate.predict_next_race`'s exactly.

### Retraining

Retrain after new races, so they join the walk-forward tables and the final
models see them (from the f1_elo_app folder):

```powershell
py train_rank_models.py --stage post_quali --models xgb
py train_dnf_models.py --stage post_quali --models hazard
py backtest_ml_calibration.py --stage post_quali
py train_rank_models.py --stage pre --models logit,catboost --ensembles logit+catboost
py train_dnf_models.py --stage pre --models hazard
py backtest_ml_calibration.py --stage pre --build
```

After qualifying: about 6 and 5 minutes. On the same data they rebuild the
same models: identical temperatures, settings and race factor. Before
qualifying: about 8.5, 3.5 and 1 minutes (on the data with Qatar added, so the
retrained ensemble table includes it). When races have been added since the
training end, the app's sidebar has a "How to retrain" button with the stage's
commands. (The full runs, every model
and both stages, take about 25 minutes per script.) The last command of
each stage refreshes the Calibration view's ML numbers; `--build` also
rebuilds the pre-race table from the two new ones.

Until you retrain, newer races are predicted by the final models, which is
still out of sample. Retraining once or twice a season is enough: one race
adds about 1/700 to the training data.

### The next race after qualifying

Once a weekend's qualifying is in the data, its prediction appears without
waiting for the race. "Check for new races" fetches qualifying with the
results, and its report says when an after-qualifying prediction is ready.
The Next race option then has both stages.

`ml_predict.pending_stage` builds the race's row the way the walk-forward
table's rows were built, from data available after qualifying:

- **ELO.** The engine after the latest race runs this race's qualifying
  pass; the ratings are read between the qualifying and race passes (the
  `after_quali` hook), as `calibration.build_fields` does. Retirement counts
  are from earlier races only.
- **Features.** `features.build_all` runs over the data plus placeholder
  result rows for the race (the cars and the grid, no outcome), so form and
  circuit features come from earlier races only, and the qualifying
  features from this weekend. The `y_` labels are left empty.
- **Speed:** about 2 s for the features, a few ms for the models, about
  60 ms for the simulation; cached per data and grid.

`test_features_leakage.py` checks this path (`--pending-race`, default the
latest race and 2024-6). It deletes race R's result from a copy of the data,
so R is the copy's pending race. Built the app's way, R's row must equal
the full data's:

- before qualifying, on R's real entry list: every one of the 81 pre-race
  features and ELO's inputs (the copy still has R's qualifying, which the
  pre-race row must not use);

- with R's official grid, every one of the 94 after-qualifying features (ELO's
  included) and ELO's inputs;
- with the qualifying order, the full data's row put on the qualifying
  order the way `quali_grid_check.py` scored it. So the app serves exactly
  what was evaluated.

### The grid before the race

The after-qualifying features use the official starting grid
(`results.grid`, after penalties). Jolpica has no pre-race grid: its
`/qualifying` endpoint gives the qualifying classification, and the grid
only comes with `/results` after the race. Over 2005-2022, 30% of cars
started away from their qualifying position (a penalty, or one ahead of
them), in 70% of races.

`py quali_grid_check.py` (about 9 minutes) measures the cost, with the 6b /
6c settings unchanged. Every race 2004 on, walk-forward, 10,000 simulations.
Its official-grid run reproduces the cached xgb+hazard table exactly.

- **A**: the official-grid models, fed the qualifying order as the grid
  (grid features, ELO's grid step and ELO's simulated chances recomputed).
- **B**: xgb + hazard retrained with the qualifying order as the grid.

Difference from the official grid (positive = worse; 95% interval):

| | win ll | podium ll | points ll | RPS |
|---|---|---|---|---|
| A, 2005-2022 | +0.015 (-0.008..+0.038) | +0.0035 (+0.0015..+0.0056) | +0.0006 (n.s.) | +0.0003 |
| B, 2005-2022 | +0.030 (+0.003..+0.057) | +0.0043 (+0.0022..+0.0068) | +0.0009 (n.s.) | +0.0004 |
| A, 2023-2026 | -0.005 (-0.052..+0.043) | +0.0049 (+0.0014..+0.0093) | -0.0004 (n.s.) | +0.0002 |
| B, 2023-2026 | +0.027 (-0.025..+0.073) | +0.0054 (+0.0013..+0.0099) | -0.0003 (n.s.) | +0.0001 |

- **The app uses A** (`ml_predict.PENDING_SUFFIX = ""`). It is better than
  B on every score in both periods. Retraining without the grid throws
  away what the penalties taught the model.
- **The cost is small.** Podium log loss is +0.0035 / +0.0049
  (significant). Winners, points and RPS show no clear change. The model
  stays far ahead of ELO on the same qualifying order: winner log loss
  1.370 vs 1.677 (2005-2022) and 1.113 vs 1.523 (2023+).
- **Known penalties can be entered.** Under the Next race's "Grid
  penalties", enter places dropped, or a start from the back or the pit
  lane. The other cars move up, and the grid features and ELO's grid step
  use the result.
  - Example, checked in the app with Las Vegas 2026 as the pending race
    (its result removed from a copy of the data). Antonelli took pole but
    started 6th (5-place penalty), and Piastri went from 7th to 17th. On
    the qualifying order the model gives Antonelli 43.7% to win and
    Verstappen 29.6%. With the two penalties entered, it gives
    Verstappen 52.0%, Norris 16.0%, Russell 12.0% and Antonelli 8.7%:
    exactly the final models on the official grid. (Las Vegas is in the
    final models' training data, so this is a consistency check, not a
    forecast.)
- B's models are saved as `models/xgb_qgrid_post_quali.*` and
  `models/dnf_hazard_qgrid_post_quali.json` (`recommended: false`).
  Setting `PENDING_SUFFIX = "_qgrid"` would switch to them.

### Calibration

`py backtest_ml_calibration.py` (about 3 minutes for both stages) scores
each stage's walk-forward table, every race 2004 on, against ELO at the
same stage and, after qualifying, the grid-slot table. It writes
`output/ml_calibration_{scores,bands,finishers}_<stage>.csv` in the format
of `backtest_calibration.py`'s files. The Calibration view shows them
under Model "ML". After qualifying:

| | win ll | podium ll | points ll | RPS | DNF ll |
|---|---|---|---|---|---|
| ML, 2005-2022 | **1.355** | **0.2142** | **0.4630** | **0.1335** | **0.4678** |
| ELO, 2005-2022 | 1.677 | 0.2422 | 0.4854 | 0.1389 | 0.4719 |
| grid slot, 2005-2022 | 1.405 | 0.2379 | 0.5144 | 0.1432 | 0.4713 |
| ML, 2023-2026 | **1.118** | **0.2071** | **0.4456** | **0.1159** | **0.3696** |
| ELO, 2023-2026 | 1.523 | 0.2498 | 0.4805 | 0.1254 | 0.3724 |
| grid slot, 2023-2026 | 1.265 | 0.2364 | 0.5198 | 0.1295 | 0.3699 |

- The ML model is best on every score in both periods. On winners the
  grid slot comes closest, and its gap is not significant on 2005-2022.
- **Winners are better calibrated than ELO's.** ML favourites at 50-60%
  won 58.5% (94 cases) and at 60-80% won 63.4% (41 cases), on 2005-2022.
  ELO after qualifying rarely gives anyone over 60%.
- **Podium favourites above 80% are still somewhat overconfident**:
  0.866 predicted vs 0.817 actual (295 cases, 2005-2022). On 2023-2026 it
  is 0.887 vs 0.878 (90 cases). ELO after qualifying: 0.857 vs 0.766
  (1990-2022).

### Files

- `f1elo/ml_predict.py`: the chosen models per stage (`CHOSEN`), loading
  the final models (single models and ensembles), `predict`, the next race
  (`pending_stage`, both stages), the quali-order grid and `build_table`.
- `quali_grid_check.py` → `output/quali_grid_scores_post_quali.csv` (every
  predictor × period × score, against the official-grid ML model and
  against ELO on the qualifying order), plus B's models with `--save`.
- `backtest_ml_calibration.py` → `output/ml_calibration_*_<stage>.csv`, and
  `output/race_predictions_ens_logit_catboost+hazard_pre.parquet` (+ `.json`)
  when it is missing or with `--build`.

## Notes vs. the original notebook

- Same math, restructured: the global dicts/functions are now an `EloEngine`
  that holds its own state, so the UI can create one, run it, and query it.
- Data is merged once (the old `_x`/`_y` column renames are gone).
- The repeated "write CSV, read it back, write another CSV" steps are replaced
  by keeping everything in memory; `run_elo.py` saves one enriched results file
  at the end.
