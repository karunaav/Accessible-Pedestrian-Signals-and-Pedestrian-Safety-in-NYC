# Accessible Pedestrian Signals and Pedestrian Safety in NYC

Do Accessible Pedestrian Signals (APS) reduce pedestrian injuries at New York City
intersections? This project builds an intersection × year panel from NYC Open Data and
estimates the change in pedestrian injuries after APS activation, using intersections that
received APS later (or never) as comparison groups.

**Study period:** April 2016 – December 2023
**Design:** staggered two-way fixed-effects panel (treated = APS installed 2018–2022,
comparison = APS installed 2024 or later, plus a never-treated LPI-only group)

## Hypotheses

- **H1** — Intersections with an active APS have fewer pedestrian injuries than
  intersections without one, after accounting for intersection and year differences.
- **H2** — Any reduction is larger for pedestrians aged 65+ and for nighttime injuries.

## Data

All data comes from [NYC Open Data](https://opendata.cityofnewyork.us/) via the Socrata API:

| Dataset | ID | Use |
|---|---|---|
| Motor Vehicle Collisions – Crashes | `h9gi-nx95` | crash location, time, borough |
| Motor Vehicle Collisions – Person | `f55k-p6yu` | one row per person; pedestrian injury status, age |
| Accessible Pedestrian Signals (APS) | `de3m-c5p4` | treatment locations and install dates |
| Leading Pedestrian Interval (LPI) | `xc4v-ntf4` | control / signalized-intersection list |
| Barnes Dance | `8kuj-2n3u` | control |

Downloads are written to a frozen snapshot folder (`data_frozen/<date>/`) and reused on later
runs, so results stay stable as the live city datasets change.

## Method

1. **Clean the injury file.** Keep pedestrians recorded as injured or killed, join Person to
   Crashes on `collision_id`, drop duplicates, treat age 0 and ages outside 0–110 as missing,
   and drop records with missing or out-of-NYC coordinates. Flags: `night` (6 pm–6 am),
   `age_65plus`, `killed`.
2. **Check install dates.** Treatment is dated from the APS install date, so the dates are
   checked for batch-logged dates, January 1 placeholders, and implausible years.
3. **Build intersections.** APS points less than 100 ft apart are merged into one intersection
   with a KD-tree plus connected components; the intersection's install year is the year its
   first device appeared. Mid-block entries ("between", "150' West of") are excluded.
4. **Spatial join.** Each injury is attached to the nearest APS intersection within 100 ft.
5. **Panel.** One row per study intersection per year (2016–2023), including years with zero
   injuries. Install-year rows are dropped for treated intersections. `APS_active` turns on the
   year after installation. LPI and Barnes Dance are carried as time-varying controls where
   install dates exist.
6. **Never-treated group.** A second panel adds signalized (LPI) intersections with no APS
   within 100 ft in the current APS list, built with the same rules.
7. **EDA.** Install maps, installs per year, injury trends by group, an event-time
   pre-trends plot, formal pre-trend tests, APS/LPI overlap, descriptives, chi-square and ANOVA.
8. **Models.**
   - *Model 1:* `injuries ~ APS_active + LPI_active + intersection FE + year FE`, standard
     errors clustered by intersection; refit for the 65+ and nighttime outcomes.
   - *Model 2:* regularized logistic regression for `any_injury`, with nested five-fold
     `GroupKFold` cross-validation grouped by intersection.

## Results

The panel used for modeling has 24,836 intersection-years from 3,244 intersections.

| Outcome | APS estimate (injuries per intersection-year) | 95% CI | p |
|---|---|---|---|
| All pedestrian injuries | −0.050 | −0.100 to 0.001 | 0.056 |
| Age 65+ injuries | −0.011 | −0.028 to 0.005 | 0.189 |
| Nighttime injuries | −0.039 | −0.070 to −0.008 | 0.014 |

Model 2 (any injury): out-of-fold ROC-AUC 0.621, average precision 0.397 (positive rate 0.293),
Brier score 0.199 — better than chance, but limited discrimination.

All three estimates point toward fewer injuries after APS activation. Only the nighttime
estimate excludes zero, and it is one of several outcomes tested, so it is suggestive rather
than conclusive. APS and LPI overlap substantially at treated intersections, which is why
`LPI_active` is included as a control.

## Limitations

- Injury records do not identify whether a pedestrian was blind or had low vision, and the
  panel has no pedestrian-exposure measure, so counts do not measure individual risk or the
  benefit to the people APS are designed to serve.
- Missing coordinates are not evenly spread over time — 2016 is worse than later years — which
  may undercount early pre-installation injuries.
- The treated group is weighted toward the 2022 install cohort, which has only one
  post-installation year in the window.
- Crashes with no injury and unreported crashes are not in the data.
- DOT installs APS at intersections it has already prioritized, so treatment is not random.

## Repository contents

| File | Description |
|---|---|
| `FINALPROJECT.ipynb` | Full analysis notebook — data preparation, panel construction, EDA, and models |
| `person2_build_panel.py` | Standalone script for the treatment data, spatial join, and intersection-year panel |

### Running the notebook

Open `FINALPROJECT.ipynb` in
[Google Colab](https://colab.research.google.com/github/karunaav/Accessible-Pedestrian-Signals-and-Pedestrian-Safety-in-NYC/blob/main/FINALPROJECT.ipynb)
and run the cells in order. The data-snapshot cell downloads the source tables on first run.

### Running the panel script

```bash
pip install pandas numpy scipy requests pyproj matplotlib
python person2_build_panel.py              # download, then build
python person2_build_panel.py --offline    # reuse files already in data/raw/
```

Set `SOCRATA_APP_TOKEN` (free from NYC Open Data) to avoid API throttling. Key settings —
study years, treated and comparison install windows, the 100 ft match and merge radii, the
night window, and the mid-block rule — are collected in the `CONFIG` dictionary at the top of
the script.

Outputs land in `outputs/`:

| File | Description |
|---|---|
| `panel_intersection_year.csv` | The main intersection × year panel |
| `aps_intersection_panel_with_never.csv` | Panel with the never-treated group added |
| `aps_intersections.csv` | Merged APS intersections with group and install year |
| `never_intersections.csv` | Never-treated LPI intersections |
| `ped_injuries_matched.csv` | Injuries with their matched intersection and distance |
| `midblock_entries.csv` | Mid-block APS entries found and excluded |
| `installs_per_year.png` | APS intersections by year of first installation |
| `person2_checks.txt` | Full log of every check and decision from the run |

## Team

| Name | Role |
|---|---|
| Karuna Venkatesh | Data collection, cleaning, and preparation; install-date reliability check |
| Seerat Hameed | Treatment data, spatial join, intersection-year panel |
| Sabria Islam | Exploratory data analysis |
| Wenjin Liu | Modeling and evaluation |
| Ugne Morkute | Project concept and coordination, problem definition, interpretation, report lead |
