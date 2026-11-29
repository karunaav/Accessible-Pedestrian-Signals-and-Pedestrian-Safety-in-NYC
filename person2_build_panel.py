"""
Person 2 - Treatment data and the intersection-year panel
APS and Pedestrian Safety in NYC (final project)

What this script does, in order (matches the Person 2 task list):
  1. Downloads the APS, LPI, Barnes Dance, Person and Crashes datasets from
     NYC Open Data (or reads cached copies in data/raw/).
  2. Installs-per-year check on APS -> main design vs. fallback recommendation.
  3. Checks whether the LPI and Barnes Dance datasets have install dates.
  4. Counts mid-block APS entries ("between", "150' West of", ...).
  5. Merges APS points less than 100 ft apart into one intersection.
  6. Builds the pedestrian-injury file (injured or killed pedestrians, joined
     to Crashes on collision_id) - or uses Person 1's file if it exists.
  7. 100 ft nearest-intersection spatial join of injuries to APS intersections.
  8. Builds the intersection x year panel (2016-2023) and writes it to CSV.
  9. Never-treated group: signalized intersections (they have an LPI) with no
     APS within 100 ft, even today. Same 100 ft injury rule, same panel rows
     (group = "never", APS_active = 0), saved as a second panel.

Run:
    pip install pandas numpy scipy requests pyproj matplotlib
    python person2_build_panel.py              # downloads, then builds
    python person2_build_panel.py --offline    # reuse files in data/raw/

Optional: set SOCRATA_APP_TOKEN (free from NYC Open Data) to avoid throttling.

Outputs (in outputs/):
    panel_intersection_year.csv   the final panel (one row per intersection-year)
    aps_intersection_panel_with_never.csv   same panel + never-treated intersections
    never_intersections.csv       one row per never-treated (LPI-only) intersection
    midblock_entries.csv          every location the mid-block filter caught, to check by eye
    aps_intersections.csv         one row per merged APS intersection
    ped_injuries_matched.csv      every pedestrian injury with its matched intersection
    person2_checks.txt            all checks and counts to share with the group
    installs_per_year.png         figure for the design decision / Slide 3
"""

import argparse
import io
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------
# Settings - every documented decision lives here so the group can change it
# --------------------------------------------------------------------------
CONFIG = {
    "study_years": list(range(2016, 2024)),      # 2016-2023 panel
    "treated_install_years": list(range(2018, 2023)),  # 2018-2022
    "comparison_min_install_year": 2024,          # installed 2024 or later
    "match_radius_ft": 100,                       # injury -> intersection
    "merge_radius_ft": 100,                       # APS points -> one intersection
    "exclude_midblock": True,                     # group decision (see checks file)
    "night_start_hour": 18,                       # night = 6 pm ...
    "night_end_hour": 6,                          # ... to 6 am
    "older_age": 65,
    # Minimum sizes for the main design; below either -> fallback.
    "min_treated_intersections": 100,
    "min_comparison_intersections": 100,
    # Force a column if auto-detection picks the wrong one (None = auto)
    "aps_date_col": None,
    "lpi_date_col": None,
    "barnes_date_col": None,
}

DATASETS = {
    "aps": "de3m-c5p4",
    "lpi": "xc4v-ntf4",
    "barnes": "8kuj-2n3u",
    "person": "f55k-p6yu",
    "crashes": "h9gi-nx95",
}

RAW = os.path.join("data", "raw")
OUT = "outputs"
BASE = "https://data.cityofnewyork.us/resource/{id}.csv"

# NYC bounding box, to drop crashes with junk coordinates (e.g. 0,0)
NYC_LAT = (40.45, 40.95)
NYC_LON = (-74.30, -73.65)

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


# --------------------------------------------------------------------------
# 1. Download
# --------------------------------------------------------------------------
def socrata_csv(key, where=None, select=None, page=50000):
    """Page through a Socrata dataset and cache it as data/raw/<key>.csv."""
    import requests

    path = os.path.join(RAW, f"{key}.csv")
    url = BASE.format(id=DATASETS[key])
    headers = {}
    if os.environ.get("SOCRATA_APP_TOKEN"):
        headers["X-App-Token"] = os.environ["SOCRATA_APP_TOKEN"]
    frames, offset = [], 0
    while True:
        params = {"$limit": page, "$offset": offset, "$order": ":id"}
        if where:
            params["$where"] = where
        if select:
            params["$select"] = select
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, headers=headers, timeout=180)
                r.raise_for_status()
                break
            except Exception as e:  # network hiccup -> retry
                if attempt == 4:
                    raise
                print(f"  retry {attempt + 1} ({e})")
                time.sleep(5 * (attempt + 1))
        chunk = pd.read_csv(io.StringIO(r.text), dtype=str)
        frames.append(chunk)
        print(f"  {key}: {offset + len(chunk):,} rows")
        if len(chunk) < page:
            break
        offset += page
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(path, index=False)
    return df


def load(key, offline, **kw):
    path = os.path.join(RAW, f"{key}.csv")
    if offline or os.path.exists(path):
        if not os.path.exists(path):
            sys.exit(f"Missing {path}. Run once without --offline to download it.")
        print(f"Reading cached {path}")
        return pd.read_csv(path, dtype=str, low_memory=False)
    print(f"Downloading {key} ({DATASETS[key]}) ...")
    return socrata_csv(key, **kw)


# --------------------------------------------------------------------------
# Column auto-detection (the DOT tables use short shapefile-style names)
# --------------------------------------------------------------------------
def find_date_col(df, forced=None, label=""):
    """Pick the column that parses best as a date with plausible years."""
    if forced:
        return forced
    best, best_rate = None, 0.0
    for c in df.columns:
        lc = c.lower()
        if not ("date" in lc or "insta" in lc or "instl" in lc or "year" in lc):
            continue
        s = df[c].dropna().astype(str)
        if s.empty:
            continue
        if "year" in lc and s.str.fullmatch(r"\d{4}").mean() > 0.8:
            d = pd.to_datetime(s + "-07-01", errors="coerce")
        else:
            d = pd.to_datetime(s, errors="coerce", format="mixed")
        ok = d.dt.year.between(1990, 2035)
        rate = ok.sum() / len(df)
        if rate > best_rate:
            best, best_rate = c, rate
    if best is None or best_rate < 0.05:
        log(f"  {label}: no usable install-date column found")
        return None
    log(f"  {label}: install date column = '{best}' ({best_rate:.0%} of rows have a valid date)")
    return best


def parse_date(series):
    s = series.astype(str).str.strip()
    yr_only = s.str.fullmatch(r"\d{4}")
    out = pd.to_datetime(s.where(~yr_only, s + "-07-01"), errors="coerce", format="mixed")
    return out


def get_latlon(df, label=""):
    """Return (lat, lon) arrays from WKT points, lat/lon columns, or State Plane x/y."""
    cols = {c.lower(): c for c in df.columns}
    # WKT "POINT (lon lat)" in the_geom / location / point columns
    for c in df.columns:
        s = df[c].dropna().astype(str)
        if len(s) and s.str.upper().str.startswith(("POINT", "MULTIPOINT")).mean() > 0.5:
            nums = df[c].astype(str).str.extract(r"\(+\s*(-?\d+\.?\d*)\s+(-?\d+\.?\d*)")
            x, y = pd.to_numeric(nums[0], errors="coerce"), pd.to_numeric(nums[1], errors="coerce")
            log(f"  {label}: coordinates from WKT column '{c}'")
            if x.abs().median() > 1000:  # already State Plane feet
                return None, None, x.values, y.values
            return y.values, x.values, None, None
    lat_c = next((cols[k] for k in ["latitude", "lat", "point_y", "y_lat"] if k in cols), None)
    lon_c = next((cols[k] for k in ["longitude", "long", "lon", "lng", "point_x", "x_lon"] if k in cols), None)
    if lat_c and lon_c:
        log(f"  {label}: coordinates from '{lat_c}', '{lon_c}'")
        return (pd.to_numeric(df[lat_c], errors="coerce").values,
                pd.to_numeric(df[lon_c], errors="coerce").values, None, None)
    x_c = next((cols[k] for k in ["x", "x_coord", "xcoord", "x_coordinate"] if k in cols), None)
    y_c = next((cols[k] for k in ["y", "y_coord", "ycoord", "y_coordinate"] if k in cols), None)
    if x_c and y_c:
        log(f"  {label}: State Plane coordinates from '{x_c}', '{y_c}'")
        return None, None, pd.to_numeric(df[x_c], errors="coerce").values, pd.to_numeric(df[y_c], errors="coerce").values
    sys.exit(f"{label}: could not find coordinates. Columns: {list(df.columns)}")


def to_feet(lat, lon):
    """Project lon/lat to NY State Plane Long Island (EPSG:2263, US feet)."""
    try:
        from pyproj import Transformer
        t = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True)
        return t.transform(lon, lat)
    except ImportError:
        # Local flat-earth approximation; error < 0.5 ft at 100 ft over NYC.
        lat0 = np.deg2rad(40.7)
        ft_per_deg_lat = 364_000.0
        x = (np.asarray(lon) + 74.0) * ft_per_deg_lat * np.cos(lat0)
        y = (np.asarray(lat) - 40.7) * ft_per_deg_lat
        return x, y


def xy_feet(df, label):
    lat, lon, x, y = get_latlon(df, label)
    if x is None:
        x, y = to_feet(lat, lon)
    return np.asarray(x, float), np.asarray(y, float)


BORO = {
    "1": "Manhattan", "m": "Manhattan", "mn": "Manhattan", "manhattan": "Manhattan", "new york": "Manhattan",
    "2": "Bronx", "x": "Bronx", "bx": "Bronx", "bronx": "Bronx",
    "3": "Brooklyn", "k": "Brooklyn", "bk": "Brooklyn", "brooklyn": "Brooklyn",
    "4": "Queens", "q": "Queens", "qn": "Queens", "queens": "Queens",
    "5": "Staten Island", "r": "Staten Island", "si": "Staten Island", "staten island": "Staten Island",
}


def norm_boro(s):
    return s.astype(str).str.strip().str.lower().map(BORO)


MIDBLOCK_RE = re.compile(
    r"\bbetween\b|\bbtwn\b|\bb/w\b|\bbet\.?\s|mid[\s-]?block|"
    r"\d+\s*(?:'|ft|feet|ft\.)\s*(?:n|s|e|w|north|south|east|west)\b|"
    r"\b(?:north|south|east|west)\s+of\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(offline):
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    yrs = CONFIG["study_years"]
    y0, y1 = yrs[0], yrs[-1]

    # ---------------- APS ----------------
    log("=" * 70)
    log("STEP 1 - APS installs per year (main design vs. fallback)")
    log("=" * 70)
    aps = load("aps", offline)
    log(f"APS rows: {len(aps):,}   columns: {list(aps.columns)}")
    dcol = find_date_col(aps, CONFIG["aps_date_col"], "APS")
    if dcol is None:
        sys.exit("APS has no install date - set CONFIG['aps_date_col'] by hand.")
    aps["install_date"] = parse_date(aps[dcol])
    aps["install_year"] = aps["install_date"].dt.year.astype("Int64")
    log(f"APS rows with no valid install date: {aps['install_year'].isna().sum():,}")
    per_year = aps["install_year"].value_counts(dropna=False).sort_index()
    log("\nAPS records (devices/rows) installed per year:")
    log(per_year.to_string())

    # ---------------- mid-block ----------------
    log("\n" + "=" * 70)
    log("STEP 2 - Mid-block APS entries")
    log("=" * 70)
    text_cols = [c for c in aps.columns
                 if c not in (dcol, "install_date", "install_year")
                 and not pd.api.types.is_numeric_dtype(aps[c])
                 and not aps[c].astype(str).str.upper().str.startswith("POINT").any()]
    aps["_text"] = aps[text_cols].fillna("").astype(str).agg(" | ".join, axis=1)
    aps["midblock"] = aps["_text"].str.contains(MIDBLOCK_RE)
    loc_col = next((c for c in text_cols if any(k in c.lower() for k in
                    ("location", "intersect", "street", "stree", "address", "loc"))), None)
    aps["_loc"] = aps[loc_col].astype(str) if loc_col else aps["_text"]
    log(f"Mid-block entries: {aps['midblock'].sum():,} of {len(aps):,} "
        f"({aps['midblock'].mean():.1%})")
    aps["_mb_term"] = aps["_text"].str.extract(f"({MIDBLOCK_RE.pattern})", flags=re.IGNORECASE)[0]
    mb = (aps[aps["midblock"]]
          .groupby("_loc", dropna=False)
          .agg(records=("_loc", "size"), matched_on=("_mb_term", "first"))
          .reset_index().rename(columns={"_loc": "location"})
          .sort_values(["records", "location"], ascending=[False, True]))
    mb.to_csv(os.path.join(OUT, "midblock_entries.csv"), index=False)
    log(f"Location column used for street names: '{loc_col}'")
    log(f"Distinct mid-block locations: {len(mb):,} (full list in midblock_entries.csv)")
    if len(mb):
        log("Mid-block examples by street name - check none of these is a normal intersection:")
        log(f"   {'matched on':<14} {'APS records':>11}   location")
        for _, r in mb.head(30).iterrows():
            log(f"   {str(r['matched_on']).strip()[:14]:<14} {r['records']:>11}   {str(r['location'])[:90]}")
    log(f"Setting: exclude_midblock = {CONFIG['exclude_midblock']} "
        "(mid-block sites still 'absorb' nearby injuries in the join, see Step 5)")

    # ---------------- merge APS points < 100 ft ----------------
    log("\n" + "=" * 70)
    log("STEP 3 - Merge APS points < 100 ft apart into intersections")
    log("=" * 70)
    aps["x"], aps["y"] = xy_feet(aps, "APS")
    bad = aps["x"].isna() | aps["y"].isna()
    log(f"APS rows without coordinates (dropped): {bad.sum():,}")
    aps = aps.loc[~bad].reset_index(drop=True)
    tree = cKDTree(aps[["x", "y"]].values)
    pairs = tree.query_pairs(CONFIG["merge_radius_ft"], output_type="ndarray")
    n = len(aps)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    _, labels = connected_components(g, directed=False)
    aps["intersection_id"] = labels
    boro_col = next((c for c in aps.columns if "boro" in c.lower()), None)
    aps["borough"] = norm_boro(aps[boro_col]) if boro_col else np.nan

    agg = aps.groupby("intersection_id").agg(
        x=("x", "mean"), y=("y", "mean"),
        n_aps_records=("x", "size"),
        install_date=("install_date", "min"),        # first device = treatment start
        last_install_date=("install_date", "max"),
        midblock=("midblock", "all"),                # mid-block only if every point is
        borough=("borough", lambda s: s.mode().iat[0] if s.notna().any() else np.nan),
        location=("_loc", "first"),
        span_x=("x", lambda s: s.max() - s.min()),
        span_y=("y", lambda s: s.max() - s.min()),
    ).reset_index()
    agg["install_year"] = agg["install_date"].dt.year.astype("Int64")
    agg["span_ft"] = np.hypot(agg["span_x"], agg["span_y"])
    agg = agg.drop(columns=["span_x", "span_y"])
    log(f"{n:,} APS points -> {len(agg):,} intersections "
        f"({(agg['n_aps_records'] > 1).sum():,} built from 2+ points)")
    big = agg["span_ft"] > 300
    log(f"Merged clusters spanning > 300 ft (chaining along a corridor; review): {big.sum():,}")
    spread = (agg["last_install_date"] - agg["install_date"]).dt.days
    log(f"Intersections whose devices were installed > 1 year apart: {(spread > 365).sum():,} "
        "(install date = earliest device)")

    # treatment groups
    t_years = CONFIG["treated_install_years"]
    agg["group"] = np.select(
        [agg["install_year"].isin(t_years),
         agg["install_year"] >= CONFIG["comparison_min_install_year"]],
        ["treated", "comparison"], default="excluded")
    if CONFIG["exclude_midblock"]:
        agg.loc[agg["midblock"], "group"] = "excluded"
    log("\nIntersections by group:")
    log(agg["group"].value_counts().to_string())
    log("\nIntersections by install year (first device), non-mid-block:")
    ipy = agg.loc[~agg["midblock"], "install_year"].value_counts(dropna=False).sort_index()
    log(ipy.to_string())

    n_t = (agg["group"] == "treated").sum()
    n_c = (agg["group"] == "comparison").sum()
    use_main = n_t >= CONFIG["min_treated_intersections"] and n_c >= CONFIG["min_comparison_intersections"]
    log(f"\nTreated (2018-2022): {n_t:,}   Comparison (2024+): {n_c:,}")
    log("RECOMMENDATION: " + ("MAIN DESIGN (staggered panel)" if use_main else
        "FALLBACK (cross-sectional LPI with vs. without APS)"))
    log(f"  (rule: at least {CONFIG['min_treated_intersections']} treated and "
        f"{CONFIG['min_comparison_intersections']} comparison intersections)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = ipy.dropna()
        s.index = s.index.astype(int)
        s = s[s.index >= 2005]
        colors = ["#2f6db3" if y in t_years else "#d9822b" if y >= CONFIG["comparison_min_install_year"]
                  else "#b0b0b0" for y in s.index]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(s.index, s.values, color=colors)
        ax.set_title("APS intersections by year of first installation")
        ax.set_xlabel("Install year")
        ax.set_ylabel("Intersections")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#2f6db3", label="Treated (2018-2022)"),
                           Patch(color="#d9822b", label="Comparison (2024+)"),
                           Patch(color="#b0b0b0", label="Not in study")], frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "installs_per_year.png"), dpi=200)
        plt.close(fig)
    except ImportError:
        pass

    # ---------------- LPI and Barnes Dance ----------------
    log("\n" + "=" * 70)
    log("STEP 4 - LPI and Barnes Dance: install dates? matched to APS intersections")
    log("=" * 70)
    ix_tree = cKDTree(agg[["x", "y"]].values)
    kept = {}
    for key, cfgcol in [("lpi", "lpi_date_col"), ("barnes", "barnes_date_col")]:
        df = load(key, offline)
        log(f"{key.upper()} rows: {len(df):,}   columns: {list(df.columns)}")
        dc = find_date_col(df, CONFIG[cfgcol], key.upper())
        df["x"], df["y"] = xy_feet(df, key.upper())
        df = df.dropna(subset=["x", "y"])
        df["d"] = parse_date(df[dc]) if dc else pd.NaT
        dist, idx = ix_tree.query(df[["x", "y"]].values, distance_upper_bound=CONFIG["match_radius_ft"])
        hit = np.isfinite(dist)
        m = pd.DataFrame({"intersection_id": agg["intersection_id"].values[idx[hit]],
                          "d": df["d"].values[hit]})
        first = m.groupby("intersection_id")["d"].min()
        agg[key] = agg["intersection_id"].isin(first.index).astype(int)
        agg[f"{key}_install_year"] = agg["intersection_id"].map(first).dt.year.astype("Int64") if dc else pd.NA
        log(f"{key.upper()} sites within {CONFIG['match_radius_ft']} ft of an APS intersection: "
            f"{hit.sum():,} of {len(df):,}")
        study = agg["group"].isin(["treated", "comparison"])
        log(f"Study intersections with {key.upper()}: {agg.loc[study, key].sum():,} of {study.sum():,} "
            f"({agg.loc[study, key].mean():.1%})")
        if dc:
            log(f"{key.upper()} install dates available -> {key}_active can vary by year")
        else:
            log(f"{key.upper()} has no install dates -> time-invariant, absorbed by intersection fixed effects")
        CONFIG[f"_{key}_has_dates"] = dc is not None
        kept[key] = df

    # ---------------- pedestrian injuries ----------------
    log("\n" + "=" * 70)
    log("STEP 5 - Pedestrian injuries and the 100 ft spatial join")
    log("=" * 70)
    p1 = os.path.join("data", "ped_injuries_clean.csv")   # Person 1's file, if delivered
    if os.path.exists(p1):
        log(f"Using Person 1's file: {p1}")
        inj = pd.read_csv(p1, dtype=str)
    else:
        log("Person 1's file not found - building the injury file directly")
        where_date = f"crash_date between '{y0}-01-01T00:00:00' and '{y1}-12-31T23:59:59'"
        person = load("person", offline,
                      where=f"person_type='Pedestrian' AND person_injury in('Injured','Killed') AND {where_date}",
                      select="collision_id,crash_date,crash_time,person_type,person_injury,person_age,person_sex")
        crashes = load("crashes", offline,
                       where=f"(number_of_pedestrians_injured > 0 OR number_of_pedestrians_killed > 0) AND {where_date}",
                       select="collision_id,crash_date,crash_time,borough,latitude,longitude")
        person = person[person["person_type"].str.lower().eq("pedestrian")
                        & person["person_injury"].str.lower().isin(["injured", "killed"])]
        log(f"Injured/killed pedestrians (Person table): {len(person):,}")
        crashes = crashes.drop_duplicates("collision_id")
        inj = person.merge(crashes[["collision_id", "crash_time", "borough", "latitude", "longitude"]],
                           on="collision_id", how="left", suffixes=("_p", ""))
        no_crash = inj["latitude"].isna() & inj["longitude"].isna() & ~inj["collision_id"].isin(crashes["collision_id"])
        log(f"Pedestrians with no matching crash record: {no_crash.sum():,}")
        if "crash_time_p" in inj:
            inj["crash_time"] = inj["crash_time"].fillna(inj["crash_time_p"])

    inj["lat"] = pd.to_numeric(inj.get("latitude"), errors="coerce")
    inj["lon"] = pd.to_numeric(inj.get("longitude"), errors="coerce")
    valid = inj["lat"].between(*NYC_LAT) & inj["lon"].between(*NYC_LON)
    n_all = len(inj)
    log(f"Injuries missing or invalid coordinates (dropped): {(~valid).sum():,} of {n_all:,} "
        f"({(~valid).mean():.1%})  <- report in Limitations")
    inj = inj.loc[valid].copy()
    inj["date"] = pd.to_datetime(inj["crash_date"], errors="coerce")
    inj["year"] = inj["date"].dt.year
    inj = inj[inj["year"].between(y0, y1)]
    hour = pd.to_numeric(inj["crash_time"].astype(str).str.split(":").str[0], errors="coerce")
    if "night" not in inj:
        inj["night"] = ((hour >= CONFIG["night_start_hour"]) | (hour < CONFIG["night_end_hour"])).astype(int)
    age = pd.to_numeric(inj["person_age"], errors="coerce")
    age = age.where(age.between(0, 110))
    inj["age_known"] = age.notna().astype(int)
    inj["older"] = (age >= CONFIG["older_age"]).astype(int)
    inj["killed"] = inj["person_injury"].str.lower().eq("killed").astype(int)
    log(f"Pedestrian age missing/invalid: {(1 - inj['age_known'].mean()):.1%} (counted as not 65+)")

    # Nearest APS location (ALL merged sites, any install year or mid-block) within 100 ft.
    inj["x"], inj["y"] = to_feet(inj["lat"].values, inj["lon"].values)
    dist, idx = ix_tree.query(inj[["x", "y"]].values, distance_upper_bound=CONFIG["match_radius_ft"])
    hit = np.isfinite(dist)
    inj["intersection_id"] = np.where(hit, agg["intersection_id"].values[np.minimum(idx, len(agg) - 1)], -1)
    inj["dist_ft"] = np.where(hit, dist, np.nan)
    inj = inj.merge(agg[["intersection_id", "group"]], on="intersection_id", how="left")
    log(f"Injuries within {CONFIG['match_radius_ft']} ft of any APS site: {hit.sum():,} ({hit.mean():.1%})")
    log("Matched injuries by intersection group:")
    log(inj.loc[hit, "group"].value_counts().to_string())
    d = inj.loc[hit, "dist_ft"]
    log(f"Distance from injury to matched intersection: median {d.median():.0f} ft, "
        f"{(d <= 10).mean():.0%} within 10 ft, {(d > 50).mean():.0%} more than 50 ft")
    log("  Note: a median of only a few feet (3 ft in our full run) is expected: NYPD places crash "
        "coordinates at the intersection's center point, so they sit almost on top of the APS location.")

    # ---------------- panel ----------------
    log("\n" + "=" * 70)
    log("STEP 6 - Intersection x year panel")
    log("=" * 70)
    study = agg[agg["group"].isin(["treated", "comparison"])].copy()
    panel = pd.MultiIndex.from_product([study["intersection_id"], yrs],
                                       names=["intersection_id", "year"]).to_frame(index=False)
    counts = (inj[inj["intersection_id"].isin(study["intersection_id"])]
              .groupby(["intersection_id", "year"])
              .agg(injuries=("year", "size"), injuries_65plus=("older", "sum"),
                   injuries_night=("night", "sum"), killed=("killed", "sum"))
              .reset_index())
    panel = panel.merge(counts, on=["intersection_id", "year"], how="left")
    for c in ["injuries", "injuries_65plus", "injuries_night", "killed"]:
        panel[c] = panel[c].fillna(0).astype(int)
    cols = ["intersection_id", "group", "install_year", "borough", "lpi", "lpi_install_year",
            "barnes", "barnes_install_year", "n_aps_records", "location", "x", "y"]
    panel = panel.merge(study[cols], on="intersection_id", how="left")
    panel["treated"] = (panel["group"] == "treated").astype(int)
    panel["APS_active"] = ((panel["treated"] == 1) & (panel["year"] > panel["install_year"])).astype(int)
    panel["install_year_row"] = ((panel["treated"] == 1) & (panel["year"] == panel["install_year"])).astype(int)
    panel["any_injury"] = (panel["injuries"] > 0).astype(int)
    for key in ["lpi", "barnes"]:
        if CONFIG[f"_{key}_has_dates"]:
            panel[f"{key.upper()}_active"] = ((panel[key] == 1)
                                              & (panel["year"] > panel[f"{key}_install_year"])).astype(int)
        else:
            panel[f"{key.upper()}_active"] = panel[key]
    n_before = len(panel)
    panel = panel[panel["install_year_row"] == 0].drop(columns="install_year_row")
    log(f"Dropped install-year rows for treated intersections: {n_before - len(panel):,}")
    panel["event_time"] = (panel["year"] - panel["install_year"]).where(panel["treated"] == 1).astype("Int64")

    order = ["intersection_id", "year", "group", "treated", "install_year", "event_time", "APS_active",
             "injuries", "injuries_65plus", "injuries_night", "killed", "any_injury",
             "borough", "lpi", "LPI_active", "lpi_install_year", "barnes", "BARNES_active",
             "barnes_install_year", "n_aps_records", "location", "x", "y"]
    panel = panel[order].sort_values(["intersection_id", "year"])
    panel.to_csv(os.path.join(OUT, "panel_intersection_year.csv"), index=False)
    agg.to_csv(os.path.join(OUT, "aps_intersections.csv"), index=False)

    log(f"Panel rows: {len(panel):,}  intersections: {panel['intersection_id'].nunique():,}  "
        f"years: {y0}-{y1}")
    log(f"Rows with APS_active = 1: {panel['APS_active'].sum():,}")
    log(f"Intersection-years with zero injuries: {(panel['injuries'] == 0).mean():.1%}")
    log("\nMean injuries per intersection-year, by group and year:")
    log(panel.pivot_table(index="year", columns="group", values="injuries", aggfunc="mean").round(3).to_string())
    log("\nTotals:")
    log(panel[["injuries", "injuries_65plus", "injuries_night", "killed"]].sum().to_string())

    # ---------------- Step 9: never-treated group ----------------
    log("\n" + "=" * 70)
    log("STEP 9 - Never-treated group: LPI intersections with no APS within 100 ft (as of today)")
    log("=" * 70)
    lpi = kept["lpi"].reset_index(drop=True)
    r = CONFIG["match_radius_ft"]
    # 9a. merge LPI points < 100 ft apart into one intersection (same rule as APS)
    pairs = cKDTree(lpi[["x", "y"]].values).query_pairs(CONFIG["merge_radius_ft"], output_type="ndarray")
    m = len(lpi)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m)) if len(pairs) else coo_matrix((m, m))
    _, lpi["site"] = connected_components(g, directed=False)
    # 9b. drop every LPI site with ANY APS point within 100 ft - all APS records, whatever
    #     their install year (including 2024-2026) or a missing date
    d_aps, _ = tree.query(lpi[["x", "y"]].values, distance_upper_bound=r)
    lpi["near_aps"] = np.isfinite(d_aps)
    lpi_loc = next((c for c in lpi.columns if any(k in c.lower() for k in
                    ("location", "intersect", "street", "stree", "address"))), None)
    lpi_boro = next((c for c in lpi.columns if "boro" in c.lower()), None)
    lpi["_loc"] = lpi[lpi_loc].astype(str) if lpi_loc else ""
    lpi["_boro"] = norm_boro(lpi[lpi_boro]) if lpi_boro else np.nan
    sites = lpi.groupby("site").agg(
        x=("x", "mean"), y=("y", "mean"), near_aps=("near_aps", "any"),
        lpi_install_date=("d", "min"), location=("_loc", "first"),
        borough=("_boro", lambda s: s.mode().iat[0] if s.notna().any() else np.nan),
    ).reset_index()
    log(f"{len(lpi):,} LPI points -> {len(sites):,} LPI intersections")
    log(f"LPI intersections with an APS within {r} ft (dropped): {sites['near_aps'].sum():,}")
    never = sites[~sites["near_aps"]].copy().reset_index(drop=True)
    never["intersection_id"] = int(agg["intersection_id"].max()) + 1 + np.arange(len(never))
    never["group"] = "never"
    never["lpi"] = 1
    never["lpi_install_year"] = pd.to_datetime(never["lpi_install_date"]).dt.year.astype("Int64")
    log(f"Never-treated intersections: {len(never):,}")
    if len(never):
        log("By borough:")
        log(never["borough"].value_counts(dropna=False).to_string())
        # Barnes Dance at never-treated sites
        bd = kept["barnes"]
        nv_tree = cKDTree(never[["x", "y"]].values)
        dist_b, idx_b = nv_tree.query(bd[["x", "y"]].values, distance_upper_bound=r)
        hb = np.isfinite(dist_b)
        first_b = (pd.DataFrame({"intersection_id": never["intersection_id"].values[idx_b[hb]],
                                 "d": bd["d"].values[hb]}).groupby("intersection_id")["d"].min())
        never["barnes"] = never["intersection_id"].isin(first_b.index).astype(int)
        never["barnes_install_year"] = (never["intersection_id"].map(first_b).dt.year.astype("Int64")
                                        if CONFIG["_barnes_has_dates"] else pd.NA)
        # 9c. injuries: same 100 ft nearest rule. Injuries already within 100 ft of an APS
        #     location keep that match, so the APS rows are identical in both panels.
        inj["intersection_id"] = inj["intersection_id"].astype("int64")
        inj["dist_ft"] = inj["dist_ft"].astype(float)
        inj["group"] = inj["group"].astype(object)
        free = inj["intersection_id"] == -1
        dist_n, idx_n = nv_tree.query(inj.loc[free, ["x", "y"]].values, distance_upper_bound=r)
        hn = np.isfinite(dist_n)
        rows = inj.index[free][hn]
        inj.loc[rows, "intersection_id"] = never["intersection_id"].values[idx_n[hn]]
        inj.loc[rows, "dist_ft"] = dist_n[hn]
        inj.loc[rows, "group"] = "never"
        log(f"Injuries matched to never-treated intersections: {hn.sum():,}")
        if hn.sum():
            log(f"  median distance {np.median(dist_n[hn]):.0f} ft")
    else:
        for c in ["barnes", "barnes_install_year"]:
            never[c] = pd.Series(dtype="Int64")

    # 9d. intersection-years, built the same way
    npanel = pd.MultiIndex.from_product([never["intersection_id"], yrs],
                                        names=["intersection_id", "year"]).to_frame(index=False)
    ncounts = (inj[inj["group"] == "never"]
               .groupby(["intersection_id", "year"])
               .agg(injuries=("year", "size"), injuries_65plus=("older", "sum"),
                    injuries_night=("night", "sum"), killed=("killed", "sum"))
               .reset_index())
    npanel = npanel.merge(ncounts, on=["intersection_id", "year"], how="left")
    for c in ["injuries", "injuries_65plus", "injuries_night", "killed"]:
        npanel[c] = npanel[c].fillna(0).astype(int)
    npanel = npanel.merge(never[["intersection_id", "group", "borough", "lpi", "lpi_install_year",
                                 "barnes", "barnes_install_year", "location", "x", "y"]],
                          on="intersection_id", how="left")
    npanel["treated"] = 0
    npanel["APS_active"] = 0
    npanel["install_year"] = pd.NA
    npanel["event_time"] = pd.NA
    npanel["n_aps_records"] = 0
    npanel["any_injury"] = (npanel["injuries"] > 0).astype(int)
    for key in ["lpi", "barnes"]:
        if CONFIG[f"_{key}_has_dates"]:
            npanel[f"{key.upper()}_active"] = ((npanel[key] == 1)
                                               & (npanel["year"] > npanel[f"{key}_install_year"])).astype(int)
        else:
            npanel[f"{key.upper()}_active"] = npanel[key]
    both = pd.concat([panel, npanel[order]], ignore_index=True)
    for c in ["install_year", "event_time", "lpi_install_year", "barnes_install_year"]:
        both[c] = both[c].astype("Int64")
    both = both.sort_values(["intersection_id", "year"])
    both.to_csv(os.path.join(OUT, "aps_intersection_panel_with_never.csv"), index=False)
    never.drop(columns=["near_aps"]).to_csv(os.path.join(OUT, "never_intersections.csv"), index=False)
    log(f"Second panel rows: {len(both):,} ({len(npanel):,} never-treated rows added)")
    log("Mean injuries per intersection-year, by group and year (with never-treated):")
    log(both.pivot_table(index="year", columns="group", values="injuries", aggfunc="mean").round(3).to_string())

    keep = ["collision_id", "date", "year", "crash_time", "night", "person_age", "older", "killed",
            "lat", "lon", "intersection_id", "dist_ft", "group"]
    inj[[c for c in keep if c in inj]].to_csv(os.path.join(OUT, "ped_injuries_matched.csv"), index=False)

    with open(os.path.join(OUT, "person2_checks.txt"), "w") as f:
        f.write("\n".join(LOG))
    print(f"\nDone. Outputs written to {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use files already in data/raw/")
    main(ap.parse_args().offline)
