"""
Workplace parking pricing and commuting mode: reproducible code
================================================================

Inputs (same folder as this file):
    parking_data.csv      supplied survey data
    transit_access.csv    commune-level transit-access measure (Part A, built from Google Maps timetable data)

Running the file top to bottom recreates every table (A1, B1-B3, C1-C3, S1, D1-D4, E1-E4) and Figure D1.
Tables and figures are saved as PNG files in the working directory; the cleaned data are saved as parking_data_clean.csv.

Packages: numpy, pandas, matplotlib, scipy, statsmodels.
Set SHOW_FIGURES = True to also open each table/figure window while running.

Contents
    Part 0  Data cleaning
    Part A  Transit accessibility (Data Generation, Table A1)
    Part B  Extensive margin: mode choice (Tables B1-B3)
    Part C  Intensive margin and decomposition (Tables C1-C3, S1)
    Part D  2026 tariff scenarios (Tables D1-D4, Figure D1)
    Part E  Distribution and incidence (Tables E1-E4)

Markdown text of the original notebooks is kept as comments. Each "# %%" line starts a cell, so the file also
runs cell by cell in VS Code / Spyder / Jupytext.
"""

# %%
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.iolib.summary2 import summary_col

SHOW_FIGURES = False
if not SHOW_FIGURES:
    matplotlib.use("Agg")          # no pop-up windows when the file is run as a script


def show():
    """Show the current figure (or close it when running without windows)."""
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close("all")



# %% [markdown]
# ======================================================================================
# PART 0: DATA CLEANING (parking_data.csv -> parking_data_clean.csv)
# ======================================================================================
# 1. Commune names: strip, collapse spaces, lower-case then title-case, so that spelling variants such as
#    "LAUSANNE" / "Lausanne" collapse (62 raw spellings -> 41). Two variants still differ in hyphens or accents
#    ("Chavannes Pres Renens", "Chavannes-Pres-Renens" and "Le Mont Sur Lausanne") and are mapped by hand,
#    which leaves 39 communes.
# 2. Income: missing income (110 rows) is filled within the employee (previous year, then next year). The imputed
#    rows are flagged in income_imputed. 8 rows (4 employees) have no income in either year and stay missing; they
#    drop out of the regressions that use income (the other variables are complete).

# %%
df = pd.read_csv("parking_data.csv")
print(df.shape)
print("\nMissing values per column:")
print(df.isna().sum())
print("\nNumber of distinct commune spellings before cleaning:", df["home_commune"].nunique())

df["home_commune"] = (
    df["home_commune"]
    .astype("string")                        # keeps NaN as <NA> instead of the string "nan"
    .str.strip()                             # remove leading/trailing spaces
    .str.replace(r"\s+", " ", regex=True)    # collapse multiple spaces
    .str.lower()                             # consistent lowercase
    .str.title()
)
print("after lower/title case:", df["home_commune"].nunique())
df["home_commune"] = df["home_commune"].replace({
    "Chavannes Pres Renens": "Chavannes-Près-Renens",
    "Chavannes-Pres-Renens": "Chavannes-Près-Renens",
    "Le Mont Sur Lausanne": "Le Mont-Sur-Lausanne",
}).astype(str)
print("after mapping the three remaining variants:", df["home_commune"].nunique())

# Make sure income is numeric (non-numeric junk becomes NaN)
df["gross_income_chf"] = pd.to_numeric(df["gross_income_chf"], errors="coerce")

# Sort so "previous" and "next" year are really adjacent rows per employee
df = df.sort_values(["employee_id", "year"]).reset_index(drop=True)

missing_before = df["gross_income_chf"].isna().sum()
df["income_imputed"] = df["gross_income_chf"].isna()        # keep track of imputed values (robustness checks)

# Fill within each employee: first from previous year, then from next year
df["gross_income_chf"] = (df.groupby("employee_id")["gross_income_chf"]
                            .transform(lambda s: s.ffill().bfill()))

missing_after = df["gross_income_chf"].isna().sum()
print("income missing before:", missing_before, "| after:", missing_after, "| filled:", missing_before - missing_after)
# Employees whose income is missing in both years cannot be filled this way
print(df.loc[df["gross_income_chf"].isna(), ["employee_id", "year"]])

df.to_csv("parking_data_clean.csv", index=False)




# ======================================================================================
# PART A: TRANSIT ACCESSIBILITY
# ======================================================================================

# %% [markdown]
# Coding rule. For each commune we combine three indicators: the ratio of public-transport to car travel time
# (arrival at 08:00), the number of departures between 06:00 and 09:00, and the first feasible arrival time.
# Each indicator is standardised (z-score), the ratio and the arrival time are sign-reversed so that higher values
# mean better access, and the score is the mean of the three z-scores (equal weights). Communes are split into
# terciles (Low, Medium, High); a missing indicator is coded at the worst observed value.
#
# Here is our data collecting process:
# 1. Open google Maps
# 2. select arrival destination as EPFL for people who work in Lausanne and Epfl-valais for the people who work in Sion and departure destination as the commune
# 3. for each journey set the arrival time to 8 to collect the public and car transport time
# 4. scroll and find out how many departure times are possible (count)
# 5. set departure time at 6 and find out what the earliest arrival time is

# %% [markdown]
# A.1 TRANSIT-ACCESS DATA GENERATION (DISABLED BY DEFAULT)
# The commune-level data in transit_access.csv were collected with this code (Google Maps Platform Routes and
# Geocoding APIs, stop locations from transport.opendata.ch). The queries were run once and the results are
# stored in transit_access.csv, so the code is switched off here: re-running it needs a Google Maps API key
# (saved alone in api_key.txt) and would send several thousand paid requests. Do not submit api_key.txt.
# To re-create transit_access.csv from scratch, set RUN_TRANSIT_QUERIES = True in the next cell.
# Everything below (cells that start with 'if RUN_TRANSIT_QUERIES:') is skipped otherwise.

# %%
RUN_TRANSIT_QUERIES = False   # True = re-query Google Maps (needs api_key.txt and billing); False = use transit_access.csv as is

# %% [markdown]
# # Part A: Transit accessibility per commune
#
# Builds `transit_access.csv`: one row per (commune, site) pair in the survey data.
#
# * **Origin:** the commune's main public-transport stop (railway station if it has one, otherwise the central bus stop), taken from the official timetable stop database (transport.opendata.ch). Fallback: geocoded postcode centroid, flagged in `origin_type`.
# * **Travel times and timetables:** Google Maps Platform (Routes API, transit and driving).
#
# **Setup:** enable *Geocoding API* and *Routes API* in Google Cloud, create an API key, and save it alone in a text file named `api_key.txt` next to this notebook. Do not submit that file.
#
# **Run first with `LIMIT = 3`**, check the output, then set `LIMIT = None`.

# %%
if RUN_TRANSIT_QUERIES:
    import os, json, time, hashlib, getpass
    from datetime import datetime, date, timedelta
    from zoneinfo import ZoneInfo
    from pathlib import Path

    import requests
    import unicodedata, re

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Configuration ----------------

    DATA_PATH = "parking_data_clean.csv"
    TZ = ZoneInfo("Europe/Zurich")

    # A normal weekday, outside school holidays, BEFORE the 13 Dec 2026 timetable change.
    # Check the Vaud and Valais school calendars before fixing it.
    QUERY_DATE = date(2026, 11, 19)

    # Replace with the real employer addresses if you know them.
    DESTINATIONS = {
        "Lausanne": "Bâtiment CE – 3.316, Station 1, CH-1015 Lausanne, Switzerland",
        "Sion": "Route des Ronquos 86, 1950 Sion, Switzerland",
    }

    # Key is read from api_key.txt (one line, no quotes). Keep that file out of anything you submit.
    API_KEY = Path("api_key.txt").read_text().strip()

    STEP_MIN = 10          # spacing of departure queries between 06:00 and 09:00
    LIMIT = None              # number of (commune, site) pairs to run; None = all
    CACHE_DIR = Path("api_cache")
    CACHE_DIR.mkdir(exist_ok=True)

    ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
    GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
    FIELD_MASK = "routes.duration,routes.distanceMeters,routes.legs.steps.travelMode,routes.legs.steps.transitDetails"

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Helpers: time, caching, API calls ----------------
    def at(hhmm):
        h, m = map(int, hhmm.split(":"))
        return datetime(QUERY_DATE.year, QUERY_DATE.month, QUERY_DATE.day, h, m, tzinfo=TZ)

    def _key(*parts):
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def _cached(key, fetch):
        f = CACHE_DIR / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        out = fetch()
        f.write_text(json.dumps(out))
        time.sleep(0.05)   # be gentle with the API
        return out

    def compute_route(origin, dest, mode, when=None, kind="departure"):
        """origin/dest = (lat, lng). kind = 'departure' or 'arrival' (arrival only valid for TRANSIT)."""
        def ll(p):
            return {"location": {"latLng": {"latitude": p[0], "longitude": p[1]}}}
        payload = {"origin": ll(origin), "destination": ll(dest), "travelMode": mode,
                   "languageCode": "en", "units": "METRIC"}
        if mode == "DRIVE":
            payload["routingPreference"] = "TRAFFIC_AWARE"
        if when is not None:
            payload[f"{kind}Time"] = when.isoformat()
        def fetch():
            r = requests.post(ROUTES_URL, json=payload,
                              headers={"X-Goog-Api-Key": API_KEY, "X-Goog-FieldMask": FIELD_MASK})
            if r.status_code != 200:
                raise RuntimeError(f"Routes API {r.status_code}: {r.text[:300]}")
            return r.json()
        j = _cached(_key("route", payload), fetch)
        routes = j.get("routes") or []
        return routes[0] if routes else None

    def minutes(route):
        return int(route["duration"].rstrip("s")) / 60 if route else np.nan

    def transit_steps(route):
        if not route:
            return []
        steps = [s for leg in route.get("legs", []) for s in leg.get("steps", [])]
        return [s["transitDetails"] for s in steps if "transitDetails" in s]

    def ts(s):
        return pd.Timestamp(s).tz_convert(TZ)

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- The three indicators for one (origin, destination) ----------------
    def indicators(origin, dest):
        out = {}

        # 1) car time arriving ~08:00. DRIVE has no arrivalTime, so do two passes.
        first = compute_route(origin, dest, "DRIVE", at("07:30"))
        d1 = minutes(first)
        if not np.isnan(d1):
            dep = (at("08:00") - timedelta(minutes=d1)).replace(second=0, microsecond=0)
            second = compute_route(origin, dest, "DRIVE", dep)
            out["car_min"] = minutes(second)
            out["car_km"] = second["distanceMeters"] / 1000
        else:
            out["car_min"], out["car_km"] = np.nan, np.nan

        # 1b) transit time arriving by 08:00
        tr = compute_route(origin, dest, "TRANSIT", at("08:00"), kind="arrival")
        st = transit_steps(tr)
        if not st:
            tr = None
        else:
            arr = ts(st[-1]["stopDetails"]["arrivalTime"])
            if arr.date() != QUERY_DATE or arr > at("08:00"):
                tr = None
        out["transit_min_0800"] = minutes(tr)
        out["transit_ratio"] = out["transit_min_0800"] / out["car_min"]

        # 2) distinct transit departures (first boarding) between 06:00 and 09:00
        start, end = at("06:00"), at("09:00")
        seen, t = set(), start
        while t <= end:
            r = compute_route(origin, dest, "TRANSIT", t, kind="departure")
            steps = transit_steps(r)
            if steps:
                d = steps[0]
                dep_ts = ts(d["stopDetails"]["departureTime"])
                line = d.get("transitLine", {}).get("nameShort") or d.get("transitLine", {}).get("name", "?")
                if start <= dep_ts <= end:
                    seen.add((dep_ts.isoformat(), line))
            t += pd.Timedelta(minutes=STEP_MIN)
        out["departures_0600_0900"] = len(seen)

         # 3) first feasible transit arrival: scan from 04:00 until an itinerary with a transit leg appears
        out["first_arrival_time"], out["first_arrival_hours"] = None, np.nan
        t = at("04:00")
        while t <= at("09:00"):
            steps = transit_steps(compute_route(origin, dest, "TRANSIT", t, kind="departure"))
            if steps:
                arr = ts(steps[-1]["stopDetails"]["arrivalTime"])
                if arr.date() == QUERY_DATE:
                    out["first_arrival_time"] = arr.strftime("%H:%M")
                    out["first_arrival_hours"] = arr.hour + arr.minute / 60
                    break
            t += pd.Timedelta(minutes=15)
        return out

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Unique (commune, site) pairs from the survey data ----------------
    df = pd.read_csv(DATA_PATH)

    pairs = (df.groupby(["home_commune", "site"])
               .agg(postcode=("home_postcode", lambda s: s.mode().iloc[0]),
                    n_postcodes=("home_postcode", "nunique"),
                    n_employees=("employee_id", "nunique"),
                    survey_median_km=("distance_km", "median"))
               .reset_index())
    print(len(pairs), "commune-site pairs;", df["home_commune"].nunique(), "communes")
    print(pairs.head())

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Geocoding (used for destinations and the centroid fallback) ----------------
    def geocode_info(address):
        address = " ".join(address.split())
        f = CACHE_DIR / f"{_key('geocode', address)}.json"
        if f.exists():
            j = json.loads(f.read_text())
        else:
            r = requests.get(GEOCODE_URL, params={"address": address, "region": "ch",
                             "components": "country:CH", "key": API_KEY})
            r.raise_for_status()
            j = r.json()
            if j.get("status") == "OK":              # only cache successes
                f.write_text(json.dumps(j))
        if j.get("status") != "OK":
            raise ValueError(f"Geocoding failed for {address!r}: {j.get('status')} - {j.get('error_message')}")
        res = j["results"][0]
        loc = res["geometry"]["location"]
        return loc["lat"], loc["lng"], res.get("formatted_address", ""), res.get("types", [])

    def geocode(address):
        return geocode_info(address)[:2]

    # ---------------- Origins: official public-transport stops (transport.opendata.ch) ----------------
    LOC_URL = "https://transport.opendata.ch/v1/locations"

    def _n(s):
        s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
        return re.sub(r"[\s\-']+", " ", s).strip().lower()

    def stop_candidates(commune):
        f = CACHE_DIR / f"{_key('opendata_loc', commune)}.json"
        if f.exists():
            return json.loads(f.read_text())
        r = requests.get(LOC_URL, params={"query": commune, "type": "station"}, timeout=30)
        r.raise_for_status()
        st = r.json().get("stations", [])
        f.write_text(json.dumps(st)); time.sleep(0.2)
        return st

    PREFER = ("centre", "village", "poste", "gare", "eglise", "commune")

    ORIGIN_OVERRIDE = {
        "Nendaz":  (46.183166, 7.29461),   # fill in: Haute-Nendaz centre or main stop
        "Savieze": (46.2453, 7.3456),   # fill in: Savièse village centre or main stop
        "Sion":    (46.232544, 7.35124),   # fill in: a stop in a residential area a few km from the site
    }
    ORIGIN_OVERRIDE = {k: v for k, v in ORIGIN_OVERRIDE.items() if v[0] is not None}

    def pick_origin(commune, postcode):
        if commune in ORIGIN_OVERRIDE:
            return ORIGIN_OVERRIDE[commune], "manual", "manual (Google Maps)"
        cn = _n(commune)
        cands = []
        for s in stop_candidates(commune):
            c = s.get("coordinate") or {}
            if c.get("x") is None or c.get("y") is None:
                continue
            nm = _n(s["name"])
            if nm == cn:
                cands.append((0, s, "rail_station"))            # bare commune name = main station
            elif nm.startswith(cn + ","):
                rank = 1 if any(w in nm for w in PREFER) else 2
                cands.append((rank, s, "bus_stop"))
        if cands:
            _, s, typ = sorted(cands, key=lambda t: t[0])[0]
            return (s["coordinate"]["x"], s["coordinate"]["y"]), typ, s["name"]
        return geocode(f"{postcode} {commune}, Switzerland"), "centroid", ""

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Geocode destinations and pick origins ----------------
    dest_xy = {site: geocode(addr) for site, addr in DESTINATIONS.items()}
    print(dest_xy)

    todo = pairs if LIMIT is None else pairs.head(LIMIT)
    origins, origin_meta = {}, {}
    for _, p in todo.iterrows():
        key = (p.home_commune, p.postcode)
        if key not in origins:
            origins[key], typ, name = pick_origin(p.home_commune, p.postcode)
            origin_meta[key] = {"origin_type": typ, "origin_stop": name}

    # CHECK THIS TABLE: each stop name should match its commune; count how many fell back to 'centroid'
    print(pd.DataFrame(origin_meta).T)

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Run the queries (cached on disk, safe to re-run) ----------------
    rows = []
    for i, p in todo.iterrows():
        key = (p.home_commune, p.postcode)
        o = origins[key]
        rec = p.to_dict()
        rec.update(origin_meta[key])
        rec.update({"origin_lat": o[0], "origin_lng": o[1],
                    "destination_address": DESTINATIONS[p.site]})
        try:
            rec.update(indicators(o, dest_xy[p.site]))
            rec["error"] = ""
        except Exception as e:
            rec["error"] = str(e)[:200]
        rows.append(rec)
        print(f"{p.home_commune} -> {p.site} [{rec['origin_type']}]: ratio={rec.get('transit_ratio')}, "
              f"departures={rec.get('departures_0600_0900')}, first_arrival={rec.get('first_arrival_time')} {rec['error']}")

    res = pd.DataFrame(rows)
    print(res.head())

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Composite score and ordered categories ----------------
    r = res.copy()
    r["no_transit_route"] = r["transit_min_0800"].isna()

    # Missing indicators are coded at the worst observed value, so communes without
    # a feasible route end up in the lowest category.
    r["transit_ratio_f"] = r["transit_ratio"].fillna(r["transit_ratio"].max())
    r["first_arrival_f"] = r["first_arrival_hours"].fillna(r["first_arrival_hours"].max())
    r["departures_f"] = r["departures_0600_0900"].fillna(0)

    def z(s):
        return (s - s.mean()) / s.std(ddof=0)

    # Higher = better access, so flip the sign of the ratio and of the arrival time.
    r["z_ratio"] = -z(r["transit_ratio_f"])
    r["z_departures"] = z(r["departures_f"])
    r["z_first_arrival"] = -z(r["first_arrival_f"])
    r["transit_score"] = r[["z_ratio", "z_departures", "z_first_arrival"]].mean(axis=1)

    # Terciles at (commune, site) level; rank first so ties cannot break qcut.
    r["transit_group"] = pd.qcut(r["transit_score"].rank(method="first"), 3,
                                 labels=["Low", "Medium", "High"])

    # Coding notes
    r["notes"] = ""
    def add_note(mask, text):
        r.loc[mask, "notes"] = r.loc[mask, "notes"] + text + "; "
    add_note(r["no_transit_route"], "No usable 08:00 transit route: ratio coded at worst value")
    add_note(r["departures_0600_0900"].fillna(0) == 0, "No departures found 06:00-09:00")
    add_note(r["first_arrival_hours"].isna(), "No early arrival found: coded at worst value")
    add_note(r["origin_type"] == "centroid", "Origin = postcode centroid (no stop found)")
    add_note(r["n_postcodes"] > 1, "Commune spans several postcodes (modal one used)")

    r["source"] = "Google Maps Platform (Routes API, Geocoding API); stop locations from transport.opendata.ch"
    r["query_date"] = QUERY_DATE.isoformat()
    print(r.sort_values("transit_score", ascending=False).head(10))

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Validation ----------------
    print("Corr(Google driving km, survey median distance_km):",
          r[["car_km", "survey_median_km"]].corr().iloc[0, 1].round(3))
    r["km_ratio"] = r["car_km"] / r["survey_median_km"]
    print("Pairs with Google/survey distance ratio outside [0.7, 1.4] (check geocoding):")
    print(r.loc[(r["km_ratio"] < 0.7) | (r["km_ratio"] > 1.4),
                ["home_commune", "site", "car_km", "survey_median_km"]])
    print(r.groupby("transit_group", observed=True)[["transit_ratio", "departures_0600_0900", "first_arrival_hours"]].mean())
    print(r["origin_type"].value_counts())

# %%
if RUN_TRANSIT_QUERIES:
    # ---------------- Export ----------------
    cols = ["home_commune", "site", "postcode", "n_employees", "origin_type", "origin_stop",
            "origin_lat", "origin_lng", "destination_address", "car_min", "car_km",
            "transit_min_0800", "transit_ratio", "departures_0600_0900",
            "first_arrival_time", "first_arrival_hours",
            "transit_score", "transit_group", "no_transit_route",
            "source", "query_date", "notes", "error"]
    r[cols].to_csv("transit_access.csv", index=False)
    print("saved", len(r), "rows")

# %% [markdown]
# A.2 TABLE A1 (built from transit_access.csv)

# %%
import pandas as pd, numpy as np
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"]})

t = pd.read_csv("transit_access.csv")
qdate = (pd.to_datetime(t["query_date"].iloc[0]).strftime("%d %b %Y").lstrip("0")
         if "query_date" in t else "see transit_access.csv")

def booktabs(tab, title, fname, col_w=1.4, label_w=2.6, row_h=0.3, header_h=0.7,
             header_fs=9, body_fs=9.5, note=None, rule_after=()):
    n_rows, n_cols = tab.shape
    widths = [col_w] * n_cols if np.isscalar(col_w) else list(col_w)
    xs = label_w + np.concatenate([[0], np.cumsum(widths)])
    width = xs[-1]
    height = header_h + row_h * n_rows + 1.3
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.6; body_top = top - header_h; bottom = body_top - row_h * n_rows
    for j, c in enumerate(tab.columns):
        ax.text((xs[j] + xs[j+1]) / 2, top - header_h / 2, c, ha="center", va="center",
                weight="bold", fontsize=header_fs, linespacing=1.1)
    for i, (lab, row) in enumerate(tab.iterrows()):
        y = body_top - row_h * (i + 0.5)
        ax.text(0.1, y, lab, ha="left", va="center", fontsize=body_fs)
        for j, v in enumerate(row):
            ax.text((xs[j] + xs[j+1]) / 2, y, str(v), ha="center", va="center", fontsize=body_fs)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(body_top, 0, width, color="black", lw=0.7)
    ax.hlines(bottom, 0, width, color="black", lw=1.6)
    for k in rule_after:                      # thin rule after data row k (1-based)
        ax.hlines(body_top - row_h * k, 0, width, color="black", lw=0.4)
    ax.text(width / 2, height - 0.2, title, ha="center", va="center", fontsize=12, weight="bold")
    if note:
        ax.text(0, bottom - 0.15, note, ha="left", va="top", fontsize=8)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

A1 = t.sort_values(["site", "transit_score"], ascending=[True, False]).copy()
A1["lab"] = A1["home_commune"] + " (" + A1["site"].str[:3] + ")"
A1 = A1.set_index("lab")
A1 = pd.DataFrame({
    "Transit/car\ntime ratio": A1["transit_ratio"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}"),
    "Departures\n06–09h": A1["departures_0600_0900"].astype(int).astype(str),
    "First\narrival": A1["first_arrival_time"].fillna("–"),
    "Score": A1["transit_score"].map(lambda v: f"{v:.2f}".replace("-", "−")),
    "Group": A1["transit_group"],
})
A1.index.name = None

booktabs(A1, "Table A1: Public-transport accessibility by commune", "table_A1.png",
         col_w=1.3, label_w=2.8, row_h=0.28,
         note=(f"Notes: Google Maps Platform, weekday {qdate}, destination = employer site. "
               "Ratio = transit time (arrival 08:00) / car time.\n"
               "Departures counted 06:00–09:00. First arrival = earliest feasible arrival "
               "('–' = none found). Groups = terciles of the score."))

sel = (t.sort_values("n_employees", ascending=False)
         .groupby("transit_group").head(3).copy())          # 3 largest communes per group
sel["transit_group"] = pd.Categorical(sel["transit_group"], ["High", "Medium", "Low"], ordered=True)
sel = sel.sort_values(["transit_group", "n_employees"], ascending=[True, False])
sel["lab"] = sel["home_commune"] + " (" + sel["site"].str[:3] + ")"
sel = sel.set_index("lab")

A1 = pd.DataFrame({
    "Group": sel["transit_group"].astype(str),
    "Employees": sel["n_employees"].astype(str),
    "Transit/car\ntime ratio": sel["transit_ratio"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}"),
    "Departures\n06–09h": sel["departures_0600_0900"].astype(int).astype(str),
    "First\narrival": sel["first_arrival_time"].fillna("–"),
    "Score": sel["transit_score"].map(lambda v: f"{v:.2f}".replace("-", "−")),
})
A1.index.name = None

#short version of the table for the technical report
booktabs(A1, "Table A1: Public-transport accessibility, selected communes", "table_A1_short.png",
         col_w=[1.1, 1.2, 1.3, 1.3, 1.2, 1.1], label_w=2.8, row_h=0.3, rule_after=[3, 6],
         note=("Notes: The three largest communes (by number of employees) in each group. Google Maps Platform, weekday timetable,\n"
               "destination = employer site. Ratio = transit time (arrival by 08:00) / car time. Departures counted 06:00–09:00.\n"
               "Groups = terciles of the score. All 39 communes are in transit_access.csv."))


# %% [markdown]
# Validation. The ranking is plausible at the extremes. The High group consists of communes with rail or frequent
# bus service to the work site (Lausanne, Pully, Lutry, Morges, Bussigny, Crissier), with 12-18 departures between
# 06:00 and 09:00 and first arrivals around 05:30-05:40, while the Low group is dominated by rural and mountain
# communes with few departures and long journeys (Saint-Martin with one departure and a first arrival at 07:24;
# Évolène with two; Hérémence, Nendaz, Salins). It is less convincing for the city of Sion, which is rated Low
# although it is the closest commune to its own site: the time ratio is high because a seven-minute drive is
# compared with a 22-minute bus ride, and only four departures were found from the chosen stop. This points to the
# main limitation: the time-ratio indicator penalises short trips, so the score partly measures trip length and not
# only access to public transport. In addition, nine communes (about a quarter of employees) use the postcode
# centroid as the origin because no stop was found, and the timetables refer to a single weekday queried in
# November 2026, whereas the survey covers 2024-2025.


# ======================================================================================
# PART B: EXTENSIVE MARGIN: MODE CHOICE
# ======================================================================================

# %% [markdown]
# **Part B - Extensive margin: mode choice**

# %%
#packages 
df = pd.read_csv("parking_data_clean.csv")
ta = pd.read_csv("transit_access.csv")

df = (df.drop(columns=["transit_group", "transit_score"], errors="ignore")
        .merge(ta[["home_commune", "site", "transit_score", "transit_group"]],
               on=["home_commune", "site"], how="left", validate="m:1"))

# %% [markdown]
# 1. Cross-tabulate main_mode by site and year. Report the gross flows in both directions
# (the amount of people switching from car to another mode, and the opposite) and the net
# mode share percentage change.
#
# **Required output**: Table B1 with mode shares by site and year and the numbers switch-
# ing car-to-non-car and non-car-to-car

# %%
# Cross-tabulate main_mode by year and site
print(pd.crosstab(
    index=[df["year"], df["site"]],
    columns=df["main_mode"]
))

# %%
# sort, and keep a clean 0..n-1 index so nothing downstream depends on the old order
df = df.sort_values(["employee_id", "year"]).reset_index(drop=True)

# previous-year values within each employee
g = df.groupby("employee_id")
previous_mode = g["main_mode"].shift(1)
previous_year = g["year"].shift(1)

# only compare consecutive years (all 2024 rows are False)
valid = df["year"] == previous_year + 1

# masks for the two directions
leave = valid & (previous_mode == "car") & (df["main_mode"] != "car")
join  = valid & (previous_mode != "car") & (df["main_mode"] == "car")

# gross flows
car_to_other = df[leave].groupby(["year", "site"]).size().rename("car_to_other")
other_to_car = df[join].groupby(["year", "site"]).size().rename("other_to_car")

# where the leavers go: car_to_bus, car_to_bike
destination = (df[leave]
               .groupby(["year", "site", "main_mode"]).size()
               .unstack(fill_value=0)
               .add_prefix("car_to_"))

# combine
gross_flows = (pd.concat([car_to_other, destination, other_to_car], axis=1)
                 .fillna(0).astype(int))
gross_flows["net_car_users"] = gross_flows["other_to_car"] - gross_flows["car_to_other"]
print(gross_flows)

# checks
counts = pd.crosstab([df["site"], df["year"]], df["main_mode"])
chg = counts.xs(2025, level="year")["car"] - counts.xs(2024, level="year")["car"]
assert (gross_flows.droplevel("year")["net_car_users"] == chg).all()      # flows reproduce the aggregate change
assert (gross_flows["car_to_bus"] + gross_flows["car_to_bike"]
        == gross_flows["car_to_other"]).all()                             # split adds up

# %%
# mdoe shares by year and site
shares = counts.div(counts.sum(axis=1), axis=0) * 100
print(shares.round(1))

# %% [markdown]
# **TABLE B1 FINAL**

# %%
# net change in shares both percent and percentage points
s24 = shares.xs(2024, level="year")
s25 = shares.xs(2025, level="year")
net_pp  = s25 - s24
net_rel = 100 * (s25 - s24) / s24

net = pd.concat(
    {"Change (pp)": net_pp, "Change (% of 2024 share)": net_rel},
    axis=1
).round(1)

print(net)

# %%
# Nice table for the reportttt
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["STIXGeneral", "DejaVu Serif"]

def booktabs(t, title, fname, col_w=1.9, label_w=3.2, row_h=0.38,
             header_h=None, header_fs=10, body_fs=11, rule_after=()):
    """col_w can be one number or a list with one width per column."""
    n_rows, n_cols = t.shape
    widths = [col_w] * n_cols if np.isscalar(col_w) else list(col_w)
    xs = label_w + np.concatenate([[0], np.cumsum(widths)])   # column edges
    width = xs[-1]
    header_h = header_h or row_h
    height = header_h + row_h * n_rows + 0.9

    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")

    top = height - 0.6
    body_top = top - header_h
    bottom = body_top - row_h * n_rows

    # header
    for j, c in enumerate(t.columns):
        ax.text((xs[j] + xs[j + 1]) / 2, top - header_h / 2, c,
                ha="center", va="center", weight="bold",
                fontsize=header_fs, linespacing=1.1)

    # body
    for i, (lab, row) in enumerate(t.iterrows()):
        y = body_top - row_h * (i + 0.5)
        ax.text(0.1, y, lab, ha="left", va="center", fontsize=body_fs)
        for j, v in enumerate(row):
            ax.text((xs[j] + xs[j + 1]) / 2, y, str(v),
                    ha="center", va="center", fontsize=body_fs)

    # rules
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(body_top, 0, width, color="black", lw=0.7)
    ax.hlines(bottom, 0, width, color="black", lw=1.6)
    for k in rule_after:                    # thin rule after data row k (1-based)
        ax.hlines(body_top - row_h * k, 0, width, color="black", lw=0.4)

    ax.text(width / 2, height - 0.2, title, ha="center", va="center",
            fontsize=12, weight="bold")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

# %%
gf = gross_flows.droplevel("year")        # index = site

rows = {}
for site in ["Lausanne", "Sion"]:
    r = {}
    for y in [2024, 2025]:
        for m in ["car", "bus", "bike"]:
            r[f"{m.capitalize()}\n{y} (%)"] = f"{shares.loc[(site, y), m]:.1f}"
    r["Car → non-car\n(n)"] = f"{int(gf.loc[site, 'car_to_other'])}"
    r["Non-car → car\n(n)"] = f"{int(gf.loc[site, 'other_to_car'])}"
    rows[site] = r

B1 = pd.DataFrame(rows).T

booktabs(B1, "Table B1: Commuting mode shares and switching, by site",
         "table_B1.png", col_w=1.4, label_w=1.5, row_h=0.5)

# %% [markdown]
# **Comment**
# In Lausanne, where the daily fee doubled, the car share fell from 53.9% to 43.9% (−10.0 pp, or −18.6%), while bus use rose from 34.0% to 41.4% and bike use from 12.1% to 14.8%. In Sion, where the fee was unchanged, the car share moved from 58.5% to 61.5% (+3.0 pp, +5.1%). The flows are one-directional: 80 Lausanne employees switched from car to another mode (59 to the bus, 21 to the bike) and none switched the other way, while in Sion 6 employees switched to the car and none left it. Gross and net flows therefore coincide, and all of the increase in bus and bike use in Lausanne comes from former drivers.

# %% [markdown]
# 2. Compute the change in the car share in both percentage points and as an elasticity.
# Explain why these answer different questions, and identify which measure belongs in the policy memo.

# %%
fee = df.groupby(["site", "year"])["parking_fee_chf"].first().unstack()

res = pd.DataFrame({
    "Car share 2024 (%)": s24["car"],
    "Car share 2025 (%)": s25["car"],
    "Change (pp)": s25["car"] - s24["car"],
})
res["Elasticity"] = (np.log(s25["car"] / s24["car"])
                     / np.log(fee[2025] / fee[2024])).replace([np.inf, -np.inf], np.nan)

print(res.round(2))

# %% [markdown]
# EXPLANATION:
#
# **Percentage points vs. elasticity.** Between 2024 and 2025, the Lausanne car share fell from 53.9% to 43.9%, a change of −10.0 pp, while the daily fee doubled from CHF 2 to CHF 4. The implied elasticity is −0.30, computed as the log change in the car share divided by the log change in the fee. In Sion, where the fee did not change, the car share moved by +3.0 points and no elasticity can be computed.
# The two measures answer different questions. The percentage-point change is an absolute quantity: it says how far the car share moved at this site, for this price increase. The elasticity is relative and unit-free: it relates the proportional fall in car use to the proportional rise in the fee.
#
# **For the memo.** The elasticity belongs in the memo > it can be compared across groups with different baseline shares and applied to a new price

# %% [markdown]
# 3. Describe heterogeneity in these results: disaggregate the previous result by
#
# • transit-accessibility group
#
# • income tercile
#
# • number of children
#
# Define how groups are formed and report group sample sizes.
#
# **Required output**: Table B2 with, for every requested group, 2024 and 2025 car shares,
# the percentage-point change, extensive elasticity, and number of employees.

# %%
print("transit_group" in df.columns, "transit_score" in df.columns)

# %%
# --- one row per employee, using 2024 characteristics for the groups ---
d24 = df[df["year"] == 2024].set_index("employee_id")
d25 = df[df["year"] == 2025].set_index("employee_id")

emp = pd.DataFrame({
    "site": d24["site"],
    "car24": d24["uses_car"],
    "car25": d25["uses_car"],
    "income24": d24["gross_income_chf"],
    "n_children": d24["n_children"],
    "transit_group": d24["transit_group"],
})

# --- form groups --- transit access/income tercile and children count
emp["transit_group"] = pd.Categorical(emp["transit_group"],
                                      categories=["Low", "Medium", "High"], ordered=True)
emp["income_tercile"] = pd.qcut(emp["income24"], 3, labels=["Low", "Middle", "High"])
emp["children_grp"] = emp["n_children"].map({0: "0", 1: "1", 2: "2+"})
emp["All"] = "All employees"

# --- checks and group sizes ---
print(emp[["income24", "transit_group", "children_grp"]].isna().sum())
print(emp["income24"].quantile([1/3, 2/3]))        # tercile cutoffs, for the methods text
for g in ["transit_group", "income_tercile", "children_grp"]:
    print(pd.crosstab(emp[g], emp["site"], margins=True), "\n")

# --- Table B2 (Lausanne, the only site where the fee changed) ---
def panel(gcol, label):
    L = emp[emp["site"] == "Lausanne"]
    t = L.groupby(gcol, observed=True).agg(s24=("car24", "mean"),
                                           s25=("car25", "mean"),
                                           N=("car24", "size"))
    out = pd.DataFrame({
        "Car share 2024 (%)": 100 * t["s24"],
        "Car share 2025 (%)": 100 * t["s25"],
        "Change (pp)": 100 * (t["s25"] - t["s24"]),
        "Elasticity": (np.log(t["s25"] / t["s24"]) / np.log(2)).replace([np.inf, -np.inf], np.nan),
        "N": t["N"],
    })
    out.index = pd.MultiIndex.from_product([[label], out.index.astype(str)])
    return out

B2 = pd.concat([panel("All", "Overall"),
                panel("transit_group", "Transit access"),
                panel("income_tercile", "Income tercile"),
                panel("children_grp", "Number of children")])
print(B2.round(2))

# %% [markdown]
# **FINAL TABLE B2**

# %%
#nicer table for B2

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"]})

def fmt(v, col):
    if pd.isna(v):
        return "–"
    if col == "N":
        return f"{int(v)}"
    s = {"Elasticity": f"{v:.2f}", "Change (pp)": f"{v:+.1f}"}.get(col, f"{v:.1f}")
    return s.replace("-", "−")                      # proper minus sign

def booktabs_panels(B2, headers, title, note, fname, label_w=2.4, col_w=1.5, row_h=0.36):
    cols = list(B2.columns)
    rows = []                                       # (kind, label, formatted values)
    for p in dict.fromkeys(B2.index.get_level_values(0)):
        if p != "Overall":
            rows.append(("panel", p, None))
        for g, r in B2.loc[p].iterrows():
            rows.append(("overall" if p == "Overall" else "row", g,
                         [fmt(r[c], c) for c in cols]))

    n_hdr = 2 * row_h
    width = label_w + col_w * len(cols)
    height = n_hdr + row_h * len(rows) + 1.4
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.7
    xc = lambda j: label_w + col_w * (j + 0.5)      # x-centre of column j

    ax.text(width / 2, height - 0.25, title, ha="center", va="center",
            fontsize=12, weight="bold")
    for j, h in enumerate(headers):
        ax.text(xc(j), top - n_hdr / 2, h, ha="center", va="center",
                weight="bold", fontsize=10)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(top - n_hdr, 0, width, color="black", lw=0.7)

    y = top - n_hdr
    for k, (kind, label, vals) in enumerate(rows):
        yc = y - row_h / 2
        if kind == "panel":
            if k > 0:
                ax.hlines(y, 0, width, color="black", lw=0.4)     # thin separator
            ax.text(0.05, yc, label, ha="left", va="center",
                    fontsize=10, style="italic", weight="bold")
        else:
            ax.text(0.05 if kind == "overall" else 0.3, yc, label,
                    ha="left", va="center", fontsize=10)
            for j, v in enumerate(vals):
                ax.text(xc(j), yc, v, ha="center", va="center", fontsize=10)
        y -= row_h

    ax.hlines(y, 0, width, color="black", lw=1.6)
    ax.text(0, y - 0.3, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

headers = ["Car share\n2024 (%)", "Car share\n2025 (%)", "Change\n(pp)", "Elasticity", "N"]
note = ("Notes: Lausanne employees only (fee raised from CHF 2 to CHF 4). Groups are fixed on 2024 characteristics;\n"
        "income terciles use 2024 gross income pooled across both sites. "
        "Elasticity = ln(share 2025 / share 2024) / ln(4/2).")

booktabs_panels(B2, headers, "Table B2: Car share by group, Lausanne 2024 vs 2025",
                note, "table_B2.png")

# %% [markdown]
# **Comment**
#
# **Groups**: Transit-access groups (Low / Medium / High) come from the Part A index, assigned by commune and site. Income groups are terciles of 2024 gross annual income, pooled across both sites (cutoffs CHF 77,500 and CHF 103,200; N = 796 in Lausanne, as four employees have no income data). Children are grouped as 0, 1 and 2+. All groups are fixed on 2024 characteristics, and the table covers Lausanne, where the fee changed.

# **Results**: Responses differ across groups. The lowest income tercile reduced car use most (−13.0 pp, elasticity −0.44), while the middle and upper terciles responded similarly (−8.4 and −8.9 pp; −0.26 and −0.23). Households with two or more children barely changed (−4.5 pp, −0.11) compared with households with no child (−11.2 pp, −0.41) or one child (−14.8 pp, −0.38). Concerning the Transit-access group, the Low group responded most (−14.3 pp, −0.64) and the Medium group least (−6.6 pp, −0.13).

# %% [markdown]
# 4. Estimate equation (1) sequentially:
#
# (a) a Lausanne-only before–after or price specification;
#
# (b) a specification adding Sion as a comparison site;
#
# (c) the comparison specification with a justified set of controls, including transit accessibility; and
#
# (d) a specification allowing the policy response to differ with transit accessibility, income, and number of children (interactions).
#
# State how the variables entering the interactions are coded or grouped. You may, for example, mean-centre a continuous variable by subtracting its sample mean; in that case, the main policy coefficient represents the estimated response for an employee with average values of the centred characteristics. If you use categories instead, state the reference group. Interpret the interaction pattern and compare it with Table B2; a separate table of predicted group effects is optional.
#
# **Required output**: Table B3, a single four-column regression table. Report policy variables, interaction terms, and other controls.
#
# Limit the Sion comparison to one short paragraph. State what it contributes, how it changes the Lausanne-only result, and one reason for caution. Do not turn the report into an extended discussion of difference-in-differences.

# %%
# a) Lausanne-only before-after + Sion as comparison

df["log_fee"] = np.log(df["parking_fee_chf"])
df["log_inc"] = np.log(df["gross_income_chf"])

# one estimation sample for every column
need = ["uses_car", "log_fee", "site", "year", "transit_score", "log_inc",
        "n_children", "distance_km", "age", "gender", "fte"]
d = df.dropna(subset=need).copy()

def fit(formula, data):
    # cluster by employee: each person appears in two years
    return smf.ols(formula, data).fit(cov_type="cluster",
                                      cov_kwds={"groups": data["employee_id"]})

m_a = fit("uses_car ~ log_fee", d[d["site"] == "Lausanne"])                # Lausanne before-after
m_b = fit("uses_car ~ log_fee + C(site) + C(year)", d)                     # + Sion as comparison

for name, m in [("a", m_a), ("b", m_b)]:
    b = m.params["log_fee"]
    print(name, "coef", round(b, 4), "SE", round(m.bse["log_fee"], 4),
          "-> doubling:", round(100 * b * np.log(2), 1), "pp")

# %%
# --- variables ---
inc10k = d["gross_income_chf"] / 10000
d["inc10k_c"] = inc10k - inc10k.mean()
d["score_c"]  = d["transit_score"] - d["transit_score"].mean()
d["kid1"] = (d["n_children"] == 1).astype(int)       # reference: 0 children
d["kid2"] = (d["n_children"] == 2).astype(int)       # 2 = "2 or more"
d["kid1_c"] = d["kid1"] - d["kid1"].mean()
d["kid2_c"] = d["kid2"] - d["kid2"].mean()

print(d[["transit_score", "distance_km", "gross_income_chf"]].corr().round(2))   # collinearity check

# --- columns (c) and (d) ---
ctrl = "score_c + inc10k_c + kid1 + kid2 + distance_km + age + C(gender) + fte"
m_c = fit(f"uses_car ~ log_fee + C(site) + C(year) + {ctrl}", d)
m_d = fit("uses_car ~ log_fee + log_fee:score_c + log_fee:inc10k_c"
          f" + log_fee:kid1_c + log_fee:kid2_c + C(site) + C(year) + {ctrl}", d)

# --- effect of doubling the fee, in pp (for (d): average employee) ---
for name, m in [("a", m_a), ("b", m_b), ("c", m_c), ("d", m_d)]:
    b, se = m.params["log_fee"], m.bse["log_fee"]
    print(name, f"doubling: {100*b*np.log(2):.1f} pp  (SE {100*se*np.log(2):.1f})")

tab = summary_col([m_a, m_b, m_c, m_d], stars=True,
                  model_names=["(a)", "(b)", "(c)", "(d)"],
                  info_dict={"N": lambda x: f"{int(x.nobs)}"}, float_format="%.3f")
print(tab)

# %%
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"]})
LN2 = np.log(2)
models = [m_a, m_b, m_c, m_d]

def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""

def cell(m, var):
    """coefficient with stars, and standard error in parentheses"""
    if var not in m.params.index:
        return "", ""
    b = f"{m.params[var]:.3f}{stars(m.pvalues[var])}"
    return b.replace("-", "−"), f"({m.bse[var]:.3f})"

sections = [
    ("Policy variable", [("log_fee", "log(fee)")]),
    ("Interactions with log(fee)", [
        ("log_fee:score_c", "× Transit score"),
        ("log_fee:inc10k_c", "× Income (CHF 10,000)"),
        ("log_fee:kid1_c", "× 1 child"),
        ("log_fee:kid2_c", "× 2+ children")]),
    ("Controls", [
        ("score_c", "Transit score"), ("inc10k_c", "Income (CHF 10,000)"),
        ("kid1", "1 child"), ("kid2", "2+ children"),
        ("distance_km", "Distance (km)"), ("age", "Age"),
        ("C(gender)[T.M]", "Male"), ("fte", "FTE"),
        ("C(site)[T.Sion]", "Sion"), ("C(year)[T.2025]", "Year 2025"),
        ("Intercept", "Constant")]),
]

def build_rows():
    rows = []
    for sec, items in sections:
        rows.append(("section", sec, None))
        for var, lab in items:
            c = [cell(m, var) for m in models]
            rows.append(("coef", lab, [x[0] for x in c]))
            rows.append(("se", "", [x[1] for x in c]))
    rows.append(("rule", None, None))
    # effect of doubling the fee, in percentage points
    dbl = [f"{100*m.params['log_fee']*LN2:.1f}{stars(m.pvalues['log_fee'])}".replace("-", "−")
           for m in models]
    dbl_se = [f"({100*m.bse['log_fee']*LN2:.1f})" for m in models]
    rows += [("coef", "Doubling the fee (pp)", dbl), ("se", "", dbl_se),
             ("stat", "Observations", [f"{int(m.nobs):,}" for m in models]),
             ("stat", "R²", [f"{m.rsquared:.3f}" for m in models])]
    return rows

def b3_table(fname, title, headers, note, label_w=3.3, col_w=1.3, row_h=0.27, header_h=0.7):
    rows = build_rows()
    h = lambda k: 0.15 if k == "rule" else row_h
    body_h = sum(h(k) for k, _, _ in rows)
    width = label_w + col_w * len(models)
    height = header_h + body_h + 1.7
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.7
    xc = lambda j: label_w + col_w * (j + 0.5)

    ax.text(width / 2, height - 0.25, title, ha="center", va="center", fontsize=12, weight="bold")
    for j, t in enumerate(headers):
        ax.text(xc(j), top - header_h / 2, t, ha="center", va="center",
                weight="bold", fontsize=10, linespacing=1.1)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(top - header_h, 0, width, color="black", lw=0.7)

    y = top - header_h
    for kind, label, vals in rows:
        if kind == "rule":
            ax.hlines(y - 0.07, 0, width, color="black", lw=0.5)
        else:
            yc = y - row_h / 2
            if kind == "section":
                ax.text(0.05, yc, label, ha="left", va="center", fontsize=10,
                        style="italic", weight="bold")
            else:
                ax.text(0.2, yc, label, ha="left", va="center", fontsize=10)
                for j, v in enumerate(vals):
                    ax.text(xc(j), yc, v, ha="center", va="center",
                            fontsize=9 if kind == "se" else 10)
        y -= h(kind)

    ax.hlines(y, 0, width, color="black", lw=1.6)
    ax.text(0, y - 0.25, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

headers = ["(a)\nLausanne\nbefore–after", "(b)\n+ Sion as\ncomparison", "(c)\n+ controls", "(d)\n+ interactions"]
note = ("Notes: Dependent variable: uses_car (linear probability model). Standard errors clustered by employee in parentheses.\n"
        "* p<0.1, ** p<0.05, *** p<0.01. The policy variable is log(fee); 'Doubling the fee' = 100 × coefficient × ln 2.\n"
        "In (d) the transit score, income (CHF 10,000) and the child dummies (reference: no children) are mean-centred, so the\n"
        "log(fee) coefficient refers to an average employee. Main effects of centred variables in (d) are evaluated at log(fee) = 0.")

b3_table("table_B3.png", "Table B3: Effect of the parking fee on the probability of driving", headers, note)

# %% [markdown]
# **Comment**

# %% [markdown]
# Column (a), the Lausanne-only comparison, implies that doubling the daily fee reduces the probability of driving by 10.1 percentage points. Adding Sion as a comparison site raises the estimate to 13.1 points (column b), because car use in Sion rose slightly in 2025 without any fee change. Adding controls leaves it unchanged (column c), and the average response in the interaction model is 12.6 points (column d). Responses differ by household composition: employees with two or more children respond about eight points less than those with no children (p<0.05), and the response weakens slightly with income (p<0.1), in line with the descriptive pattern in Table B2. The transit index shows no significant interaction.

# %% [markdown]
# **Other notes**
# B1 and B2 give -10.0pp for Lausanne and column (a) of B3  gives -10.1 pp. The difference possibly comes from the sample: B3 drops 4 Lausanne employees with missing income in both 2024 and 2025. The same applis to the Sion-adjusted effect (-13.0 vs 13.1 pp).

# %% [markdown]
# **Sion comparison**
# Adding Sion as a comparison site removes changes between 2024 and 2025 that are unrelated to the fee. Car use in Sion rose by about three percentage points although its fee stayed at CHF 2, so the Lausanne-only estimate understates the policy effect: doubling the fee lowers the probability of driving by 13.1 percentage points (column b), compared with 10.1 points in the Lausanne-only specification (column a).
#
# The comparison assumes that car use in Lausanne would have moved like Sion’s without the fee increase; with only two years of data, this assumption cannot be checked.



# ======================================================================================
# PART C: INTENSIVE MARGIN AND DECOMPOSITION
# ======================================================================================

# %% [markdown]
# **Part C - Intensive margin and decomposition**
#
# Follows the procedure of the Part B notebook: same data file, same transit groups, same income and children groups (fixed on 2024 characteristics), same controls, same clustering, same table style.
#
# Two choices to state in the report (see the settings in the first code cell):
# * `DAYS_RULE`: one car user in Lausanne 2025 reports 7.4 days per week, outside the 0-5 range of the data dictionary.
# * `CENTRE_ON_CAR_USERS`: whether the interaction variables in Table C2 are centred on the car-user sample or on the Part B sample.

# %%
# packages

DATA_PATH = "parking_data_clean.csv"
TRANSIT_PATH = "transit_access.csv"

# ---- data decision --------------------------------------------------------------
# car_days_per_week must lie in [0, 5] (data dictionary). Values above 5 are invalid.
#   "cap"  : set them to 5 (keeps everybody in every sample, so Parts B and C use the same employees)
#   "drop" : remove that employee-year from every Part C calculation
#   "keep" : leave as is (not recommended)
DAYS_RULE = "cap"

# ---- table C2 settings ----------------------------------------------------------
CENTRE_ON_CAR_USERS = True   # True: interactions centred on the car-user sample; False: on the Part B sample
CENTRE_LOGFEE = False        # True: log(fee) is measured relative to the 2024 fee, which makes the main
                             # effects of the controls in column (d) interpretable at the baseline fee

raw = pd.read_csv(DATA_PATH)
ta = pd.read_csv(TRANSIT_PATH)

def prepare(raw, rule):
    """Same merge as Part B, plus the days rule and a car-user flag."""
    x = (raw.drop(columns=["transit_group", "transit_score"], errors="ignore")
            .merge(ta[["home_commune", "site", "transit_score", "transit_group"]],
                   on=["home_commune", "site"], how="left", validate="m:1"))
    bad = x["car_days_per_week"] > 5
    if rule == "cap":
        x.loc[bad, "car_days_per_week"] = 5.0
    elif rule == "drop":
        x = x[~bad]
    x = x.sort_values(["employee_id", "year"]).reset_index(drop=True)
    x["car_user"] = x["car_days_per_week"] > 0
    x["male"] = (x["gender"] == "M").astype(float)
    return x

df = prepare(raw, DAYS_RULE)

# ---- checks ---------------------------------------------------------------------
print("rows with car_days_per_week > 5 in the raw data:", int((raw["car_days_per_week"] > 5).sum()))
print("car users in the raw data with days <= 0:", int(((raw["uses_car"] == 1) & (raw["car_days_per_week"] <= 0)).sum()))
assert (df["car_user"] == (df["uses_car"] == 1)).all(), "car_days_per_week > 0 and uses_car disagree"
assert df["transit_group"].notna().all(), "some communes are missing from transit_access.csv"
print("rows:", len(df), "| car-user rows:", int(df["car_user"].sum()))

# fee change at Lausanne (the only site where the fee changed)
fee = df.groupby(["site", "year"])["parking_fee_chf"].first().unstack()
RATIO = fee.loc["Lausanne", 2025] / fee.loc["Lausanne", 2024]
LNR = np.log(RATIO)
print("Lausanne fee ratio:", RATIO)

# %%
# ---- table helpers ----------------------------------
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"]})

def make_fmt(spec):
    """spec: column name -> format string; default 2 decimals."""
    def f(v, col):
        if pd.isna(v):
            return "–"
        if col == "p-value" and v < 0.001:
            return "<0.001"
        s = spec.get(col, "{:.2f}").format(v)
        if float(s) == 0:                      # avoid "-0.00"
            s = s.lstrip("-")
        return s.replace("-", "−")
    return f

def booktabs_panels(B, headers, title, note, fname, fmt, label_w=2.4, col_w=1.5, row_h=0.36):
    cols = list(B.columns)
    rows = []
    for p in dict.fromkeys(B.index.get_level_values(0)):
        if p != "Overall":
            rows.append(("panel", p, None))
        for g, r in B.loc[p].iterrows():
            rows.append(("overall" if p == "Overall" else "row", g, [fmt(r[c], c) for c in cols]))
    n_hdr = 2 * row_h
    width = label_w + col_w * len(cols)
    height = n_hdr + row_h * len(rows) + 1.4
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.7
    xc = lambda j: label_w + col_w * (j + 0.5)
    ax.text(width / 2, height - 0.25, title, ha="center", va="center", fontsize=12, weight="bold")
    for j, h in enumerate(headers):
        ax.text(xc(j), top - n_hdr / 2, h, ha="center", va="center", weight="bold", fontsize=10)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(top - n_hdr, 0, width, color="black", lw=0.7)
    y = top - n_hdr
    for k, (kind, label, vals) in enumerate(rows):
        yc = y - row_h / 2
        if kind == "panel":
            if k > 0:
                ax.hlines(y, 0, width, color="black", lw=0.4)
            ax.text(0.05, yc, label, ha="left", va="center", fontsize=10, style="italic", weight="bold")
        else:
            ax.text(0.05 if kind == "overall" else 0.3, yc, label, ha="left", va="center", fontsize=10)
            for j, v in enumerate(vals):
                ax.text(xc(j), yc, v, ha="center", va="center", fontsize=10)
        y -= row_h
    ax.hlines(y, 0, width, color="black", lw=1.6)
    ax.text(0, y - 0.3, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

def booktabs(t, title, fname, col_w=1.9, label_w=3.2, row_h=0.38, header_h=None,
             header_fs=10, body_fs=11, rule_after=()):
    """t = DataFrame of strings (same function as Table B1)."""
    n_rows, n_cols = t.shape
    widths = [col_w] * n_cols if np.isscalar(col_w) else list(col_w)
    xs = label_w + np.concatenate([[0], np.cumsum(widths)])
    width = xs[-1]
    header_h = header_h or row_h
    height = header_h + row_h * n_rows + 0.9
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.6
    body_top = top - header_h
    bottom = body_top - row_h * n_rows
    for j, c in enumerate(t.columns):
        ax.text((xs[j] + xs[j + 1]) / 2, top - header_h / 2, c, ha="center", va="center",
                weight="bold", fontsize=header_fs, linespacing=1.1)
    for i, (lab, row) in enumerate(t.iterrows()):
        y = body_top - row_h * (i + 0.5)
        ax.text(0.1, y, lab, ha="left", va="center", fontsize=body_fs)
        for j, v in enumerate(row):
            ax.text((xs[j] + xs[j + 1]) / 2, y, str(v), ha="center", va="center", fontsize=body_fs)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(body_top, 0, width, color="black", lw=0.7)
    ax.hlines(bottom, 0, width, color="black", lw=1.6)
    for k in rule_after:
        ax.hlines(body_top - row_h * k, 0, width, color="black", lw=0.4)
    ax.text(0, bottom - 0.3, "", fontsize=8)
    ax.text(width / 2, height - 0.2, title, ha="center", va="center", fontsize=12, weight="bold")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

# %% [markdown]
# 1. Compute the overall intensive elasticity from the change in mean driving days among car users. Then describe how this response differs by transit-accessibility group, income tercile, and number of children. State whether these are descriptive subgroup estimates or model-implied effects.
#
# **Required output**: Table C1 with 2024 and 2025 mean car days among car users, intensive elasticity, and sample size for the full sample and each requested group.

# %%
# --- one row per employee, groups from 2024 characteristics (identical to Table B2) ---
d24 = df[df["year"] == 2024].set_index("employee_id")
d25 = df[df["year"] == 2025].set_index("employee_id")

emp = pd.DataFrame({
    "site": d24["site"],
    "car24": d24["uses_car"], "car25": d25["uses_car"],
    "days24": d24["car_days_per_week"], "days25": d25["car_days_per_week"],
    "income24": d24["gross_income_chf"],
    "n_children": d24["n_children"],
    "transit_group": d24["transit_group"],
    "transit_score": d24["transit_score"],
    "distance24": d24["distance_km"], "age24": d24["age"], "fte24": d24["fte"],
    "male24": d24["male"],
})

emp["transit_group"] = pd.Categorical(emp["transit_group"], categories=["Low", "Medium", "High"], ordered=True)
emp["income_tercile"] = pd.qcut(emp["income24"], 3, labels=["Low", "Middle", "High"])
emp["children_grp"] = emp["n_children"].map({0: "0", 1: "1", 2: "2+"})
emp["All"] = "All car users"

print(emp["income24"].quantile([1/3, 2/3]))      # must match Part B: 77,500 and 103,200

def c1_panel(gcol, label):
    L = emp[emp["site"] == "Lausanne"]
    out, idx = [], []
    for g, sub in L.groupby(gcol, observed=True):
        a = sub.loc[sub["car24"] == 1, "days24"].dropna()      # car users in 2024
        b = sub.loc[sub["car25"] == 1, "days25"].dropna()      # car users in 2025
        ma, mb = a.mean(), b.mean()
        el = np.log(mb / ma) / LNR
        se = np.sqrt(a.var(ddof=1) / (len(a) * ma**2) + b.var(ddof=1) / (len(b) * mb**2)) / LNR
        out.append({"Mean days 2024": ma, "Mean days 2025": mb, "Change (days)": mb - ma,
                    "Elasticity": el, "SE": se, "N 2024": len(a), "N 2025": len(b)})
        idx.append(str(g))
    o = pd.DataFrame(out)
    o.index = pd.MultiIndex.from_product([[label], idx])
    return o

C1 = pd.concat([c1_panel("All", "Overall"),
                c1_panel("transit_group", "Transit access"),
                c1_panel("income_tercile", "Income tercile"),
                c1_panel("children_grp", "Number of children")])
print(C1.round(3))

# Sion (fee unchanged): reference means only, no elasticity
S = df[(df["site"] == "Sion") & df["car_user"]].groupby("year")["car_days_per_week"].mean()
print("Sion car users, mean days:", S.round(3).to_dict())

# %%
# Table C1 (descriptive subgroup estimates)
headers = ["Mean days\n2024", "Mean days\n2025", "Change\n(days)", "Elasticity", "SE", "N car users\n2024", "N car users\n2025"]
fmt = make_fmt({"Change (days)": "{:+.2f}", "N 2024": "{:.0f}", "N 2025": "{:.0f}"})
note = (f"Notes: Lausanne employees only (fee raised from CHF {fee.loc['Lausanne', 2024]:.0f} to CHF {fee.loc['Lausanne', 2025]:.0f}). "
        "Means are over car users (car_days_per_week > 0) in each year.\n"
        "Groups are fixed on 2024 characteristics, as in Table B2. Elasticity = ln(mean days 2025 / mean days 2024) / ln(fee ratio).\n"
        "Descriptive subgroup estimates (no controls). SE: delta method, treating the two years as independent samples (conservative).\n"
        f"Sion (fee unchanged): mean days {S[2024]:.2f} in 2024 and {S[2025]:.2f} in 2025. "
        + ("One implausible value (7.4 days) capped at 5." if DAYS_RULE == "cap" else
           "One implausible value (7.4 days) dropped." if DAYS_RULE == "drop" else ""))
booktabs_panels(C1, headers, "Table C1: Days driven per week among car users, Lausanne 2024 vs 2025",
                note, "table_C1.png", fmt, label_w=2.4, col_w=1.35)

# %% [markdown]
#
#Interpretation of Table C1:
#The overall intensive-margin elasticity is -0.062, indicating that a doubling of the parking fee is associated with a 4.2% decrease in average driving days among car users. This response is relatively small compared with the extensive-margin response reported in Table B2, suggesting that employees who continue driving adjust their driving frequency less than they adjust their commuting mode.
#
#There is some heterogeneity across groups. Employees with high transit accessibility show the largest reduction in driving frequency (elasticity of -0.086), compared with -0.058 for both low- and medium-accessibility groups. Differences across income terciles are relatively modest, with elasticities ranging from -0.051 to -0.073. The largest difference appears across household composition: employees without children show a substantially stronger response (-0.157) than employees with one child (-0.027) or two or more children (-0.033).
#
#These results are descriptive subgroup estimates based on changes in raw mean driving days, without additional controls. They should therefore not be interpreted as model-implied causal effects. The interaction model in Table C2 provides the corresponding conditional estimates. Furthermore, some subgroup samples are relatively small, and the composition of car users changes between 2024 and 2025. In particular, employees who stop driving are not necessarily representative of those who continue, which may affect the observed changes in average driving frequency.

# %% [markdown]
# 2. Estimate equation (2) sequentially: Lausanne only; then with Sion; then with controls; and finally with controls and interactions. Use the same substantive logic as in Part B.
#
# **Required output**: Table C2, a compact regression table with the four specifications. Report the policy coefficient in its native units and, where necessary, the corresponding elasticity. Include uncertainty, observations, R², and sample restrictions.

# %%
# --- estimation samples ---------------------------------------------------------
df["log_fee"] = np.log(df["parking_fee_chf"])
df["log_inc"] = np.log(df["gross_income_chf"])

need = ["uses_car", "log_fee", "site", "year", "transit_score", "log_inc",
        "n_children", "distance_km", "age", "gender", "fte"]          # same list as Table B3
d_all = df.dropna(subset=need).copy()                                 # Part B estimation sample (all employees)
d = d_all[d_all["car_user"]].copy()                                   # car users only
d["log_days"] = np.log(d["car_days_per_week"])
print("Part B sample:", len(d_all), "rows | car-user sample:", len(d), "rows |",
      "Lausanne:", int((d["site"] == "Lausanne").sum()), "| Sion:", int((d["site"] == "Sion").sum()))

# --- variables (same coding as Table B3) -----------------------------------------
ref = d if CENTRE_ON_CAR_USERS else d_all
d["inc10k_c"] = d["gross_income_chf"] / 1e4 - ref["gross_income_chf"].mean() / 1e4
d["score_c"] = d["transit_score"] - ref["transit_score"].mean()
d["kid1"] = (d["n_children"] == 1).astype(int)          # reference: 0 children
d["kid2"] = (d["n_children"] == 2).astype(int)          # 2 = "2 or more"
d["kid1_c"] = d["kid1"] - (ref["n_children"] == 1).mean()
d["kid2_c"] = d["kid2"] - (ref["n_children"] == 2).mean()
d["lf"] = d["log_fee"] - (np.log(fee.loc["Lausanne", 2024]) if CENTRE_LOGFEE else 0)

def fit(formula, data):
    # cluster by employee: each person appears in up to two years
    return smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data["employee_id"]})

ctrl = "score_c + inc10k_c + kid1 + kid2 + distance_km + age + C(gender) + fte"
m_a = fit("log_days ~ lf", d[d["site"] == "Lausanne"])                                        # Lausanne only
m_b = fit("log_days ~ lf + C(site) + C(year)", d)                                             # + Sion
m_c = fit(f"log_days ~ lf + C(site) + C(year) + {ctrl}", d)                                   # + controls
m_d = fit("log_days ~ lf + lf:score_c + lf:inc10k_c + lf:kid1_c + lf:kid2_c"
          f" + C(site) + C(year) + {ctrl}", d)                                                # + interactions
models = [m_a, m_b, m_c, m_d]

# elasticity (the coefficient itself) and implied change in days when the fee doubles
for name, m in zip("abcd", models):
    b, se = m.params["lf"], m.bse["lf"]
    print(f"({name}) elasticity {b:.3f} (SE {se:.3f}) -> doubling the fee changes days by {100*(RATIO**b-1):.1f}%   N={int(m.nobs)}  R2={m.rsquared:.3f}")

# %%
# Table C2 (same layout as Table B3)
def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""

def cell(m, var):
    if var not in m.params.index:
        return "", ""
    b = f"{m.params[var]:.3f}{stars(m.pvalues[var])}"
    return b.replace("-", "−"), f"({m.bse[var]:.3f})"

sections = [
    ("Policy variable (coefficient = elasticity)", [("lf", "log(fee)")]),
    ("Interactions with log(fee)", [
        ("lf:score_c", "× Transit score"),
        ("lf:inc10k_c", "× Income (CHF 10,000)"),
        ("lf:kid1_c", "× 1 child"),
        ("lf:kid2_c", "× 2+ children")]),
    ("Controls", [
        ("score_c", "Transit score"), ("inc10k_c", "Income (CHF 10,000)"),
        ("kid1", "1 child"), ("kid2", "2+ children"),
        ("distance_km", "Distance (km)"), ("age", "Age"),
        ("C(gender)[T.M]", "Male"), ("fte", "FTE"),
        ("C(site)[T.Sion]", "Sion"), ("C(year)[T.2025]", "Year 2025"),
        ("Intercept", "Constant")]),
]

def build_rows(models):
    rows = []
    for sec, items in sections:
        rows.append(("section", sec, None))
        for var, lab in items:
            c = [cell(m, var) for m in models]
            rows.append(("coef", lab, [x[0] for x in c]))
            rows.append(("se", "", [x[1] for x in c]))
    rows.append(("rule", None, None))
    imp = [f"{100*(RATIO**m.params['lf']-1):.1f}{stars(m.pvalues['lf'])}".replace("-", "−") for m in models]
    imp_se = [f"({100*LNR*RATIO**m.params['lf']*m.bse['lf']:.1f})" for m in models]
    rows += [("coef", "Doubling the fee: change in days (%)", imp), ("se", "", imp_se),
             ("stat", "Observations", [f"{int(m.nobs):,}" for m in models]),
             ("stat", "R²", [f"{m.rsquared:.3f}" for m in models])]
    return rows

def c2_table(models, fname, title, headers, note, label_w=3.6, col_w=1.3, row_h=0.27, header_h=0.7):
    rows = build_rows(models)
    h = lambda k: 0.15 if k == "rule" else row_h
    body_h = sum(h(k) for k, _, _ in rows)
    width = label_w + col_w * len(models)
    height = header_h + body_h + 1.9
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.7
    xc = lambda j: label_w + col_w * (j + 0.5)
    ax.text(width / 2, height - 0.25, title, ha="center", va="center", fontsize=12, weight="bold")
    for j, t in enumerate(headers):
        ax.text(xc(j), top - header_h / 2, t, ha="center", va="center", weight="bold", fontsize=10, linespacing=1.1)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(top - header_h, 0, width, color="black", lw=0.7)
    y = top - header_h
    for kind, label, vals in rows:
        if kind == "rule":
            ax.hlines(y - 0.07, 0, width, color="black", lw=0.5)
        else:
            yc = y - row_h / 2
            if kind == "section":
                ax.text(0.05, yc, label, ha="left", va="center", fontsize=10, style="italic", weight="bold")
            else:
                ax.text(0.2, yc, label, ha="left", va="center", fontsize=10)
                for j, v in enumerate(vals):
                    ax.text(xc(j), yc, v, ha="center", va="center", fontsize=9 if kind == "se" else 10)
        y -= h(kind)
    ax.hlines(y, 0, width, color="black", lw=1.6)
    ax.text(0, y - 0.25, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

centre_txt = "the car-user sample" if CENTRE_ON_CAR_USERS else "the Part B sample (all employees)"
days_txt = {"cap": "One implausible value (7.4 days) is capped at 5.",
            "drop": "One implausible value (7.4 days) is dropped.", "keep": ""}[DAYS_RULE]
headers = ["(a)\nLausanne\nonly", "(b)\n+ Sion as\ncomparison", "(c)\n+ controls", "(d)\n+ interactions"]
note = ("Notes: Dependent variable: log(car days per week); car users only (car_days_per_week > 0); employees with missing income excluded, as in Table B3.\n"
        "Standard errors clustered by employee in parentheses. * p<0.1, ** p<0.05, *** p<0.01. Because both variables are in logs, the coefficient on\n"
        "log(fee) is an elasticity; 'Doubling the fee' = 100 × (2^b − 1). In (d) the transit score, income (CHF 10,000) and the child dummies\n"
        f"(reference: no children) are mean-centred on {centre_txt}, so the log(fee) coefficient refers to an average car user. " + days_txt)
c2_table(models, "table_C2.png", "Table C2: Effect of the parking fee on days driven per week (car users)", headers, note)

# %% [markdown]
#
#Interpretation of Table C2:
# The estimated elasticity increases in magnitude from -0.077 in the Lausanne-only model to -0.114 with Sion and -0.142 after adding controls. The interaction model gives -0.132, implying an 8.7% reduction in driving days when the fee doubles. Transit accessibility and children interactions are statistically significant: better accessibility increases responsiveness, while having children reduces it. Income has no significant interaction. The Sion comparison should be interpreted cautiously because it only includes car users, whose composition changes over time.
# %% [markdown]
# 3. Compare the estimates across specifications. Discuss selection into the car-user sample: is the average car user in 2025 the same kind of person as the average car user in 2024? Use descriptive evidence or covariate comparisons.

# %%
# --- comparison across specifications ---
cmp = pd.DataFrame({
    "elasticity": [m.params["lf"] for m in models],
    "SE": [m.bse["lf"] for m in models],
    "% change in days if fee doubles": [100 * (RATIO ** m.params["lf"] - 1) for m in models],
    "N": [int(m.nobs) for m in models],
}, index=["(a) Lausanne only", "(b) + Sion", "(c) + controls", "(d) + interactions"])
print(cmp.round(3))

# %%
# --- selection: who is a car user in 2024 vs 2025? (Lausanne) ---
def welch(a, b):
    return stats.ttest_ind(a.dropna(), b.dropna(), equal_var=False).pvalue

def compare(g1, g2, spec):
    rows = {}
    for lab, col, scale in spec:
        x, y = g1[col] * scale, g2[col] * scale
        rows[lab] = {"Group 1": x.mean(), "Group 2": y.mean(), "Difference": y.mean() - x.mean(), "p-value": welch(x, y)}
    return pd.DataFrame(rows).T

# panel A: car users in 2024 vs car users in 2025
Lc = df[(df["site"] == "Lausanne") & df["car_user"]]
spec_df = [("Days per week", "car_days_per_week", 1), ("Distance (km)", "distance_km", 1),
           ("Income (CHF 10,000)", "gross_income_chf", 1e-4), ("Age", "age", 1),
           ("Children (mean)", "n_children", 1), ("Male (share)", "male", 1),
           ("FTE", "fte", 1), ("Transit score", "transit_score", 1)]
A = compare(Lc[Lc["year"] == 2024], Lc[Lc["year"] == 2025], spec_df)

# panel B: employees who drove in 2024: stayers (still drive in 2025) vs leavers
base = emp[(emp["site"] == "Lausanne") & (emp["car24"] == 1)]
stayers, leavers = base[base["car25"] == 1], base[base["car25"] == 0]
spec_emp = [("Days per week (2024)", "days24", 1), ("Distance (km)", "distance24", 1),
            ("Income (CHF 10,000)", "income24", 1e-4), ("Age", "age24", 1),
            ("Children (mean)", "n_children", 1), ("Male (share)", "male24", 1),
            ("FTE", "fte24", 1), ("Transit score", "transit_score", 1)]
Bp = compare(stayers, leavers, spec_emp)

joiners = emp[(emp["site"] == "Lausanne") & (emp["car24"] == 0) & (emp["car25"] == 1)]
print(f"Lausanne: {len(stayers)} stayers, {len(leavers)} leavers, {len(joiners)} joiners")

S1 = pd.concat({"A. Lausanne car users: 2024 (1) vs 2025 (2)": A,
                "B. Lausanne 2024 car users: stayers (1) vs leavers (2)": Bp})
print(S1.round(3))

# %%
# Table S1 (supporting table for the selection discussion)
headers = ["Group 1", "Group 2", "Difference\n(2 − 1)", "p-value"]
fmt = make_fmt({"p-value": "{:.3f}"})
note = ("Notes: Lausanne. Panel B uses 2024 characteristics. p-values from Welch two-sample t-tests (shares: tests on 0/1 indicators).\n"
        "Because no one joined the car-user group in Lausanne (see Table B1), the 2025 car users are exactly the 2024 stayers.")
booktabs_panels(S1, headers, "Support Table S1: Selection into the car-user sample, Lausanne", note, "table_S1.png",
                fmt, label_w=3.6, col_w=1.4)

# %%
# --- within-person check: stayers only (removes selection on who stays) ---
def dlog(site):
    s = emp[(emp["site"] == site) & (emp["car24"] == 1) & (emp["car25"] == 1)]
    x = np.log(s["days25"]) - np.log(s["days24"])
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x)

mL, seL, nL = dlog("Lausanne")
mS, seS, nS = dlog("Sion")
print(f"Lausanne stayers: mean change in log days {mL:.3f} (SE {seL:.3f}, n={nL}) -> elasticity {mL/LNR:.3f}")
print(f"Sion stayers (fee unchanged): mean change in log days {mS:.3f} (SE {seS:.3f}, n={nS})")
print(f"Within-person elasticity net of the Sion trend: {(mL-mS)/LNR:.3f} (SE {np.sqrt(seL**2+seS**2)/LNR:.3f})")
print(f"Raw Lausanne car-user elasticity, for comparison: {C1.loc[('Overall','All car users'), 'Elasticity']:.3f}")

# %% [markdown]
#
#Estimate comparison:
#The four regression specifications in Table C2 produce increasingly negative intensive-margin elasticities, moving from -0.077 in the Lausanne-only model to -0.114 when Sion is included and $-$0.142 after adding controls. The interaction model gives a slightly smaller elasticity of -0.132. These differences indicate that the estimated response depends on the comparison group and the characteristics included in the model.
#
#An important consideration is selection into the car-user sample. In Lausanne, 351 employees continued driving in both years, while 80 stopped driving. No employees switched from non-car to car commuting. Consequently, the 2025 car-user sample consists entirely of employees who were already driving in 2024.
#
#The comparison between stayers and leavers reveals substantial compositional differences. Employees who stopped driving had driven fewer days in 2024 (3.07 versus 3.73 days per week), lived closer to the workplace (7.00 versus 11.12 km), had lower incomes (about CHF 92,280 versus CHF 101,670), and had fewer children on average (0.54 versus 0.97). They also had significantly better transit accessibility. Since less frequent drivers were more likely to leave the sample, this selection makes the raw intensive-margin response appear smaller.
#
#A within-person comparison of stayers helps account for this selection. The estimated elasticity is -0.128 in Lausanne and $-$0.161 after adjusting for the trend among Sion stayers, compared with the raw estimate of -0.062. However, these estimates should also be interpreted cautiously: driving days are capped at five per week, limiting the observed reductions for employees already driving five days.

# %% [markdown]
# 4. Verify the decomposition using mutually consistent definitions and samples:
#
# ε_total = ε_extensive + ε_intensive.
#
# State which margin accounts for most of the total change.
#
# **Required output**: Table C3 reporting the extensive, intensive, and total elasticities, together with the underlying means used in the calculation.

# %%
def decomposition(dfx, site="Lausanne"):
    """All three elasticities are log changes divided by the log fee change, on the same employees."""
    L = dfx[dfx["site"] == site]
    share = L.groupby("year")["car_user"].mean()                                   # car share
    dpu = L[L["car_user"]].groupby("year")["car_days_per_week"].mean()            # days per car user
    dpe = L.groupby("year")["car_days_per_week"].mean()                           # car days per employee (non-car = 0)
    lr = lambda s: np.log(s[2025] / s[2024])
    return {"share": share, "dpu": dpu, "dpe": dpe,
            "e_ext": lr(share) / LNR, "e_int": lr(dpu) / LNR, "e_tot": lr(dpe) / LNR}

D = decomposition(df)
# days per employee = car share x days per car user, so the identity holds exactly in logs
assert abs(D["e_ext"] + D["e_int"] - D["e_tot"]) < 1e-9
print({k: round(D[k], 3) for k in ["e_ext", "e_int", "e_tot"]})
print("share of the total change:", {k: f"{100*D[k]/D['e_tot']:.0f}%" for k in ["e_ext", "e_int"]})

# %%
# Table C3
def row(label, s, scale=1, f="{:.2f}", e=None, share=None):
    return {"2024": f.format(s[2024] * scale), "2025": f.format(s[2025] * scale),
            "ln(2025/2024)": f"{np.log(s[2025] / s[2024]):.3f}".replace("-", "−"),
            "Elasticity": "" if e is None else f"{e:.3f}".replace("-", "−"),
            "Share of total": "" if share is None else f"{share:.0f}%"}

C3 = pd.DataFrame({
    "Extensive: car share (%)":            row("", D["share"], 100, "{:.1f}", D["e_ext"], 100 * D["e_ext"] / D["e_tot"]),
    "Intensive: days per car user":        row("", D["dpu"], 1, "{:.2f}", D["e_int"], 100 * D["e_int"] / D["e_tot"]),
    "Total: car days per employee":        row("", D["dpe"], 1, "{:.2f}", D["e_tot"], 100),
}).T
C3.loc["Extensive + intensive"] = ["", "", "", f"{D['e_ext'] + D['e_int']:.3f}".replace("-", "−"), ""]
print(C3)
booktabs(C3, "Table C3: Decomposition of the total elasticity, Lausanne",
         "table_C3.png", col_w=[1.4, 1.4, 1.9, 1.6, 1.8], label_w=3.9, row_h=0.45, header_h=0.5, rule_after=(3,))
print("Notes: all elasticities = ln(2025 / 2024) / ln(fee ratio) on the same Lausanne employees; "
      "car days per employee = car share × days per car user (non-car commuters count as 0 days).")

# %%
# robustness: the three ways of handling the implausible 7.4-day value
rob = {}
for rule in ["keep", "cap", "drop"]:
    Dx = decomposition(prepare(raw, rule))
    rob[rule] = {"extensive": Dx["e_ext"], "intensive": Dx["e_int"], "total": Dx["e_tot"],
                 "intensive share of total (%)": 100 * Dx["e_int"] / Dx["e_tot"]}
print(pd.DataFrame(rob).T.round(3))

# %% [markdown]
# # Interpretation of Table C3: 
#
# The decomposition gives an extensive elasticity of -0.296 and an intensive elasticity of -0.062, resulting in a total elasticity of -0.358. The extensive margin accounts for 83% of the total response, indicating that changing commuting modes drives most of the reduction in car use. The identity holds exactly because all elasticities use the same employees and definitions: car days per employee equal the car share multiplied by days per car user. Results are not sensitive to the implausible 7.4-day value, with total elasticities ranging from -0.355 to -0.362.



# ======================================================================================
# PART D: 2026 TARIFF SCENARIOS
# ======================================================================================

# %% [markdown]
# **Part D - 2026 tariff scenarios**
#
# Goal: forecast car share, days driven per car user, total car days per employee and annual parking revenue at daily fees of **CHF 5, 6, 8 and 10**, starting from the 2025 situation at CHF 4.
#
# Approach: every forecast starts from the Lausanne 2025 baseline and applies a constant-elasticity rule, separately for the extensive margin (car share) and the intensive margin (days per car user). The elasticities come from Parts B and C (Tables B3(c) and C2(c)), re-estimated below with the same sample, controls and clustering.
#
# Decisions to state in the report:
# * **Site:** Lausanne only (the only site where the fee changed, so the only site with an estimated response). Sion stays at CHF 2 and is not forecast.
# * **Days rule:** the one implausible value (7.4 days) is capped at 5, as in Part C.
# * **Central elasticities:** from the specification with Sion as comparison site and controls (B3(c), C2(c)).
# * **Recommended tariff:** CHF 6 with a CHF 1 discount (CHF 5) for low-income employees who also have low transit access or 2+ children (Section 6).

# %%
# packages

DATA_PATH = "parking_data_clean.csv"
TRANSIT_PATH = "transit_access.csv"

WEEKS = 46                      # working weeks per year (project guidelines)
BASE_FEE = 4.0                  # 2025 fee at Lausanne
TARIFFS = [4, 5, 6, 8, 10]      # CHF per day; 4 = 2025 baseline
LN2 = np.log(2)

raw = pd.read_csv(DATA_PATH)
ta = pd.read_csv(TRANSIT_PATH)

# same merge and days rule as Part C
df = (raw.drop(columns=["transit_group", "transit_score"], errors="ignore")
         .merge(ta[["home_commune", "site", "transit_score", "transit_group"]],
                on=["home_commune", "site"], how="left", validate="m:1"))
df.loc[df["car_days_per_week"] > 5, "car_days_per_week"] = 5.0      # one value of 7.4 capped at 5
df["car_user"] = df["car_days_per_week"] > 0
assert df["transit_group"].notna().all(), "some communes are missing from transit_access.csv"
print("rows:", len(df), "| car-user rows:", int(df["car_user"].sum()))

# %%
# table helpers (same look as Tables B1-B3 and C1-C3)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"]})

def booktabs(t, title, fname, note="", col_w=1.7, label_w=1.6, row_h=0.4, header_h=0.8,
             header_fs=10, body_fs=11):
    n_rows, n_cols = t.shape
    widths = [col_w] * n_cols if np.isscalar(col_w) else list(col_w)
    xs = label_w + np.concatenate([[0], np.cumsum(widths)])
    width = xs[-1]
    height = header_h + row_h * n_rows + 1.2
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.6; body_top = top - header_h; bottom = body_top - row_h * n_rows
    for j, c in enumerate(t.columns):
        ax.text((xs[j] + xs[j+1]) / 2, top - header_h / 2, c, ha="center", va="center",
                weight="bold", fontsize=header_fs, linespacing=1.1)
    for i, (lab, row) in enumerate(t.iterrows()):
        y = body_top - row_h * (i + 0.5)
        ax.text(0.1, y, lab, ha="left", va="center", fontsize=body_fs)
        for j, v in enumerate(row):
            ax.text((xs[j] + xs[j+1]) / 2, y, str(v), ha="center", va="center", fontsize=body_fs)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(body_top, 0, width, color="black", lw=0.7)
    ax.hlines(bottom, 0, width, color="black", lw=1.6)
    ax.text(width / 2, height - 0.2, title, ha="center", va="center", fontsize=12, weight="bold")
    if note:
        ax.text(0, bottom - 0.2, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

def booktabs_panels(panels, headers, title, note, fname, label_w=3.2, col_w=1.35, row_h=0.36):
    """panels: dict panel_name -> DataFrame of strings (rows = scenarios, columns = tariffs)."""
    rows = []
    for p, tab in panels.items():
        rows.append(("panel", p, None))
        for lab, r in tab.iterrows():
            rows.append(("row", lab, list(r.values)))
    n_cols = len(headers)
    n_hdr = 1.4 * row_h
    width = label_w + col_w * n_cols
    height = n_hdr + row_h * len(rows) + 1.6
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.7
    xc = lambda j: label_w + col_w * (j + 0.5)
    ax.text(width / 2, height - 0.25, title, ha="center", va="center", fontsize=12, weight="bold")
    for j, h in enumerate(headers):
        ax.text(xc(j), top - n_hdr / 2, h, ha="center", va="center", weight="bold", fontsize=10)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(top - n_hdr, 0, width, color="black", lw=0.7)
    y = top - n_hdr
    for k, (kind, label, vals) in enumerate(rows):
        yc = y - row_h / 2
        if kind == "panel":
            if k > 0:
                ax.hlines(y, 0, width, color="black", lw=0.4)
            ax.text(0.05, yc, label, ha="left", va="center", fontsize=10, style="italic", weight="bold")
        else:
            ax.text(0.3, yc, label, ha="left", va="center", fontsize=10)
            for j, v in enumerate(vals):
                ax.text(xc(j), yc, v, ha="center", va="center", fontsize=10)
        y -= row_h
    ax.hlines(y, 0, width, color="black", lw=1.6)
    ax.text(0, y - 0.3, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=600, bbox_inches="tight")
    show()

# %% [markdown]
# **1. Baseline: Lausanne 2025 at CHF 4**
#
# All forecasts are measured from here. Car share is the mean of the 0/1 indicator `car_user`; days per car user is the mean of `car_days_per_week` among car users only; car days per employee is the mean over all employees (non-drivers count as 0 days). Car days per employee = car share x days per car user.

# %%
L25 = df[(df["site"] == "Lausanne") & (df["year"] == 2025)]
N = len(L25)
share0 = L25["car_user"].mean()                                         # car share
dpu0 = L25.loc[L25["car_user"], "car_days_per_week"].mean()            # days per car user
dpe0 = L25["car_days_per_week"].mean()                                  # car days per employee
rev0 = BASE_FEE * WEEKS * dpe0 * N                                      # annual revenue (CHF)

assert abs(share0 * dpu0 - dpe0) < 1e-9
print(f"N = {N}")
print(f"car share         = {100*share0:.1f} %")
print(f"days per car user = {dpu0:.2f}")
print(f"car days per empl.= {dpe0:.2f}")
print(f"annual revenue    = CHF {rev0:,.0f}")

# %% [markdown]
# **2. Elasticities: where they come from**
#
# * **Extensive margin.** Table B3(c) is a linear probability model, `uses_car ~ log(fee) + site + year + controls`. Its coefficient `b` is the change in the *probability* of driving per unit of log fee. Doubling the fee changes the car share by `b x ln 2` (in percentage points: 100 x b x ln 2). To turn this into an elasticity we compare the observed 2025 share with the share that would have prevailed *without* the fee increase (observed share minus `b x ln 2`; `b` is negative). The elasticity is the log ratio of the two shares divided by ln 2. This conversion is our own step; B3 does not report an elasticity.
# * **Intensive margin.** Table C2(c) regresses `log(car days)` on `log(fee)` among car users, so its coefficient is already an elasticity.
# * **Raw values.** Tables B2 and C1 give the plain Lausanne before-after elasticities (no comparison site, no controls). They are used as an alternative in the sensitivity check.

# %%
def fit(formula, data):
    # cluster by employee: each person appears in two years (same as Parts B and C)
    return smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": data["employee_id"]})

df["log_fee"] = np.log(df["parking_fee_chf"])
df["log_inc"] = np.log(df["gross_income_chf"])
need = ["uses_car", "log_fee", "site", "year", "transit_score", "log_inc",
        "n_children", "distance_km", "age", "gender", "fte"]               # same list as Table B3
d = df.dropna(subset=need).copy()                                          # Part B estimation sample

d["inc10k_c"] = d["gross_income_chf"] / 1e4 - (d["gross_income_chf"] / 1e4).mean()
d["score_c"] = d["transit_score"] - d["transit_score"].mean()
d["kid1"] = (d["n_children"] == 1).astype(int)                            # reference: 0 children
d["kid2"] = (d["n_children"] == 2).astype(int)
ctrl = "score_c + inc10k_c + kid1 + kid2 + distance_km + age + C(gender) + fte"

# extensive margin: Table B3(c)
m_ext = fit(f"uses_car ~ log_fee + C(site) + C(year) + {ctrl}", d)
b, se_b = m_ext.params["log_fee"], m_ext.bse["log_fee"]

# intensive margin: Table C2(c)  (car users only; coefficient = elasticity)
dc = d[d["car_user"]].copy()
dc["log_days"] = np.log(dc["car_days_per_week"])
m_int = fit(f"log_days ~ log_fee + C(site) + C(year) + {ctrl}", dc)
e_int_c, se_int = m_int.params["log_fee"], m_int.bse["log_fee"]

def ext_elasticity(coef):
    """Elasticity of the car share implied by a LPM coefficient on log(fee)."""
    share_without_rise = share0 - coef * LN2          # 2025 car share if the fee had stayed at CHF 2
    return np.log(share0 / share_without_rise) / LN2

e_ext_c = ext_elasticity(b)

# raw before-after elasticities (Tables B2 and C1)
L24 = df[(df["site"] == "Lausanne") & (df["year"] == 2024)]
e_ext_raw = np.log(share0 / L24["car_user"].mean()) / LN2
e_int_raw = np.log(dpu0 / L24.loc[L24["car_user"], "car_days_per_week"].mean()) / LN2

print(f"B3(c): coefficient on log(fee) = {b:.3f} (SE {se_b:.3f}) -> doubling = {100*b*LN2:.1f} pp")
print(f"       share without the rise = {100*(share0 - b*LN2):.1f} %  -> extensive elasticity = {e_ext_c:.3f}")
print(f"C2(c): intensive elasticity    = {e_int_c:.3f} (SE {se_int:.3f})")
print(f"raw B2 / C1 elasticities       = {e_ext_raw:.3f} / {e_int_raw:.3f}")
print(f"total elasticity (central)     = {e_ext_c + e_int_c:.3f}")

# %% [markdown]
# **Choice of central elasticities**
#
# The central forecast uses the extensive elasticity implied by Table B3(c) (about -0.38) and the intensive elasticity from Table C2(c) (about -0.14).
# Reasons:
#
# (i) both come from the specification that uses Sion as a comparison site, so the general rise in car use between 2024 and 2025 (visible in Sion, where the fee did not change) is not mistaken for part of the policy effect;
#
# (ii) the raw before-after values (-0.30 and -0.06) are too small for exactly this reason, and the raw intensive value is also biased towards zero by composition: the employees who stopped driving were occasional drivers (about 3.1 days vs 3.7 days for those who kept driving), so the remaining car users drive more on average;
#
# (iii) the within-person estimate for stayers in Part C (-0.16 net of the Sion trend) is close to the C2(c) value. The regression controls only for observed characteristics, so selection is accounted for only partly.

# %% [markdown]
# **3. Scenario engine and Table D1**
#
# For a new fee `p` the ratio `r = p / 4` says how many times the 2025 fee it is. With constant elasticities:
#
# * car share(p) = car share(4) x r^(e_ext)
# * days per car user(p) = days per car user(4) x r^(e_int)
# * car days per employee(p) = car share(p) x days per car user(p)
# * annual revenue(p) = p x 46 weeks x car days per employee(p) x N
#
# Revenue depends on total car days, not on the car share alone.

# %%
def scenario(p, e_ext=None, e_int=None, lpm_b=None):
    """Forecast at daily fee p from the 2025 baseline.
    Constant elasticities by default; if lpm_b is given the car share follows the linear
    probability form share0 + lpm_b * ln(p/4) (floored at 0) instead."""
    r = p / BASE_FEE
    share = max(share0 + lpm_b * np.log(r), 0.0) if lpm_b is not None else share0 * r ** e_ext
    dpu = dpu0 * r ** e_int
    dpe = share * dpu
    return {"fee": p, "share": share, "dpu": dpu, "dpe": dpe, "revenue": p * WEEKS * dpe * N}

central = pd.DataFrame([scenario(p, e_ext=e_ext_c, e_int=e_int_c) for p in TARIFFS])

# checks: the baseline row reproduces 2025, and the decomposition identity holds
assert abs(central.loc[0, "revenue"] - rev0) < 1e-6
assert abs(central.loc[0, "share"] - share0) < 1e-12
print(central.round(3))

# %%
# Table D1 (central forecast)
D1 = pd.DataFrame({
    "Car share\n(%)": central["share"].map(lambda v: f"{100*v:.1f}"),
    "Days per\ncar user": central["dpu"].map(lambda v: f"{v:.2f}"),
    "Car days per\nemployee": central["dpe"].map(lambda v: f"{v:.2f}"),
    "Annual revenue\n(CHF)": central["revenue"].map(lambda v: f"{v:,.0f}"),
    "Revenue vs.\nCHF 4 (%)": (100 * (central["revenue"] / rev0 - 1)).map(lambda v: "0" if abs(v) < 0.5 else f"{v:+.0f}"),
})
D1.index = [f"CHF {p}" + (" (2025)" if p == 4 else "") for p in TARIFFS]

note = (f"Notes: Lausanne, N = {N} employees; per-week quantities, revenue for {WEEKS} working weeks. CHF 4 = 2025 baseline.\n"
        f"Constant elasticities: extensive {e_ext_c:.2f} (converted from the log(fee) coefficient in Table B3(c)), intensive {e_int_c:.2f} (Table C2(c)); total {e_ext_c+e_int_c:.2f}.\n"
        "Car days per employee = car share x days per car user (non-drivers count as 0). Observed fees: CHF 2 and 4 only; forecasts are credible up to CHF 6.")
booktabs(D1, "Table D1: Forecast outcomes by daily parking fee, Lausanne", "table_D1.png", note=note,
         col_w=[1.5, 1.5, 1.7, 1.9, 1.7], label_w=1.7, row_h=0.45)

# %% [markdown]
# **Comment (D1)**
#
# The central forecast combines two reactions to a higher fee. The extensive elasticity (−0.38) is converted from the log(fee) coefficient of −0.188 in Table B3(c); the intensive elasticity (−0.14) is the coefficient (= elasticity) in Table C2(c). A doubling of the fee therefore lowers the car share by about 23% and the days per car user by about 9%, and the total elasticity is about −0.52.
#
# At CHF 6 the car share falls from 43.9% to 37.7%, and days per car user fall only slightly (3.45 to 3.26). Total car days per employee fall by about 19%. At CHF 10 the car share is 31.1% and car days fall by about 38%.
#
# Revenue rises at every tariff. Because the total elasticity is smaller than 1 in absolute value, the revenue elasticity (1 + total elasticity) is about +0.48: at CHF 6, revenue is about 22% higher than at CHF 4, even though car use falls. The tariff with the highest revenue is therefore not automatically the best choice (see Part F).

# %% [markdown]
# **4. Sensitivity check**
#
# Five variants of the same forecast:
# * **Central** as above.
# * **Weak / strong response:** both elasticities at the ends of their 95% confidence interval (coefficient +/- 1.96 standard errors, clustered by employee). This captures statistical uncertainty only.
# * **Lausanne-only (raw B2/C1):** the plain before-after elasticities, without the comparison site.
# * **Linear-in-log share (LPM):** the car share follows the linear probability model of Table B3(c) directly (a fixed number of percentage points per unit of log fee), instead of a constant elasticity. This tests whether the functional form matters.

# %%
e_ext_strong = ext_elasticity(b - 1.96 * se_b)       # stronger response
e_ext_weak = ext_elasticity(b + 1.96 * se_b)         # weaker response
SC = {
    "Central": dict(e_ext=e_ext_c, e_int=e_int_c),
    "Weak response (95% CI)": dict(e_ext=e_ext_weak, e_int=e_int_c + 1.96 * se_int),
    "Strong response (95% CI)": dict(e_ext=e_ext_strong, e_int=e_int_c - 1.96 * se_int),
    "Lausanne-only (raw B2/C1)": dict(e_ext=e_ext_raw, e_int=e_int_raw),
    "Linear-in-log share (LPM)": dict(lpm_b=b, e_int=e_int_c),
}
res = pd.concat([pd.DataFrame([scenario(p, **kw) for p in TARIFFS]).assign(scenario=name)
                 for name, kw in SC.items()], ignore_index=True)

for name, kw in SC.items():
    print(f"{name:28s}", {k: round(float(v), 3) for k, v in kw.items()})

def wide(col, scale, fmt):
    w = res.pivot(index="scenario", columns="fee", values=col).loc[list(SC.keys())] * scale
    w = w.map(lambda v: fmt.format(v))
    w.columns = [f"CHF {c}" for c in w.columns]
    w.index.name = None
    return w

panels = {"Car share (%)": wide("share", 100, "{:.1f}"),
          "Car days per employee": wide("dpe", 1, "{:.2f}"),
          "Annual revenue (CHF 1,000)": wide("revenue", 1e-3, "{:,.0f}")}

note = ("Notes: Lausanne, N = 800. Weak/strong response: both elasticities at the ends of their 95% confidence interval\n"
        "(clustered standard errors; statistical uncertainty only). LPM: car share = share(4) + b x ln(p/4) with b from Table B3(c).")
booktabs_panels(panels, [f"CHF {p}" for p in TARIFFS], "Table D2: Sensitivity of the forecast to the elasticity assumption",
                note, "table_D2.png")

# %% [markdown]
# **Comment (D2)**
#
# Up to CHF 6 all variants lie close together: the car share is between 36% and 39%, car days fall by about 13% to 23%, and revenue is between CHF 258,000 and CHF 289,000. The spread widens quickly beyond that. At CHF 8 the car share ranges from about 31% to 36% and revenue from about CHF 284,000 to 348,000. At CHF 10 the car share ranges from about 27% (LPM form) to about 33% (weak response and raw elasticities), and revenue from about CHF 297,000 to 402,000.
#
# Two things drive this: the size of the elasticity, and the functional form (a constant elasticity predicts a flatter decline in the car share at high fees than the linear-in-log form).
#
# Conclusion: for CHF 5-6 the forecast is robust; for CHF 8-10 the choice of assumption matters more than the point estimate.

# %% [markdown]
# **5. Figure D1**
#
# Left: total car use (car days per employee per week). Right: annual revenue. The line is the central forecast, the grey band is the 95% confidence range of the elasticities (weak to strong response), and the dashed line is the linear-in-log alternative.

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
cen = res[res["scenario"] == "Central"]
lo = res[res["scenario"] == "Weak response (95% CI)"]
hi = res[res["scenario"] == "Strong response (95% CI)"]
alt = res[res["scenario"] == "Linear-in-log share (LPM)"]
for a, col, ylab in [(ax[0], "dpe", "Car days per employee per week"),
                     (ax[1], "revenue", "Annual parking revenue (CHF 1,000)")]:
    sc = 1e-3 if col == "revenue" else 1
    a.fill_between(cen["fee"], lo[col].values * sc, hi[col].values * sc, color="0.85", label="95% CI of elasticities")
    a.plot(cen["fee"], cen[col] * sc, "o-", color="black", label="Central")
    a.plot(alt["fee"], alt[col] * sc, "s--", color="0.4", ms=4, label="Linear-in-log share (LPM)")
    a.axvline(6, color="0.5", lw=0.7, ls=":", label="End of credible range (CHF 6)")
    a.set_xticks(TARIFFS); a.set_xlabel("Daily parking fee (CHF)"); a.set_ylabel(ylab)
    a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Behaviour: total car use", fontsize=10)
ax[1].set_title("Revenue", fontsize=10)
fig.text(0.5, -0.04, "Lausanne, 2025 baseline CHF 4 (N=800). Observed fees: CHF 2 and 4 only. Credible range up to CHF 6 (1.5x the highest observed fee);\n"
         "CHF 8 is indicative only and CHF 10 lies outside the evidence.",
         ha="center", fontsize=8)
fig.suptitle("Figure D1: Effect of the parking fee on car use and revenue, Lausanne",
             fontsize=12, weight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figure_D1.png", dpi=300, bbox_inches="tight")
show()

# %% [markdown]
# **6. Two-tier tariff (CHF 6 / CHF 5 with discount)**
#
# Team decision: the standard fee is CHF 6. Because a flat fee is regressive, employees in vulnerable groups get a discount of CHF 1 (they pay CHF 5). Eligible are employees at Lausanne with **low income** who also (a) have **low transit access** or (b) have **2 or more children**.
#
# Assumptions for the calculation:
# * Everyone who is eligible claims the discount (upper bound for the cost of the discount).
# * Eligibility is defined on the 2025 Lausanne workforce. Income is the 2024 gross income; "low" = lowest tercile of the pooled 2024 sample (same rule as in Part B). Low transit = `transit_group == "Low"` (Part A).
# * Each group starts from its **own** 2025 baseline (car share, days per car user) and responds with the same central elasticities as in Table D1 (extensive -0.38, intensive -0.14).
# * "2+ children" is coded as `n_children >= 2`, because the data top out at 2 children.
# * The four employees without income information are treated as not low-income and therefore not eligible; none of them drives a car, so this does not affect the results.

# %%
# eligibility (Lausanne, 2025 workforce)
d24 = df[df["year"] == 2024].set_index("employee_id")
d25 = df[df["year"] == 2025].set_index("employee_id")
emp = d25[["site", "car_user", "car_days_per_week", "n_children", "transit_group"]].copy()
emp["income24"] = d24["gross_income_chf"]
cut = d24["gross_income_chf"].quantile(1/3)                 # pooled 2024 tercile cutoff (as in Part B)
emp["low_inc"] = emp["income24"] <= cut
emp["low_tr"] = emp["transit_group"] == "Low"
emp["both"] = emp["low_inc"] & emp["low_tr"]                 # low transit AND low income
emp["kids2"] = emp["n_children"] >= 2                        # 2+ children
emp["eligible"] = emp["low_inc"] & (emp["low_tr"] | emp["kids2"])   # low income AND (low transit OR 2+ children)
LA = emp[emp["site"] == "Lausanne"]
assert len(LA) == N

print(f"income cut-off (tercile): CHF {cut:,.0f}")
print(f"low income & low transit : {(LA['low_inc'] & LA['low_tr']).sum()}")
print(f"low income & 2+ children : {(LA['low_inc'] & LA['kids2']).sum()}")
print(f"overlap                  : {(LA['low_inc'] & LA['low_tr'] & LA['kids2']).sum()}")
print(f"eligible in total        : {LA['eligible'].sum()} of {len(LA)}")

def group_forecast(sub, fee):
    """Forecast for a group that pays `fee` (own 2025 baseline at CHF 4, central elasticities)."""
    n = len(sub)
    s0 = sub["car_user"].mean()
    u0 = sub.loc[sub["car_user"], "car_days_per_week"].mean()
    r = fee / BASE_FEE
    s, u = s0 * r ** e_ext_c, u0 * r ** e_int_c
    return {"N": n, "fee": fee, "share0": s0, "dpu0": u0, "dpe0": s0 * u0,
            "share": s, "dpu": u, "dpe": s * u,
            "rev0": BASE_FEE * WEEKS * s0 * u0 * n, "rev": fee * WEEKS * s * u * n}

T = pd.DataFrame({
    "Eligible (CHF 5)": group_forecast(LA[LA["eligible"]], 5),
    "Not eligible (CHF 6)": group_forecast(LA[~LA["eligible"]], 6),
}).T

# total of the two-tier tariff: weighted by number of employees
tot = {"N": T["N"].sum(), "fee": np.nan, "rev0": T["rev0"].sum(), "rev": T["rev"].sum()}
for c in ["share0", "share", "dpe0", "dpe"]:
    tot[c] = (T[c] * T["N"]).sum() / T["N"].sum()
tot["dpu0"], tot["dpu"] = tot["dpe0"] / tot["share0"], tot["dpe"] / tot["share"]
T.loc["Two-tier total"] = pd.Series(tot)
T.loc["Uniform CHF 6 (comparison)"] = pd.Series(group_forecast(LA, 6))

# checks: all employees together reproduce the Table D1 baseline; uniform CHF 6 = Table D1 row
assert abs(T.loc["Two-tier total", "rev0"] - rev0) < 1e-6
assert abs(T.loc["Uniform CHF 6 (comparison)", "rev"] - central.loc[central["fee"] == 6, "revenue"].iloc[0]) < 1e-6

# key effects versus 2025 (CHF 4)
for k in T.index:
    r = T.loc[k]
    print(f"{k:28s} car days {100*(r['dpe']/r['dpe0']-1):+5.1f}%   car share {100*(r['share']-r['share0']):+5.1f} pp   "
          f"revenue {r['rev']-r['rev0']:+9,.0f} CHF")

# %%
# Table D3
def pct(a, b): return f"{100*(a/b-1):+.1f}"
D3 = pd.DataFrame({
    "N": T["N"].map(lambda v: f"{v:.0f}"),
    "Car share (%)\n2025 -> new": [f"{100*r.share0:.1f} -> {100*r.share:.1f}" for r in T.itertuples()],
    "Days per car user\n2025 -> new": [f"{r.dpu0:.2f} -> {r.dpu:.2f}" for r in T.itertuples()],
    "Car days\nvs. 2025 (%)": [pct(r.dpe, r.dpe0) for r in T.itertuples()],
    "Revenue (CHF)\nnew": [f"{r.rev:,.0f}" for r in T.itertuples()],
    "Revenue vs.\n2025 (CHF)": [f"{r.rev - r.rev0:+,.0f}" for r in T.itertuples()],
})
note = ("Notes: Lausanne, 2025 baseline at CHF 4. Eligible = low income AND (low transit OR 2+ children); all eligible employees claim the CHF 1 discount.\n"
        f"Each group starts from its own 2025 car share and days per car user; central elasticities ({e_ext_c:.2f} extensive, {e_int_c:.2f} intensive).")
booktabs(D3, "Table D3: Two-tier tariff (CHF 6, discounted CHF 5) vs. uniform CHF 6", "table_D3.png", note=note,
         col_w=[0.9, 2.2, 2.2, 1.6, 1.7, 1.7], label_w=2.9, row_h=0.45, header_fs=9.5, body_fs=10)

# %% [markdown]
# **Comment (D3)**
#
# With the discount, total car use in Lausanne falls by about 18% instead of about 19% under a uniform CHF 6, and the car share falls from 43.9% to about 38.0% instead of 37.7%. Annual revenue rises by about CHF 45,000 instead of about CHF 48,000. The discount therefore costs about CHF 3,000 of revenue per year and about 1 percentage point of the reduction in car use. The eligible group is small (84 of 800 employees, about 10.5%): 71 qualify through "low income AND 2+ children" and 24 through "low income AND low transit" (11 meet both). Under the 95% confidence intervals of both elasticities, car days fall by 14% to 21%. Because we assume that every eligible employee claims the discount, these figures are the upper bound for the cost of the discount.

# %% [markdown]
# **7. Alternative tariffs and Table 1 for the memo**
#
# The next cell compares the recommended two-tier tariff (CHF 6 / 5) with flat fees and with the alternative in which others pay CHF 5 and eligible employees stay at CHF 4. The printed table (D4) includes the 95% range of the elasticities and is the source for the alternatives section of the memo. The cell after it builds Table 1 of the memo (flat CHF 5, 6 and 8 and the recommended tariff; the alternative is discussed in its own section) and saves it as `table_D4.png`.

# %%
# Alternative tariffs: others pay CHF 5 (eligible stay at CHF 4) vs. recommended CHF 6/5 vs. flat fees
SCEN = {"central": (e_ext_c, e_int_c), "weak": (e_ext_weak, e_int_c + 1.96 * se_int),
        "strong": (e_ext_strong, e_int_c - 1.96 * se_int)}

def tariff_effect(fee_elig, fee_other, e_ext, e_int):
    """Lausanne total for a tariff with one fee for eligible and one for all others (own 2025 baselines)."""
    out = []
    for sub, fee in [(LA[LA["eligible"]], fee_elig), (LA[~LA["eligible"]], fee_other)]:
        s0 = sub["car_user"].mean(); u0 = sub.loc[sub["car_user"], "car_days_per_week"].mean(); r = fee / BASE_FEE
        s, u = s0 * r ** e_ext, u0 * r ** e_int
        out.append((len(sub), s0, s0 * u0, s, s * u, BASE_FEE * WEEKS * s0 * u0 * len(sub), fee * WEEKS * s * u * len(sub)))
    n = sum(o[0] for o in out)
    w = lambda i: sum(o[0] * o[i] for o in out) / n
    return {"share0": w(1), "share": w(3), "dpe0": w(2), "dpe": w(4), "dpe_chg": 100 * (w(4) / w(2) - 1),
            "rev": sum(o[6] for o in out), "extra": sum(o[6] - o[5] for o in out)}

TAR = {"Recommended (others 6, eligible 5)": (5, 6),
       "Alternative (others 5, eligible 4)": (4, 5),
       "Flat CHF 5": (5, 5), "Flat CHF 6": (6, 6), "Flat CHF 8": (8, 8)}
rows, NUM = {}, {}
for name, (fe, fo) in TAR.items():
    c = tariff_effect(fe, fo, *SCEN["central"]); NUM[name] = c
    lo = tariff_effect(fe, fo, *SCEN["weak"])["dpe_chg"]; hi = tariff_effect(fe, fo, *SCEN["strong"])["dpe_chg"]
    rows[name] = {"Car share (%)\n2025 -> new": f"{100*c['share0']:.1f} -> {100*c['share']:.1f}",
                  "Car days per week\n2025 -> new": f"{c['dpe0']:.2f} -> {c['dpe']:.2f}",
                  "Car days\nvs. 2025 (%)": f"{c['dpe_chg']:+.1f}",
                  "95% range\ncar days (%)": f"{hi:+.1f} to {lo:+.1f}",
                  "Revenue vs.\n2025 (CHF)": f"{c['extra']:+,.0f}"}
D4 = pd.DataFrame(rows).T
print(D4.to_string())

# %%
# Table 1 for the memo: tariff options compared (the alternative 5/4 is discussed in its own section)
order = [("Flat CHF 5", "Flat CHF 5"), ("Flat CHF 6", "Flat CHF 6"), ("Flat CHF 8", "Flat CHF 8"),
         ("Recommended (others 6, eligible 5)", "Recommended: CHF 6 / 5")]
M = pd.DataFrame({
    "Car days per employee\nand week (2025 -> new)": [f"{NUM[k]['dpe0']:.2f} -> {NUM[k]['dpe']:.2f} ({NUM[k]['dpe_chg']:+.1f}%)" for k, _ in order],
    "Car share (%)\n2025 -> new": [f"{100*NUM[k]['share0']:.1f} -> {100*NUM[k]['share']:.1f}" for k, _ in order],
    "Revenue vs.\n2025 (CHF)": [f"{NUM[k]['extra']:+,.0f}" for k, _ in order]},
    index=[lab for _, lab in order])
print(M.to_string())
note = "Notes: Lausanne, 800 employees, 46 working weeks, baseline CHF 4 (2025). Central elasticities; all eligible employees are assumed to claim the discount."
booktabs(M, "Memo Table 1: Tariff options compared (central forecast, Lausanne)", "table_D4.png", note=note,
         col_w=[2.6, 1.8, 1.7], label_w=3.2, row_h=0.45, header_fs=9.5, body_fs=10)

# %%
# First-year (2026) revenue of the recommended tariff (CHF 6 / 5), with the 2-month implementation period
# Assumption: the fee stays at CHF 4 until 1 March 2026 and the new tariff applies for the remaining 10 of 12 months.
# Working weeks are assumed to be spread evenly over the year, and employees react fully from 1 March.
MONTHS_OLD, MONTHS_NEW = 2, 10
rec = NUM["Recommended (others 6, eligible 5)"]

rev_old_year = BASE_FEE * WEEKS * rec["dpe0"] * N          # full year at CHF 4 (2025 baseline)
rev_new_year = rec["rev"]                                  # full year at the new tariff (steady state)

rev_2026 = rev_old_year * MONTHS_OLD / 12 + rev_new_year * MONTHS_NEW / 12
extra_2026 = rev_2026 - rev_old_year                       # = steady-state extra x 10/12

print(f"Full year at CHF 4 (baseline)            : CHF {rev_old_year:>9,.0f}")
print(f"Full year at the new tariff (steady state): CHF {rev_new_year:>9,.0f}  ({rec['extra']:+,.0f})")
print(f"2026: 2 months at CHF 4 + 10 months new   : CHF {rev_2026:>9,.0f}")
print(f"Extra revenue in 2026 vs. baseline        : CHF {extra_2026:>9,.0f}  ({MONTHS_NEW}/12 of the annual effect)")

# %% [markdown]
# **Assumptions, credible range and main risk**
#
# **Assumptions.** The forecast assumes constant elasticities estimated from a single fee increase (CHF 2 to 4) in one year, that employees respond only to the fee (no other mobility policy changes, as stated in the case), that the 2025 Lausanne workforce and its composition stay as observed, and that the intensive and extensive margins combine multiplicatively. The central elasticities come from the specification with Sion as comparison site. Converting the extensive coefficient into an elasticity assumes that, without the fee increase, Lausanne would have followed the trend observed in Sion (a rise in car share of about 3 percentage points between 2024 and 2025). This cannot be tested with only two years of data; the raw Lausanne-only elasticities are therefore shown as a sensitivity check (Table D2).
#
# **Two-tier tariff (Table D3).** The scenario with a standard fee of CHF 6 and a discounted fee of CHF 5 assumes that (i) every eligible employee claims the discount, so the figures are an upper bound for the cost of the discount; (ii) eligibility is defined on the 2025 Lausanne workforce as low income AND (low transit access OR 2 or more children), with low income meaning the lowest tercile of the pooled 2024 gross income (as in Part B) and low transit access as defined in Part A; (iii) each group starts from its own 2025 car share and days per car user and responds with the same central elasticities as the whole workforce, since separate estimates for a group of only 84 employees would be too imprecise. This is supported by the data: between 2024 and 2025 the car share of the eligible group fell by 10.7 percentage points and that of the other employees by 9.9 points. Even if the eligible group responded only half as strongly, total car days would fall by about 17% instead of 18%; and (iv) the four employees without income information are classified as not low-income and therefore not eligible, which does not affect the results because none of them drives a car. The eligible group (84 of 800 employees) has a higher car share (53.6%) than the rest (42.7%).
#
# **Credible range.** The data contain only two fee levels, CHF 2 and 4. We consider forecasts credible up to CHF 6 (1.5 times the highest observed fee), and all sensitivity variants agree closely there. CHF 8 (a doubling) is indicative only, CHF 10 lies outside the evidence, and the variants diverge noticeably (Table D2).
#
# **Main reason forecasts may fail.** The employees who still drive at CHF 4 are those with the fewest realistic alternatives (they live further away and were the more frequent drivers). Further increases may therefore meet weaker responses than the constant elasticity assumes, which would make revenue higher but behaviour change smaller than forecast. In the other direction, a fee crossing a salient threshold could trigger a larger response than a smooth elasticity implies. The estimates also rest on a comparison with Sion that cannot be tested with only two years of data.

# %% [markdown]
# Longer Version Latex

# %% [markdown]
# For the central forecast we use the elasticities of the regressions that include Sion as a comparison site (extensive $-0.38$, calculated from the log(fee) coefficient of $-0.188$ in Table~B3(c); intensive $-0.14$, Table~C2(c)) and apply them to the Lausanne 2025 baseline. We prefer them to the raw before-after values ($-0.30$ and $-0.06$), because the raw values mix the fee effect with the general rise in car use seen in Sion, where the fee did not change, and the raw intensive value is biased towards zero by composition: the employees who stopped driving were occasional drivers. With constant elasticities, every doubling of the fee lowers the car share by about 23\% and the days per car user by about 9\%. Since the total elasticity ($-0.52$) is smaller than one in absolute value, every fee increase both reduces car use and raises revenue. At CHF~6, the car share falls from 43.9\% to 37.7\%, car days per employee by 19\%, and revenue rises by about 22\% (Table~D1 and Figure~D1).
#
# \textbf{Two-tier tariff.} We recommend CHF~6, with a CHF~1 discount for the 84 eligible employees (low income and either poor transit access or two or more children). Each group starts from its own 2025 baseline and responds with the central elasticities; the data support this, as the car share of the eligible group fell by 10.7~pp between 2024 and 2025, against 9.9~pp for all others. Car days fall by 17.8\% instead of 18.9\% under a uniform CHF~6, the car share falls to 38.0\%, and annual revenue rises by CHF~44,892 instead of CHF~48,127 (about CHF~37,000 in 2026, because the new fee applies from 1 March). The discount therefore costs about CHF~3,000 per year and one percentage point of the reduction (Table~D3).
#
# \textbf{Sensitivity.} We vary the response in four ways (Table~D2): both elasticities at the lower and at the upper end of their 95\% confidence interval, the raw Lausanne-only elasticities, and a linear-in-log form of the car share. At CHF~6 the results stay close together: the car share lies between 36.2\% and 39.0\%, car days fall by 13\% to 23\%, and annual revenue lies between CHF~258,000 and 289,000. The spread grows quickly beyond that: at CHF~8 the car share ranges from 31\% to 36\% and revenue from CHF~284,000 to 348,000.
#
# \textbf{Credible range.} The data contain a single fee change, from CHF~2 to CHF~4. We therefore consider forecasts credible up to CHF~6, which is 1.5 times the highest observed fee; CHF~8 is indicative only, and CHF~10 lies outside the evidence. The main reason the forecasts may fail is selection: those who could easily switch have already done so, so the remaining drivers are likely less responsive. Constant elasticities ignore this, so the predicted reductions are best read as upper bounds and revenue as a lower bound, increasingly so at higher fees. The confidence ranges reflect statistical uncertainty only.

# %% [markdown]
# Middle version

# %% [markdown]
# For the central forecast we use the elasticities of the regressions that include Sion as a comparison site (extensive $-0.38$, calculated from the log(fee) coefficient of $-0.188$ in Table~B3(c); intensive $-0.14$, Table~C2(c)) and apply them to the Lausanne 2025 baseline. We prefer them to the raw before-after values ($-0.30$ and $-0.06$), because the raw values mix the fee effect with the general rise in car use seen in Sion, where the fee did not change, and the raw intensive value is biased towards zero by composition. With constant elasticities, doubling the fee lowers the car share by about 23\% and the days per car user by about 9\%. Since the total elasticity ($-0.52$) is smaller than one in absolute value, every fee increase reduces car use and raises revenue. At CHF~6 the car share falls from 43.9\% to 37.7\%, car days per employee by 19\%, and revenue rises by 22\% (Table~D1 and Figure~D1).
#
# \textbf{Two-tier tariff.} We recommend CHF~6, with a CHF~1 discount for the 84 eligible employees (low income and either poor transit access or two or more children). Each group starts from its own 2025 baseline and responds with the central elasticities, which the data support: the car share of the eligible group fell by 10.7~pp between 2024 and 2025, against 9.9~pp for all others. Car days fall by 17.8\% instead of 18.9\% under a uniform CHF~6, and annual revenue rises by CHF~44,892 instead of CHF~48,127 (about CHF~37,000 in 2026, as the new fee applies from 1 March). The discount costs about CHF~3,000 per year (Table~D3).
#
# \textbf{Sensitivity and credible range.} We vary the response in four ways (Table~D2): both elasticities at the ends of their 95\% confidence interval, the raw Lausanne-only elasticities, and a linear-in-log form of the car share. At CHF~6 the results stay close together (car share 36.2\% to 39.0\%, revenue CHF~258,000 to 289,000), and the spread grows quickly beyond. The data contain only one fee change, from CHF~2 to CHF~4, so we consider forecasts credible up to CHF~6 (1.5 times the highest observed fee); CHF~8 is indicative only and CHF~10 lies outside the evidence. The main reason forecasts may fail is selection: the remaining drivers are likely less responsive than the average 2025 driver, so the predicted reductions are best read as upper bounds and revenue as a lower bound. The confidence ranges reflect statistical uncertainty only.

# %% [markdown]
# Short version Latex

# %% [markdown]
# The central forecast uses the elasticities of the regressions with Sion as a comparison site (extensive $-0.38$, intensive $-0.14$, total $-0.52$; Tables~B3(c) and C2(c)), applied to the Lausanne 2025 baseline; the raw before-after values are shown as a sensitivity check (Table~D2). At CHF~6 the car share falls from 43.9\% to 37.7\%, car days by 19\%, and revenue rises by 22\% (Table~D1). The recommended two-tier tariff (CHF~6, CHF~5 for the 84 eligible employees) reduces car days by 17.8\% and raises CHF~44,892 per year (about CHF~37,000 in 2026); the discount costs about CHF~3,000 (Table~D3). Forecasts are credible up to CHF~6, where all variants agree (car share 36.2--39.0\%); CHF~8 is indicative only and CHF~10 lies outside the evidence. Because the remaining drivers are likely less responsive, the reductions are best read as upper bounds and revenue as a lower bound.



# ======================================================================================
# PART E: DISTRIBUTION AND INCIDENCE
# ======================================================================================

# %% [markdown]
# # Part E

# %% [markdown]
# For each transit-accessibility group, income tercile, and children group, calculate annual parking
# expenditure as a share of observed gross income:
#
# (a) averaged over all employees in the group, including non-drivers; and
#
# (b) averaged over employees who still drive in 2025.
#
# The first quantity describes average exposure across the group; the second describes the
# burden among those who actually continue paying. Report the two quantities separately.
#
# Where
# feasible, also show the projected burden under your recommended 2026 tariff, making clear which
# behavioural assumptions are used.

# %% [markdown]
# ## Table

# %% [markdown]
# **Required output:** Table E1 with group sample sizes, the two 2025 burden measures, and
# the corresponding measure under the recommended tariff if it is projected.

# %%
# packages

# %%
# Loading data
DAYS_RULE = "cap"
TRANSIT_PATH = "transit_access.csv"
DATA_PATH = "parking_data_clean.csv"
ta = pd.read_csv(TRANSIT_PATH)
raw = pd.read_csv(DATA_PATH)

# %%
def prepare(raw, rule):
    """Same merge as Part B, plus the days rule and a car-user flag."""
    x = (raw.drop(columns=["transit_group", "transit_score"], errors="ignore")
            .merge(ta[["home_commune", "site", "transit_score", "transit_group"]],
                   on=["home_commune", "site"], how="left", validate="m:1"))
    bad = x["car_days_per_week"] > 5
    if rule == "cap":
        x.loc[bad, "car_days_per_week"] = 5.0
    elif rule == "drop":
        x = x[~bad]
    x = x.sort_values(["employee_id", "year"]).reset_index(drop=True)
    x["car_user"] = x["car_days_per_week"] > 0
    x["male"] = (x["gender"] == "M").astype(float)
    return x

df = prepare(raw, DAYS_RULE)

# %%
print(df.head())

# %%
d25 = df[df["year"] == 2025].set_index("employee_id")

emp = pd.DataFrame({
    "site": d25["site"],
    "car25": d25["uses_car"],
    "days25": d25["car_days_per_week"],
    "income25": d25["gross_income_chf"],    # income 2024 = income 2025 anyways
    "n_children": d25["n_children"],
    "transit_group": d25["transit_group"],
    "transit_score": d25["transit_score"],
    "distance25": d25["distance_km"], "age25": d25["age"], "fte25": d25["fte"],
    "male25": d25["male"],
    "parking_fee_chf": d25["parking_fee_chf"]
})

emp["transit_group"] = pd.Categorical(emp["transit_group"], categories=["Low", "Medium", "High"], ordered=True)
emp["income_tercile"] = pd.qcut(emp["income25"], 3, labels=["Low", "Middle", "High"])
emp["children_grp"] = emp["n_children"].map({0: "0", 1: "1", 2: "2+"})
emp["All"] = "All car users"

print(emp["income25"].quantile([1/3, 2/3]))             # must match Part B: 77,500 and 103,200

# %%
# ------------------------------------------------------------
# Table E1 – share of **annual** gross income used for parking
# ------------------------------------------------------------
#  • 46 working weeks are assumed per year.
#  • Four groupings: All, transit_group, income_tercile, children_grp.
#  • Columns:
#        * Sample size (all employees in the subgroup)
#        * Share of annual gross income spent on parking for
#          – all employees
#          – drivers only (car25 == 1)
# ------------------------------------------------------------

# ------------------------------------------------------------------
# Helper: compute the three statistics for a single dataframe slice
# ------------------------------------------------------------------
def _stats_one_slice(df_slice: pd.DataFrame) -> dict:
    """
    Returns a dict with:
    * Sample size (all employees)
    * Share of *annual* gross income used for parking
      – for all employees
      – for drivers only
    """
    # ----- counts ---------------------------------------------------
    n_all = len(df_slice)
    # drivers only
    drivers = df_slice[df_slice["car25"] == 1]
    n_drv = len(drivers)
    # ----- weekly burden (parking_fee × days per week) -------------
    weekly_burden_all = (df_slice["parking_fee_chf"] *
                         df_slice["days25"]).mean()
    weekly_burden_drv = (drivers["parking_fee_chf"] *
                         drivers["days25"]).mean()
    # ----- convert to **annual** burden (46 working weeks) ---------
    annual_burden_all = weekly_burden_all * 46
    annual_burden_drv = weekly_burden_drv * 46
    # ----- total gross income for the relevant population ---------
    income_all = df_slice["income25"].sum()
    income_drv = drivers["income25"].sum()
    # ----- share of annual gross income -----------------------------
    # for a given population (e.g., all Lausanne workers), what fraction of the total 
    # income is consumed by parking. This is the unbiased measure of overall fiscal burden.
    share_all = (annual_burden_all * n_all) / income_all \
                if income_all != 0 else np.nan
    share_drv = (annual_burden_drv * n_drv) / income_drv \
                if income_drv != 0 else np.nan
    return {
        "Sample size": n_all,
        "Share all":     share_all,
        "Share drivers": share_drv,
    }
# ------------------------------------------------------------------
# Base data – 2025 rows for both sites (already in `emp`)
# ------------------------------------------------------------------
base = emp[emp["site"].isin(["Lausanne", "Sion"])]
# ------------------------------------------------------------------
# Site scenarios
# ------------------------------------------------------------------
site_cases = {
    "Lausanne": base[base["site"] == "Lausanne"]}
# ------------------------------------------------------------------
# Groupings we need
# ------------------------------------------------------------------
groupings = {
    "Overall":          None,                # whole set as one group
    "Transit access":   "transit_group",
    "Income tercile":   "income_tercile",
    "Number of children": "children_grp",
}
rows = []          # rows that will become the final DataFrame
idx  = []          # MultiIndex tuples (site, grouping, subgroup)
for site_name, df_site in site_cases.items():
    for grp_label, grp_col in groupings.items():
        # ------------------------------------------------------------
        # Build the groups for this site‑scenario
        # ------------------------------------------------------------
        if grp_col is None:          # “Overall” – treat whole df as one group
            groups = [(grp_label, df_site)]
        else:
            groups = df_site.groupby(grp_col, observed=True)
        for g_val, sub in groups:
            stats = _stats_one_slice(sub)
            # `g_val` is the subgroup label (e.g. “High”, “Low”, …)
            subgroup_label = g_val if grp_col is not None else grp_label
            rows.append({
                "Site":          site_name,
                "Grouping":      grp_label,
                "Subgroup":      subgroup_label,
                **stats,
            })
            idx.append((site_name, grp_label, subgroup_label))
# ------------------------------------------------------------------
# Assemble the final table (3‑level index)
# ------------------------------------------------------------------
E1 = pd.DataFrame(rows)
E1.set_index(["Site", "Grouping", "Subgroup"], inplace=True)
# Optional: round the share columns for nicer printing
E1[["Share all", "Share drivers"]] *= 100
E1 = E1.round(2)
# ------------------------------------------------------------
# Display the result
# ------------------------------------------------------------
print(E1)

# %% [markdown]
# ## Create image

# %%
# ---- table helpers (same look as Tables B1-B3) ----------------------------------
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"]})

def make_fmt(spec):
    """spec: column name -> format string; default 2 decimals."""
    def f(v, col):
        if pd.isna(v):
            return "–"
        if col == "p-value" and v < 0.001:
            return "<0.001"
        s = spec.get(col, "{:.2f}").format(v)
        if float(s) == 0:                      # avoid "-0.00"
            s = s.lstrip("-")
        return s.replace("-", "−")
    return f

def booktabs_panels(B, headers, title, note, fname, fmt, label_w=2.4, col_w=1.5, row_h=0.36):
    cols = list(B.columns)
    rows = []
    for p in dict.fromkeys(B.index.get_level_values(0)):
        if p != "Overall":
            rows.append(("panel", p, None))
        for g, r in B.loc[p].iterrows():
            rows.append(("overall" if p == "Overall" else "row", g, [fmt(r[c], c) for c in cols]))
    n_hdr = 2 * row_h
    width = label_w + col_w * len(cols)
    height = n_hdr + row_h * len(rows) + 1.4
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.7
    xc = lambda j: label_w + col_w * (j + 0.5)
    ax.text(width / 2, height - 0.25, title, ha="center", va="center", fontsize=12, weight="bold")
    for j, h in enumerate(headers):
        ax.text(xc(j), top - n_hdr / 2, h, ha="center", va="center", weight="bold", fontsize=10)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(top - n_hdr, 0, width, color="black", lw=0.7)
    y = top - n_hdr
    for k, (kind, label, vals) in enumerate(rows):
        yc = y - row_h / 2
        if kind == "panel":
            if k > 0:
                ax.hlines(y, 0, width, color="black", lw=0.4)
            ax.text(0.05, yc, label, ha="left", va="center", fontsize=10, style="italic", weight="bold")
        else:
            ax.text(0.05 if kind == "overall" else 0.3, yc, label, ha="left", va="center", fontsize=10)
            for j, v in enumerate(vals):
                ax.text(xc(j), yc, v, ha="center", va="center", fontsize=10)
        y -= row_h
    ax.hlines(y, 0, width, color="black", lw=1.6)
    ax.text(0, y - 0.3, note, ha="left", va="top", fontsize=8.5)
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

def booktabs(t, title, fname, col_w=1.9, label_w=3.2, row_h=0.38, header_h=None,
             header_fs=10, body_fs=11, rule_after=()):
    """t = DataFrame of strings (same function as Table B1)."""
    n_rows, n_cols = t.shape
    widths = [col_w] * n_cols if np.isscalar(col_w) else list(col_w)
    xs = label_w + np.concatenate([[0], np.cumsum(widths)])
    width = xs[-1]
    header_h = header_h or row_h
    height = header_h + row_h * n_rows + 0.9
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width); ax.set_ylim(0, height); ax.axis("off")
    top = height - 0.6
    body_top = top - header_h
    bottom = body_top - row_h * n_rows
    for j, c in enumerate(t.columns):
        ax.text((xs[j] + xs[j + 1]) / 2, top - header_h / 2, c, ha="center", va="center",
                weight="bold", fontsize=header_fs, linespacing=1.1)
    for i, (lab, row) in enumerate(t.iterrows()):
        y = body_top - row_h * (i + 0.5)
        ax.text(0.1, y, lab, ha="left", va="center", fontsize=body_fs)
        for j, v in enumerate(row):
            ax.text((xs[j] + xs[j + 1]) / 2, y, str(v), ha="center", va="center", fontsize=body_fs)
    ax.hlines(top, 0, width, color="black", lw=1.6)
    ax.hlines(body_top, 0, width, color="black", lw=0.7)
    ax.hlines(bottom, 0, width, color="black", lw=1.6)
    for k in rule_after:
        ax.hlines(body_top - row_h * k, 0, width, color="black", lw=0.4)
    ax.text(0, bottom - 0.3, "", fontsize=8)
    ax.text(width / 2, height - 0.2, title, ha="center", va="center", fontsize=12, weight="bold")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    show()

# %%
# ------------------------------------------------------------
# Remove stray built‑in shadows that might exist right now
# ------------------------------------------------------------
for name in ["dict", "list", "str", "int", "float"]:
    if name in globals() and not isinstance(globals()[name], type):
        del globals()[name]          # delete the accidental variable

# %%
col_order = ["Sample size", "Share all", "Share drivers"]
col_names = ["Sample size", "Share (all, %)", "Share (drivers, %)"]
caption = "Table E1: Share of annual gross income used for parking (2025)"
note = (
    "Notes: 46 working weeks are assumed per year. "
    "Only employees at the Lausanne site are shown. \n"
    "Four groupings are displayed (Overall, transit access, income tercile, "
    "number of children).\n"
    "Shares are expressed in percent of total gross income."
)
booktabs_panels(
    E1[col_order],               # numeric columns only
    col_names,                   # header labels
    caption,                     # caption under the table
    note,                        # footnote
    "table_E1.png",              # a **new** file name – nothing is overwritten
    fmt=make_fmt({               # format function from the original helper
        "Share all":   "{:.2f}",
        "Share drivers": "{:.2f}",
    }),
    label_w=3.2,
    col_w=1.8
)

print("\n✅  Table saved – open `table_E1.png` to confirm the content.")

# %%
# 2025 baseline: same structure as E1_new, so the table gets the same panel layout
old = emp[emp["site"] == "Lausanne"].copy()
old["cost25"] = old["parking_fee_chf"] * old["days25"] * 46      # annual parking cost in 2025

def _stats_old(s):
    drv = s[s["car25"] == 1]
    return {"Sample size": len(s),
            "Share all": s["cost25"].sum() / s["income25"].sum(),
            "Share drivers": drv["cost25"].sum() / drv["income25"].sum()}

rows = []
for grp_label, grp_col in groupings.items():
    groups = [(grp_label, old)] if grp_col is None else old.groupby(grp_col, observed=True)
    for g_val, sub in groups:
        rows.append({"Grouping": grp_label,
                     "Subgroup": g_val if grp_col is not None else grp_label,
                     **_stats_old(sub)})

E1 = pd.DataFrame(rows).set_index(["Grouping", "Subgroup"])
E1[["Share all", "Share drivers"]] *= 100
E1 = E1.round(2)
print(E1)

booktabs_panels(
    E1[col_order], col_names,
    "Table E1: Share of annual gross income used for parking (2025)",
    ("Notes: Lausanne, 46 working weeks per year. Share (all): total parking cost of the group as a share of its total gross income. \n"
     "Share (drivers): the same for employees who drove in 2025. Shares in percent."),
    "table_E1.png",
    fmt=make_fmt({"Sample size": "{:.0f}", "Share all": "{:.2f}", "Share drivers": "{:.2f}"}),
    label_w=3.2, col_w=1.8,
)



# %% [markdown]
# ## Interpretation

# %%
# ------------------------------------------------------------------
# Summarise results in the format requested in the assignment
# ------------------------------------------------------------------
# ----  Share  ----
share_summary = pd.DataFrame({
    "Dimension": ["Transit access", "Income tercile", "Children"],
    "Highest share": [
        "Low",   # transit
        "Low",      # income
        "2+ children"
    ],
    "Lowest share": [
        "High",      # transit
        "High",     # income
        "No children"
    ]
})
# ---- Elasticity ----
elasticity_summary = pd.DataFrame({
    "Dimension": ["Transit access", "Income tercile", "Children"],
    "Largest magnitude": [
        "High",          # transit
        "Low",          # income
        "No children"
    ],
    "Smallest magnitude": [
        "Low",       # transit
        "High",         # income
        "2+ children"
    ]
})
# ------------------------------------------------------------------
# 7️⃣  Display the two tables
# ------------------------------------------------------------------
print("\n=== Share of annual gross income (burden, Table E1) ===")
print(share_summary.to_string(index=False))
print("\n=== Elasticity (responsiveness) – Lausanne (Table B2) ===")
print(elasticity_summary.to_string(index=False))

# %% [markdown]
# Weak response: low burden or lack of alternatives? Only the high-income tercile combines a weak response (elasticity $-0.23$, Table~B2) with a low burden (0.26\% of income for all employees, 0.48\% for drivers in 2025; Table~E1). Low transit access ($-0.03$) and two or more children ($-0.11$) also respond weakly, but carry the highest burden within their grouping (0.64\% and 0.47\% for all employees, 0.77\% and 0.74\% for drivers). Paying more relative to income and still not switching points to a lack of practical alternatives rather than indifference to the fee; our data cannot show the reason, so this remains a hypothesis.
#
# Behavioural benefit and revenue. The strongest relative response comes from employees with good transit access ($-0.41$), the lowest income tercile ($-0.44$) and those without children ($-0.41$). These groups also account for most of the fall in car days between 2024 and 2025 (22\% overall): 70\%, 38\% and 59\%, against 66\%, 32\% and 53\% of staff. The low-access group accounts for 4\% of the fall but pays 18\% of revenue (8.5\% of staff); parents of two or more children account for 16\% of the fall but pay 43\% of revenue (28\% of staff). By income, the high-income tercile contributes the most revenue (42\%).
#
# Uniform tariff. A uniform CHF~6 (as well as for any flat rate) would therefore collect a disproportionate share of revenue from the groups that have changed least, for whom it acts as a charge rather than an incentive. Among income groups the burden would be regressive: low-income drivers would spend 1.27\% of their income on parking, about twice the 0.65\% of high-income drivers; for drivers with low transit access and with two or more children the figures are 1.03\% and 1.00\%. For this reason, the policy recommendation includes a CHF~1 discount for the 84 eligible employees which lowers the burden of low-income drivers to 1.18\% (Table~E1). This does not remove the gap, which is why we pair the tariff with the complementary measures (mobility fund) in the policy memo. The 2026 figures are for the first year, with two months at CHF~4, and assume the same central elasticities for all groups.

# %% [markdown]
# ## New chosen tariff
#
# Now we have a vulnerable group (people with 2+ children and low income and people with a low transit access score and a low income).
#
# New tariff: 6.- but the vulnerable group gets 1.- discount.
# For the first 2 months, everyone pays 4.- like in 2025 and then the new tariff applies.

# %%
# Behavioural response from Part D (central): constant elasticities, taken from the Part D estimates
E_EXT, E_INT = e_ext_c, e_int_c         # B3(c) car share, C2(c) days per car user
W_OLD = WEEKS * MONTHS_OLD / 12         # first 2 months at the 2025 fee, no response
W_NEW = WEEKS - W_OLD

def burden_new(fee_other, fee_vuln):
    """Burden by group (Table E1 layout) when the vulnerable group pays fee_vuln and everyone else fee_other.
    The first 2 months stay at the 2025 fee; from month 3 car share and days per car user respond with E_EXT, E_INT."""
    new = emp[emp["site"] == "Lausanne"].copy()
    vuln = ((new["children_grp"] == "2+") & (new["income_tercile"] == "Low")) | \
           ((new["transit_group"] == "Low") & (new["income_tercile"] == "Low"))
    new["fee_new"] = np.where(vuln, fee_vuln, fee_other)
    r = new["fee_new"] / new["parking_fee_chf"]
    new["p_drive"] = np.where(new["car25"] == 1, r ** E_EXT, 0.0)      # prob. a 2025 driver keeps driving
    days_new = new["days25"] * r ** E_INT
    cost_old = new["parking_fee_chf"] * new["days25"] * W_OLD
    new["cost_stay"] = cost_old + new["fee_new"] * days_new * W_NEW     # annual cost if still driving
    new["cost_exp"] = cost_old + new["p_drive"] * new["fee_new"] * days_new * W_NEW   # expected cost
    rows = []
    for grp_label, grp_col in groupings.items():
        groups = [(grp_label, new)] if grp_col is None else new.groupby(grp_col, observed=True)
        for g_val, sub in groups:
            drv = sub[sub["car25"] == 1]
            rows.append({"Grouping": grp_label,
                         "Subgroup": g_val if grp_col is not None else grp_label,
                         "Sample size": len(sub),
                         "Share all": 100 * sub["cost_exp"].sum() / sub["income25"].sum(),
                         "Share drivers": 100 * (drv["p_drive"] * drv["cost_stay"]).sum()
                                          / (drv["p_drive"] * drv["income25"]).sum()})
    return pd.DataFrame(rows).set_index(["Grouping", "Subgroup"]).round(2)

E1_new = burden_new(6.0, 5.0)           # recommended tariff: CHF 6, CHF 5 for the vulnerable group
print(E1_new)

# %%
# booktabs_panels(
   # E1_new[col_order], col_names,
   # "Table E2: Share of annual gross income used for parking – new tariff (Lausanne)",
   # ("Notes: 46 working weeks per year. First 2 months at the 2025 fee, then 6 CHF \n"
    # "(5 CHF for the vulnerable group: 2+ children and low income, or low transit access and low income). \n"
    # "Behaviour: Part D elasticities (car share −0.376, days −0.142) from month 3. Shares in percent."),
    #"table_E2.png",
    #fmt=make_fmt({"Share all": "{:.2f}", "Share drivers": "{:.2f}"}),
    #label_w=3.2, col_w=1.8,
#)

# %% [markdown]
# ### Image for the report
#
# Different configurations for the elasticity and the burden

# %%
E2 = pd.DataFrame(
    {"Weak response\n(burden all (%) / burden driver (%) ; elasticity)":
        ["Low transit (0.74 / 0.99 ; −0.03)\n2+ children (0.54 / 0.97 ; −0.11)",
         "High income (0.30 / 0.65 ; −0.23)"],
     "Strong response\n(burden all (%) / burden driver (%) ; elasticity)":
        ["Low income (0.40 / 1.18 ; −0.44)",
         "High transit (0.25 / 0.75 ; −0.41)\n0 children (0.22 / 0.69 ; −0.41)"]},
    index=["High burden", "Low burden"])

booktabs(E2, "Table E2: Burden under the new tariff (6/5) vs. responsiveness, Lausanne",
         "table_E2.png", col_w=4, label_w=1.6, row_h=0.8, header_h=0.7)

# %% [markdown]
# ## Alternative tariff (not chosen)
# Now we have a vulnerable group (people with 2+ children and low income and people with a low transit access score and a low income).
#
# New tariff: 5.- but the vulnerable group gets 1.- discount.
# For the first 2 months, everyone pays 4.- like in 2025 and then the new tariff applies.

# %%
E1_alt = burden_new(5.0, 4.0)           # alternative: CHF 5, CHF 4 for the vulnerable group
print(E1_alt)

# %%
booktabs_panels(
    E1_alt[col_order], col_names,
    "Table E3: Share of annual gross income used for parking – not chosen alternative (Lausanne)",
    ("Notes: 46 working weeks per year. First 2 months at the 2025 fee, then 5 CHF \n"
     "(4 CHF for the vulnerable group: 2+ children and low income, or low transit access and low income). \n"
     f"Behaviour: Part D elasticities (car share {E_EXT:.3f}, days {E_INT:.3f}) from month 3. Shares in percent.".replace("-", "−")),
    "table_E3.png",
    fmt=make_fmt({"Share all": "{:.2f}", "Share drivers": "{:.2f}"}),
    label_w=3.2, col_w=1.8,
)

# %% [markdown]
# **New Merged Table**

# %% [markdown]
# # merged Table E1: 2025 burden and projected burden under the recommended tariff

# %%
# merged Table E1: 2025 burden and projected burden under the recommended tariff
both = E1[["Sample size", "Share all", "Share drivers"]].join(
    E1_new[["Share all", "Share drivers"]], rsuffix=" new")
both.columns = ["Sample size", "all 2025", "drivers 2025", "all 2026", "drivers 2026"]
print(both)

booktabs_panels(
    both,
    ["Sample size", "All employees\n2025 (%)", "Drivers\n2025 (%)", "All employees\n2026, CHF 6 / 5 (%)", "Drivers\n2026, CHF 6 / 5 (%)"],
    "Table E1: Share of annual gross income used for parking, 2025 and recommended tariff (Lausanne)",
    ("Notes: Lausanne, 46 working weeks. All employees: group parking cost as a share of group gross income, including non-drivers; \n"
     "drivers: employees who drove in 2025. 2026: first 2 months at CHF 4, then CHF 6 (CHF 5 for eligible employees); \n"
     f"Part D elasticities (car share {E_EXT:.3f}, days per car user {E_INT:.3f}) from month 3. Values in percent (0.29 = 0.29%)."),
    "table_E1.png",
    fmt=make_fmt({"Sample size": "{:.0f}", "all 2025": "{:.2f}", "drivers 2025": "{:.2f}",
                  "all 2026": "{:.2f}", "drivers 2026": "{:.2f}"}),
    label_w=3.2, col_w=1.5,
)

# The income tercile section is missing 4 people as they did not have a stated salary.

# %% [markdown]
# Question 1

# %%
days24 = df[df["year"] == 2024].set_index("employee_id")["car_days_per_week"]   # df is already capped at 5 days

L = emp[emp["site"] == "Lausanne"].copy()
L["days24"] = L.index.map(days24)
L["car24"] = (L["days24"] > 0).astype(int)
L["car25"] = (L["days25"] > 0).astype(int)
L["cost25"] = L["parking_fee_chf"] * L["days25"] * WEEKS

print(L["days24"].isna().sum(), round(L["days24"].sum(), 1))     # 0 missing, 1,553.3

# %%
rows = []
for grp_label, grp_col in groupings.items():
    if grp_col is None:
        continue
    for k, s in L.groupby(grp_col, observed=True):
        dv = s[s["car25"] == 1]
        rows.append({"Grouping": grp_label, "Subgroup": k,
                     "Elasticity (B2)": np.log(s["car25"].mean() / s["car24"].mean()) / np.log(2),
                     "Burden all (%)": 100 * s["cost25"].sum() / s["income25"].sum(),
                     "Burden drivers (%)": 100 * dv["cost25"].sum() / dv["income25"].sum()})
Q1 = pd.DataFrame(rows).set_index(["Grouping", "Subgroup"]).round(2)
print(Q1)

# %%
L["fall"] = L["days24"] - L["days25"]
print(L["fall"].sum(), L["days24"].sum())          # 341.4 of 1,553.3 (-22.0%)
rows = []
for grp_label, grp_col in groupings.items():
    if grp_col is None:
        continue
    for k, s in L.groupby(grp_col, observed=True):
        rows.append({"Grouping": grp_label, "Subgroup": k,
                     "Staff (%)": 100 * len(s) / len(L),
                     "Revenue (%)": 100 * s["cost25"].sum() / L["cost25"].sum(),
                     "Fall in car days (%)": 100 * s["fall"].sum() / L["fall"].sum()})
Q2 = pd.DataFrame(rows).set_index(["Grouping", "Subgroup"]).round(1)
print(Q2)

# %%
cols = {"Share all": "all", "Share drivers": "drivers"}
uniform = burden_new(6.0, 6.0)[list(cols)].rename(columns=cols)
recommended = burden_new(6.0, 5.0)[list(cols)].rename(columns=cols)
Q3 = pd.concat([uniform, recommended], axis=1, keys=["Uniform CHF 6", "Recommended 6 / 5"])
print(Q3)