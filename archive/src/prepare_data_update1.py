"""Week 1 – build the analysis dataset: eligible voter->recipient pairs (finals only) with SEVERAL
proximity measures, plus the winners/finalists tables for the winning-songs extension.

Run from the repo root:  python src/prepare_data.py
Requires: pandas, numpy, geopandas (pulls in shapely + pyproj)   ->  pip install geopandas
Sources (record the download date in the README!):
  * Spijkervet Eurovision dataset, GitHub releases (votes.csv, contestants.csv): covers 1956-2023
  * EurovisionAPI unofficial dataset (github.com/EurovisionAPI/dataset, commit API_REF below): used ONLY for the
    editions that Spijkervet does not have yet (EXTRA_YEARS = 2024-2026), converted to the Spijkervet schema.
    Its data come from Eurovision World / ESC Home. If Spijkervet publishes a year, its own rows are used instead.
  * Natural Earth 10m populated places (capitals) and 10m admin-0 countries (polygons), public domain,
    via the nvkelso/natural-earth-vector mirror on GitHub

Proximity measures computed for every eligible voter->recipient pair (same pair set for all of them):
  1. distance_km           capital-to-capital great-circle distance (Haversine)
  2. shared_border         1 if the two countries share a land border, else 0
  3. centroid_distance_km  great-circle distance between the centroids of the country polygons
  4. same_subregion        (optional) 1 if both countries are in the same Natural Earth sub-region

Outputs in data/processed/:
  pairs_final.csv, capitals_used.csv, centroids_used.csv, borders_used.csv,
  finalists_features.csv (every finalist of every edition), winners.csv (place_final == 1)
"""
import itertools, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd, urllib.request
import geopandas as gpd
from shapely.ops import unary_union

RAW, PROC = Path("data/raw"), Path("data/processed")
RAW.mkdir(parents=True, exist_ok=True); PROC.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- parameters (fix them BEFORE looking at results)
NEAR_KM = 1500          # "nearby voter" threshold used only for the winners table (share of points from voters within this distance)
MAINLAND_KM = 500       # a polygon belongs to the country's "mainland" if it lies within this distance of the largest polygon
BORDER_TOL_M = 1000     # two countries share a border if their (mainland) polygons are within 1 km of each other
SIMPLIFY_M = 250        # polygon simplification (metres) before the border test, only for speed
EQUAL_AREA = "EPSG:6933"  # world equal-area projection (metres): used for centroids, distances between polygons and areas
EXTRA_YEARS = [2024, 2025, 2026]   # editions missing from the Spijkervet release, taken from EurovisionAPI (finals only)
API_REF = "e56411125d4b91dc61f08dfb8d3c8a9fc91a6ad5"   # pinned commit of EurovisionAPI/dataset (2026-10-26): record it in the README.
# (the 2026.4 release of June 2026 has 2024-2025 only; 2026 was added afterwards, hence a commit and not a tag)

# ---------------------------------------------------------------- download raw data
BASE = "https://github.com/Spijkervet/eurovision-dataset/releases/latest/download/"
for f in ["votes.csv", "contestants.csv"]:
    if not (RAW / f).exists():
        urllib.request.urlretrieve(BASE + f, RAW / f)

NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
# Capital-city coordinates from Natural Earth 10m "populated places". Only features of class 'Admin-0 capital' are used.
NE_FILE = RAW / "ne_10m_populated_places_simple.geojson"
if not NE_FILE.exists():
    urllib.request.urlretrieve(NE_BASE + "ne_10m_populated_places_simple.geojson", NE_FILE)
# Country polygons (for centroids, land borders and sub-regions)
NE_COUNTRIES = RAW / "ne_10m_admin_0_countries.geojson"
if not NE_COUNTRIES.exists():
    urllib.request.urlretrieve(NE_BASE + "ne_10m_admin_0_countries.geojson", NE_COUNTRIES)

# EurovisionAPI dataset (zip of the pinned commit; ~22 MB, only the senior 2024-2026 files are read)
API_ZIP = RAW / f"eurovisionapi_dataset_{API_REF[:7]}.zip"
if not API_ZIP.exists():
    urllib.request.urlretrieve(f"https://github.com/EurovisionAPI/dataset/archive/{API_REF}.zip", API_ZIP)

_ne = json.load(open(NE_FILE, encoding="utf-8"))["features"]
_cap = {}
for _f in _ne:
    _p = _f["properties"]
    if _p["featurecla"] == "Admin-0 capital":
        _cap.setdefault(_p["iso_a2"], (_p["name"], _p["latitude"], _p["longitude"]))
# Eurovision country id -> ISO 3166-1 alpha-2. DECISIONS (document in README):
#   yu (Yugoslavia, 1961-92) and cs (Serbia & Montenegro, 2004-06) -> Serbia's capital (Belgrade);
#   'gb' -> 'GB'; everything else -> upper-case id.
#   'de' (West Germany before 1990) -> unified Germany (capital: Berlin) -- a known simplification.
ISO = {"yu": "RS", "cs": "RS"}
# For the POLYGON-based measures the historical entities are the union of their successor states:
#   yu = Serbia + Montenegro + Kosovo + Croatia + Bosnia + Slovenia + North Macedonia ; cs = Serbia + Montenegro + Kosovo
GEOM_ISO = {"yu": ["RS", "ME", "XK", "HR", "BA", "SI", "MK"], "cs": ["RS", "ME", "XK"]}
HISTORICAL_SUCCESSORS = {"yu": {"rs", "me", "hr", "ba", "si", "mk"}, "cs": {"rs", "me"}}


def load_extra_years(years, names):
    """Final-round votes and finalist results of `years` from EurovisionAPI, in the Spijkervet schema.
    votes: year, round, from_country_id, to_country_id, from_country, to_country, total_points, tele_points, jury_points
           (full grid incl. zeros, no self-votes, 'wld' = Rest of the World televote with NO jury points -> NaN)
    contestants (finalists only): year, to_country_id, to_country, performer, song, running_final, place_final,
           points_final, points_tele_final, points_jury_final.   `names`: country id -> country name."""
    z = zipfile.ZipFile(API_ZIP)
    root = z.namelist()[0]
    api_names = {k.lower(): n for k, n in json.loads(z.read(root + "data/countries.json")).items()}
    vrows, crows = [], []
    for y in years:
        base = f"{root}data/senior/{y}/"
        cont = {}
        for n in z.namelist():
            if n.startswith(base + "contestants/") and n.endswith("/contestant.json"):
                d = json.loads(z.read(n)); cont[d["id"]] = d
        perfs = json.loads(z.read(base + "rounds/final.json"))["performances"]
        voters = set()
        for p in perfs:
            sc = {s_["name"]: s_ for s_ in p["scores"]}
            to = cont[p["contestantId"]]["country"].lower()
            tot, tele, jury = sc["total"], sc.get("public") or sc.get("tele"), sc.get("jury")
            assert sum(tot["votes"].values()) == tot["points"], f"{y} {to}: votes do not add up to the total"
            for frm, pts in tot["votes"].items():
                frm = frm.lower(); voters.add(frm)
                vrows.append({"year": y, "round": "final", "from_country_id": frm, "to_country_id": to,
                              "from_country": frm, "to_country": to, "total_points": pts,
                              "tele_points": tele["votes"].get(frm.upper(), np.nan) if tele else np.nan,
                              "jury_points": jury["votes"].get(frm.upper(), np.nan) if jury else np.nan})
            crows.append({"year": y, "to_country_id": to, "to_country": names.get(to, api_names.get(to, to)),
                          "performer": cont[p["contestantId"]]["artist"], "song": cont[p["contestantId"]]["song"],
                          "running_final": p["running"], "place_final": p["place"], "points_final": tot["points"],
                          "points_tele_final": tele["points"] if tele else np.nan,
                          "points_jury_final": jury["points"] if jury else np.nan})
        # integrity: places 1..n, and every finalist is voted by every voter except itself
        assert sorted(p["place"] for p in perfs) == list(range(1, len(perfs) + 1)), f"{y}: places are not 1..n"
        got = pd.DataFrame([r for r in vrows if r["year"] == y]).groupby("to_country_id").from_country_id.nunique()
        assert (got == len(voters) - 1).all(), f"{y}: some finalist is missing votes from some voter"
    return pd.DataFrame(vrows), pd.DataFrame(crows)


v = pd.read_csv(RAW / "votes.csv")
c_all = pd.read_csv(RAW / "contestants.csv")
# ---- append the editions that Spijkervet does not have (2024-2026), same schema, finals only
_todo = [y for y in EXTRA_YEARS if y not in set(v.year)]
if _todo:
    _names = c_all.dropna(subset=["to_country"]).drop_duplicates("to_country_id", keep="last").set_index("to_country_id").to_country.to_dict()
    _vx, _cx = load_extra_years(_todo, _names)
    v, c_all = pd.concat([v, _vx], ignore_index=True), pd.concat([c_all, _cx], ignore_index=True)
    _vx.to_csv(RAW / "votes_extra_eurovisionapi.csv", index=False); _cx.to_csv(RAW / "contestants_extra_eurovisionapi.csv", index=False)
    print(f"Added from EurovisionAPI @{API_REF[:7]}: years {_todo} | {len(_vx)} vote rows, {len(_cx)} finalists")
ids = sorted((set(v.from_country_id) | set(v.to_country_id)) - {"wld"})
CAP = {i: (_cap[ISO.get(i, i.upper())][1], _cap[ISO.get(i, i.upper())][2]) for i in ids}
pd.DataFrame([{"eurovision_id": i, "capital": _cap[ISO.get(i, i.upper())][0], "lat": CAP[i][0], "lon": CAP[i][1]}
              for i in ids]).to_csv(PROC / "capitals_used.csv", index=False)


def haversine(lat1, lon1, lat2, lon2, R=6371.0088):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2-p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- polygon-based measures (centroid, borders, sub-region)
world = gpd.read_file(NE_COUNTRIES)
# ISO_A2_EH fixes the -99 codes that ISO_A2 has for France and Norway
world["iso"] = world["ISO_A2_EH"]
need = sorted({c for i in ids for c in GEOM_ISO.get(i, [i.upper()])})
world = world[world.iso.isin(need)][["iso", "ADMIN", "SUBREGION", "geometry"]].to_crs(EQUAL_AREA)
missing = set(need) - set(world.iso)
assert not missing, f"no Natural Earth polygon for: {missing}"


def mainland(geoms):
    """Largest polygon of the country + every polygon within MAINLAND_KM of it (islands near the coast, exclaves
    such as Kaliningrad or Ceuta/Melilla); far-away overseas territories (French Guiana, Svalbard, Canary
    Islands, Azores, ...) are dropped. DECISION to document in the README."""
    polys = [p for g in geoms for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
    main = max(polys, key=lambda p: p.area)
    return unary_union([p for p in polys if p.distance(main) <= MAINLAND_KM * 1000])


MAIN_BY_ISO = {c: mainland(list(world[world.iso == c].geometry)) for c in need}
SUBREG_BY_ISO = world.drop_duplicates("iso").set_index("iso").SUBREGION.to_dict()

GEOM = {i: unary_union([MAIN_BY_ISO[c] for c in GEOM_ISO.get(i, [i.upper()])]) for i in ids}
SUBREG = {i: SUBREG_BY_ISO[GEOM_ISO.get(i, [i.upper()])[0]] for i in ids}

# centroids (area-weighted, computed in the equal-area projection) -> back to lon/lat
_cen_ll = gpd.GeoSeries([GEOM[i].centroid for i in ids], crs=EQUAL_AREA).to_crs(4326)
CEN = {i: (pt.y, pt.x) for i, pt in zip(ids, _cen_ll)}
pd.DataFrame([{"eurovision_id": i, "lat": CEN[i][0], "lon": CEN[i][1], "subregion": SUBREG[i],
               "centroid_inside_country": bool(GEOM[i].contains(GEOM[i].centroid))} for i in ids]
             ).to_csv(PROC / "centroids_used.csv", index=False)


def shared_land_borders(geoms):
    simp = {i: g.simplify(SIMPLIFY_M, preserve_topology=True) for i, g in geoms.items()}
    out = set()
    for a, b in itertools.combinations(sorted(simp), 2):
        (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = simp[a].bounds, simp[b].bounds
        t = BORDER_TOL_M
        if ax1 + t < bx0 or bx1 + t < ax0 or ay1 + t < by0 or by1 + t < ay0:
            continue                                   # bounding boxes too far apart: cheap rejection
        if simp[a].distance(simp[b]) <= t:
            out.add(frozenset((a, b)))
    return out


BORDERS = shared_land_borders(GEOM)
pd.DataFrame(sorted(tuple(sorted(p)) for p in BORDERS), columns=["country_a", "country_b"]
             ).to_csv(PROC / "borders_used.csv", index=False)

# --- checks on pairs we can verify by hand (the guide asks for this)
for a, b, expected in [("it", "fr", 1), ("it", "es", 0), ("se", "no", 1), ("fi", "se", 1), ("es", "pt", 1),
                       ("gr", "cy", 0), ("gb", "ie", 1), ("de", "fr", 1), ("dk", "se", 0), ("at", "hu", 1)]:
    assert (frozenset((a, b)) in BORDERS) == bool(expected), f"border check failed for {a}-{b} (expected {expected})"
_out = pd.read_csv(PROC / "centroids_used.csv")
print("Centroids falling outside their own country (inspect on a map):", _out[~_out.centroid_inside_country].eurovision_id.tolist())

# ---------------------------------------------------------------- eligible pairs (finals only)
f = v[v["round"] == "final"].copy()

# 'wld' (Rest of the World, 2023 televote) has no capital -> excluded, to be documented
f = f[(f.from_country_id != "wld") & (f.to_country_id != "wld")]
# the file already contains the full grid INCLUDING zeros AND self-vote rows -> drop self rows
f = f[f.from_country_id != f.to_country_id]

# 1. capital-to-capital distance
f["lat1"], f["lon1"] = zip(*f.from_country_id.map(CAP))
f["lat2"], f["lon2"] = zip(*f.to_country_id.map(CAP))
f["distance_km"] = haversine(f.lat1, f.lon1, f.lat2, f.lon2)
# 3. centroid distance
f["clat1"], f["clon1"] = zip(*f.from_country_id.map(CEN))
f["clat2"], f["clon2"] = zip(*f.to_country_id.map(CEN))
f["centroid_distance_km"] = haversine(f.clat1, f.clon1, f.clat2, f.clon2)
f = f.drop(columns=["lat1", "lon1", "lat2", "lon2", "clat1", "clon1", "clat2", "clon2"])
# 2. shared land border, 4. same sub-region (optional)
f["shared_border"] = [int(frozenset(p) in BORDERS) for p in zip(f.from_country_id, f.to_country_id)]
f["same_subregion"] = (f.from_country_id.map(SUBREG) == f.to_country_id.map(SUBREG)).astype(int)

# scoring regime (raw points are not comparable across regimes): before 1975 various systems, 1975-2015 12-point
# scale with a single combined result, from 2016 jury and televote award separate points
f["regime"] = np.select([f.year < 1975, f.year < 2016], ["1957-1974", "1975-2015"], default="2016+")

# within-edition normalisation (raw points are not comparable across scoring systems)
f["points_share"] = f.total_points / f.groupby(["year", "from_country_id"]).total_points.transform("sum")
f["points_z"] = f.groupby("year").total_points.transform(lambda s: (s - s.mean()) / s.std())

# --- sanity checks ---
for col in ["distance_km", "centroid_distance_km", "shared_border", "same_subregion"]:
    assert f[col].notna().all(), f"missing values in {col}"   # identical pair set for every measure
assert not f.duplicated(["year", "from_country_id", "to_country_id"]).any()
for h, succ in HISTORICAL_SUCCESSORS.items():                  # a historical entity must never compete with its own successors
    for y, g in f.groupby("year"):
        ids_y = set(g.from_country_id) | set(g.to_country_id)
        if h in ids_y and ids_y & succ:
            print(f"WARNING: {h} and its successors {ids_y & succ} both present in {y}")
print(f.shape, f.year.min(), f.year.max(), "| zero share:", round((f.total_points == 0).mean(), 3))
print(f.groupby("year").size().tail())
print("Check Rome-Paris km (capitals):", round(haversine(*CAP["it"], *CAP["fr"])),
      "| (centroids):", round(haversine(*CEN["it"], *CEN["fr"])))
print("Bordering pairs:", int(f.shared_border.sum()), "of", len(f), "rows |", len(BORDERS), "distinct country pairs")
print("Spearman capital vs centroid distance:", round(f.distance_km.corr(f.centroid_distance_km, method="spearman"), 3))

f.to_csv(PROC / "pairs_final.csv", index=False)

# ---------------------------------------------------------------- winners / finalists tables (extension)
# Contest-level attributes come from contestants.csv. It has NO language / solo-duo-group / musical features:
# code them manually or from a documented external source if you want them.
c = c_all
fin = c[c.place_final.notna()].copy()          # final rows only (contestants.csv also has semi-final rows)
# 1956 is left out: no votes were published, every non-winner is coded place 2 and each country sent two songs
fin = fin[fin.year.isin(f.year.unique())]
assert not fin.duplicated(["year", "to_country_id"]).any()
fin = fin[["year", "to_country_id", "to_country", "performer", "song", "running_final", "place_final",
           "points_final", "points_tele_final", "points_jury_final"]]

# per-recipient geography of the points actually received in the pairs table
t = f.copy()
t["pts_border"] = t.total_points * t.shared_border
t["pts_near"] = t.total_points * (t.distance_km <= NEAR_KM)
t["pts_x_cap"] = t.total_points * t.distance_km
t["pts_x_cen"] = t.total_points * t.centroid_distance_km
t["gives_points"] = t.total_points > 0
# "top" = the highest total this voter gave in that edition (ties count; since 2016 jury+televote totals can exceed 12)
t["is_top"] = (t.total_points > 0) & (t.total_points == t.groupby(["year", "from_country_id"]).total_points.transform("max"))
g = t.groupby(["year", "to_country_id"]).agg(
    points_pairs=("total_points", "sum"), n_voters_giving_points=("gives_points", "sum"), n_top_scores=("is_top", "sum"),
    _b=("pts_border", "sum"), _n=("pts_near", "sum"), _c=("pts_x_cap", "sum"), _m=("pts_x_cen", "sum")).reset_index()
g["share_points_border"] = g._b / g.points_pairs
g[f"share_points_within_{NEAR_KM}km"] = g._n / g.points_pairs
g["mean_voter_distance_km"] = g._c / g.points_pairs                     # points-weighted, capital distance
g["mean_voter_centroid_distance_km"] = g._m / g.points_pairs
g = g.drop(columns=["_b", "_n", "_c", "_m"])
fin = fin.merge(g, on=["year", "to_country_id"], how="left")

# ranks, jury/televote leaders (only meaningful from 2016), relative running position, margin over runner-up
fin["n_finalists"] = fin.groupby("year").to_country_id.transform("count")
fin["running_pos_rel"] = fin.running_final / fin.n_finalists
fin["rank_jury"] = fin.groupby("year").points_jury_final.rank(ascending=False, method="min")
fin["rank_tele"] = fin.groupby("year").points_tele_final.rank(ascending=False, method="min")
fin["led_jury"] = np.where(fin.rank_jury.notna(), fin.rank_jury == 1, np.nan)
fin["led_tele"] = np.where(fin.rank_tele.notna(), fin.rank_tele == 1, np.nan)
fin["is_winner"] = fin.place_final == 1
second = fin[fin.place_final == 2].groupby("year").points_final.max()
# margin = 0 for the 1969 four-way tie (no place-2 entry exists)
fin["margin_over_runner_up"] = np.where(fin.is_winner, fin.points_final - fin.year.map(second).fillna(fin.points_final), np.nan)
fin["regime"] = np.select([fin.year < 1975, fin.year < 2016], ["1957-1974", "1975-2015"], default="2016+")

# points_final (official) vs points_pairs (sum of the pairs used; 2023-2026 differ because the 'wld' televote rows were dropped)
diff = fin[(fin.points_pairs.notna()) & (fin.points_final != fin.points_pairs)]
print("Finalists whose official points differ from the pairs sum:", len(diff), "| years:", sorted(diff.year.unique()))
print("Finalists without any vote data (e.g. 1956):", int(fin.points_pairs.isna().sum()))

fin = fin.sort_values(["year", "place_final"])
fin.to_csv(PROC / "finalists_features.csv", index=False)
win = fin[fin.is_winner]
win.to_csv(PROC / "winners.csv", index=False)
print("Winners:", len(win), "rows,", win.year.nunique(), "editions | tie in:", sorted(win.groupby("year").size()[lambda s: s > 1].index))
