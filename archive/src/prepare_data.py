"""Week 1 – build the analysis dataset: eligible voter->recipient pairs (finals only) with distance.
Run from the repo root:  python src/prepare_data.py
Source: Spijkervet Eurovision dataset, GitHub releases (record the download date in the README!).
"""
from pathlib import Path
import numpy as np, pandas as pd, urllib.request

RAW, PROC = Path("data/raw"), Path("data/processed")
RAW.mkdir(parents=True, exist_ok=True); PROC.mkdir(parents=True, exist_ok=True)
BASE = "https://github.com/Spijkervet/eurovision-dataset/releases/latest/download/"
for f in ["votes.csv", "contestants.csv"]:
    if not (RAW / f).exists():
        urllib.request.urlretrieve(BASE + f, RAW / f)

# Capital-city coordinates from Natural Earth 10m "populated places" (public domain), via the
# nvkelso/natural-earth-vector mirror on GitHub. Only features of class 'Admin-0 capital' are used.
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_populated_places_simple.geojson"
NE_FILE = RAW / "ne_10m_populated_places_simple.geojson"
if not NE_FILE.exists():
    urllib.request.urlretrieve(NE_URL, NE_FILE)
import json
_ne = json.load(open(NE_FILE, encoding="utf-8"))["features"]
_cap = {}
for _f in _ne:
    _p = _f["properties"]
    if _p["featurecla"] == "Admin-0 capital":
        _cap.setdefault(_p["iso_a2"], (_p["name"], _p["latitude"], _p["longitude"]))
# Eurovision country id -> ISO 3166-1 alpha-2. DECISIONS (document in README):
#   yu (Yugoslavia, 1961-92) and cs (Serbia & Montenegro, 2004-06) -> Serbia's capital (Belgrade);
#   'gb' -> 'GB'; everything else -> upper-case id.
ISO = {"yu": "RS", "cs": "RS"}
ids = sorted(set(pd.read_csv(RAW / "votes.csv").from_country_id) - {"wld"})
CAP = {}
for i in ids:
    name, lat, lon = _cap[ISO.get(i, i.upper())]
    CAP[i] = (lat, lon)
pd.DataFrame([{"eurovision_id": i, "capital": _cap[ISO.get(i, i.upper())][0], "lat": CAP[i][0], "lon": CAP[i][1]}
              for i in ids]).to_csv(PROC / "capitals_used.csv", index=False)

def haversine(lat1, lon1, lat2, lon2, R=6371.0088):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2-p1)/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(np.radians(lon2-lon1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

v = pd.read_csv(RAW / "votes.csv")
f = v[v["round"] == "final"].copy()

# 'wld' (Rest of the World, 2023 televote) has no capital -> excluded, to be documented
f = f[(f.from_country_id != "wld") & (f.to_country_id != "wld")]
# the file already contains the full grid INCLUDING zeros AND self-vote rows -> drop self rows
f = f[f.from_country_id != f.to_country_id]

f["lat1"], f["lon1"] = zip(*f.from_country_id.map(CAP))
f["lat2"], f["lon2"] = zip(*f.to_country_id.map(CAP))
f["distance_km"] = haversine(f.lat1, f.lon1, f.lat2, f.lon2)
f = f.drop(columns=["lat1","lon1","lat2","lon2"])

# within-edition normalisation (raw points are not comparable across scoring systems)
f["points_share"] = f.total_points / f.groupby(["year","from_country_id"]).total_points.transform("sum")
f["points_z"] = f.groupby("year").total_points.transform(lambda s: (s - s.mean()) / s.std())

# --- sanity checks ---
assert f.distance_km.notna().all()
assert not f.duplicated(["year","from_country_id","to_country_id"]).any()
print(f.shape, f.year.min(), f.year.max(), "| zero share:", round((f.total_points==0).mean(), 3))
print(f.groupby("year").size().tail())
print("Check Rome-Paris km:", round(haversine(*CAP["it"], *CAP["fr"])))

f.to_csv(PROC / "pairs_final.csv", index=False)
