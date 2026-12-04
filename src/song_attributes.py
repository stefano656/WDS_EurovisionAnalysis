"""Song-level attributes (genre, themes, audio features) for every Grand Final entry 1957-2023.

Run from the repo root AFTER prepare_data_final.py:   python src/song_attributes.py

Source: Nunes Amaral, Capozzi & Helbing (2026), "Breaking the code: Multi-level learning in the Eurovision Song
Contest", R. Soc. Open Sci. 13: 251727. Data: github.com/amarallab/RS-Open_Science-Breaking_the_Code, pinned to
commit AMARAL_COMMIT below so the numbers never change under us. The repository has no explicit licence: we cite it,
download it on the fly and do NOT commit it (data/raw/ is git-ignored). Their CSV also contains the lyrics, which are
copyrighted: only the columns listed in KEEP are written to data/processed/.

What the source provides (how THEY built it, see the paper):
  * genre scores: an audio classifier from Hugging Face (wav2vec2 fine-tuned on GTZAN) gives a score for each of 10
    genres (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock); the 5 highest are kept.
  * themes: GPT-4o tagged each song with up to three of the Henard & Rossetti themes (Aspiration, Breakup, ...).
  * audio features from Spotify (danceability, energy, valence, acousticness, tempo, ...), collected before
    Spotify restricted its API.  Spotify features describe the studio version, not the live performance.

Our own definitions (fixed here, before any result is looked at):
  * genre_macro: the three macro-categories of the paper -> Pop = pop + disco, Rock = rock + metal,
    Other = the remaining six; a song gets the macro-category with the highest summed score.
  * theme_<name>: 1 if GPT-4o assigned that theme. The 11 themes used by the paper; 'Jaded' is dropped as in the
    paper (< 5 % of songs) and the ~60 one-off labels GPT-4o invented (Love, Hope, ...) are ignored.
"""
from pathlib import Path
import urllib.request
import numpy as np, pandas as pd

RAW, PROC = Path("data/raw"), Path("data/processed")
RAW.mkdir(parents=True, exist_ok=True)
AMARAL_COMMIT = "cd6a4b1a3763efc3447a4aaf5ba285a2d1a9fc2f"     # 2 April 2026
BASE = f"https://raw.githubusercontent.com/amarallab/RS-Open_Science-Breaking_the_Code/{AMARAL_COMMIT}/Data/"
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
MACRO = {"Pop": ["pop", "disco"], "Rock": ["rock", "metal"],
         "Other": ["blues", "classical", "country", "hiphop", "jazz", "reggae"]}
THEMES = ["Aspiration", "Inspiration", "Nostalgia", "Loss", "Desire", "Escapism", "Pain", "Breakup",
          "Confusion", "Desperation", "Rebellion"]
AUDIO = ["danceability", "energy", "valence", "acousticness", "tempo"]
NAME_FIX = {"Bosnia and Herzegovina": "Bosnia & Herzegovina", "Serbia and Montenegro": "Serbia & Montenegro",
            "Czech Republic": "Czechia"}

for f in ["dataset_genre_spotify.csv", "data_topics.csv"]:
    dest = RAW / "amaral" / AMARAL_COMMIT[:7] / f
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + f, dest)
src = RAW / "amaral" / AMARAL_COMMIT[:7]
g = pd.read_csv(src / "dataset_genre_spotify.csv")
t = pd.read_csv(src / "data_topics.csv")[["ID", "topics"]]
assert g.ID.is_unique and t.ID.is_unique
a = g.merge(t, on="ID", validate="one_to_one")
a["nation"] = a["country_of_origin"].replace(NAME_FIX)     # NB: "country" is a GENRE score in this file
assert not a.duplicated(["year", "nation"]).any()

# ---- genre
sc = a[GENRES].fillna(0)                                   # genres outside a song's top 5 are missing -> score 0
a["genre_top"] = sc.idxmax(axis=1)
macro = pd.DataFrame({k: sc[v].sum(axis=1) for k, v in MACRO.items()})
a["genre_macro"] = macro.idxmax(axis=1)
a["genre_macro_conf"] = macro.max(axis=1)                   # share of the classifier's score in the chosen class
for k in MACRO:
    a[f"genre_score_{k.lower()}"] = macro[k]

# ---- themes
tags = a.topics.fillna("").apply(lambda s: {x.strip() for x in s.split(",") if x.strip()})
for th in THEMES:
    a[f"theme_{th.lower()}"] = tags.apply(lambda s: int(th in s))
a["n_themes"] = a[[f"theme_{th.lower()}" for th in THEMES]].sum(axis=1)

KEEP = (["year", "nation", "song", "language", "main_language", "genre_top", "genre_macro", "genre_macro_conf"]
        + [f"genre_score_{k.lower()}" for k in MACRO] + [f"theme_{th.lower()}" for th in THEMES] + ["n_themes"] + AUDIO)
a = a[KEEP].rename(columns={"song": "song_amaral"})

# ---- join with the finalists table (1957-2023; the source stops at 2023)
fin = pd.read_csv(PROC / "finalists_features.csv")
# both sources use "Czech Republic" in some years and "Czechia" in others: join on one spelling
fin["nation"] = fin["to_country"].replace({"Czech Republic": "Czechia"})
m = fin[["year", "to_country_id", "to_country", "nation", "place_final"]].merge(
    a, on=["year", "nation"], how="left").drop(columns="nation")
cov = m[m.year <= 2023]
print("Finalists 1957-2023:", len(cov), "| with attributes:", int(cov.genre_macro.notna().sum()))
print("Not found:", cov[cov.genre_macro.isna()][["year", "to_country"]].values.tolist())
print("Finalists 2024-2026 (outside the source):", int((m.year > 2023).sum()))
print("Genre (macro):", cov.genre_macro.value_counts().to_dict())
m.drop(columns=["place_final"]).to_csv(PROC / "song_attributes.csv", index=False)
print("Written", PROC / "song_attributes.csv", m.shape)
