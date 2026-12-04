# WDS_EurovisionAnalysis

Analysis of geographical proximity and voting patterns in the Eurovision Song Contest (Web & Data Science 2026/27).

**Research question:** To what extent is geographical proximity associated with voting patterns in the Eurovision Song Contest?

Proximity is measured in three ways (capital-to-capital distance, centroid distance and shared land border) and the results are compared across measures. Notebook 03 extends the analysis to political events (Brexit, the 2022 invasion of Ukraine, October 2023) and to events that changed who votes or how (conflicts between participants, rule changes, EU enlargement and emigration, the break-up of Yugoslavia). Notebook 04 looks at the songs themselves: whether their theme, genre or type (ballad, mid-tempo, high-energy) is associated with a higher placement or a win. A short descriptive look at the winning songs is also included in notebook 01. All findings are associations, not causal effects.

## Main findings

- Closer countries give each other a larger share of their points under all three proximity measures: doubling the distance is associated with about 1.6 percentage points less of a voter's points, and bordering countries receive about 3.1 pp more (two-way fixed-effects model, notebook 02).
- The result holds across scoring regimes and robustness checks. Most of the border effect is general closeness, and the association is about twice as strong in the televote as in the jury vote.
- It is concentrated in a few strong regional relationships (Greece–Cyprus, Romania–Moldova, the Baltic, Nordic and former-Yugoslav countries), and countries that vote alike are close to each other.
- The introduction of televoting (1998) strengthened the role of geography, bloc voting and diaspora voting. Among the political events, only Israel's televote increase after October 2023 passes all the checks of notebook 03.
- The song's own theme, genre and type explain little of its placement (notebook 04): no association survives the correction for multiple tests. Since 2016, juries clearly favour ballads and low-energy songs, while the televote does not.

Each notebook ends with a conclusions section with the full results and limitations.

## Repository structure

```text
WDS_EurovisionAnalysis/
├── data/
│   ├── raw/          # downloaded source files (not committed, see .gitignore)
│   └── processed/    # analysis datasets built by src/prepare_data_final.py (committed)
├── figures/          # figures saved by the notebooks (prefix = notebook number)
├── notebooks/
│   ├── 01_data_exploration.ipynb         # Data inspection and validation
│   ├── 02_geographical_analysis.ipynb    # Geographical proximity and voting
│   ├── 03_event_analysis.ipynb           # Political events, voting rules and geography
│   └── 04_genre_theme_placement.ipynb    # Song type, genre and theme vs placement
├── src/
│   ├── prepare_data_final.py             # downloads the sources and builds data/processed/
│   └── song_attributes.py                # song genre, themes and audio features for notebook 04
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/prepare_data_final.py      # optional: data/processed/ is already committed
python src/song_attributes.py         # optional: notebook 04 runs it if its output is missing
jupyter notebook notebooks/            # then run 01, 02, 03 and 04 in order
```

The notebooks can be run from the repository root or from `notebooks/`. If the processed files are missing, each notebook runs `src/prepare_data_final.py` itself (notebook 01 also rebuilds them when they were produced by an older version of the script). In Google Colab the notebooks clone this repository automatically. Notebooks 01 and 02 also download a few raw files into `data/raw/` (the Spijkervet files and the Natural Earth country polygons, used for checks and maps), so an internet connection is needed on the first run.

## Data sources

| Source | What is used | Version | Downloaded |
|---|---|---|---|
| [Spijkervet/eurovision-dataset](https://github.com/Spijkervet/eurovision-dataset) | `votes.csv`, `contestants.csv`: Grand Finals 1957–2023 | latest GitHub release (tag `2023`) | 2026-11-18 |
| [EurovisionAPI/dataset](https://github.com/EurovisionAPI/dataset) | Grand Finals 2024–2026 (jury and televote points per country, bpm and key of each song) | release tag `2026.6` (pinned as `EA_TAG` in the script) | 2026-11-18 |
| [Nunes Amaral, Capozzi & Helbing (2026)](https://github.com/amarallab/RS-Open_Science-Breaking_the_Code), *Breaking the code: Multi-level learning in the Eurovision Song Contest*, R. Soc. Open Sci. 13: 251727 | Song attributes 1957–2023: genre scores from an audio classifier, themes tagged by GPT-4o, Spotify audio features | commit `cd6a4b1` (pinned as `AMARAL_COMMIT` in `src/song_attributes.py`) | 2026-12-04 |
| [Natural Earth](https://www.naturalearthdata.com/) via [nvkelso/natural-earth-vector](https://github.com/nvkelso/natural-earth-vector) | 10m populated places (capitals), 10m admin-0 countries (polygons, sub-regions) | commit `ca96624` (2022-06-02, pinned as `NE_COMMIT` in the script) | 2026-11-18 |

All sources are public. Natural Earth is public domain; check the licence of the two Eurovision datasets on their GitHub pages before redistributing the raw files. The Nunes Amaral et al. repository has no explicit licence: it is cited and downloaded on the fly into `data/raw/` (not committed), and its lyrics are never written to `data/processed/`.

## Processed data (`data/processed/`)

| File | Content |
|---|---|
| `pairs_final.csv` | One row per eligible voter → finalist pair in each Grand Final (38,781 rows, 1957–2026), including zero-point pairs; columns `distance_km`, `centroid_distance_km`, `shared_border`, `regime`, `points_share`, `points_z` |
| `finalists_features.csv` | One row per finalist of each edition, with geography-related features (share of points from bordering countries, mean voter distance, …) |
| `winners.csv` | The finalists with `place_final == 1` (72 rows: no contest in 2020, four joint winners in 1969) |
| `capitals_used.csv`, `centroids_used.csv`, `borders_used.csv` | The coordinates and borders actually used, for auditing |
| `new_editions_votes.csv`, `new_editions_finalists.csv` | The appended 2024–2026 finals, for auditing |
| `02_main_results.csv`, `02_robustness_table.csv` | Main estimates and robustness table written by notebook 02 |
| `03_event_analysis_summary.csv` | Summary of the event analyses written by notebook 03 |
| `song_attributes.csv` | One row per finalist 1957–2026 with genre, themes and Spotify features (empty for 2024–2026 and Bosnia & Herzegovina 1999), built by `src/song_attributes.py` |

## Methodological decisions

- **Grand Finals only.** Semi-finals are excluded because their voter sets differ.
- **Eligible pairs and zeros.** Voters are all countries voting in the final (including countries eliminated in the semi-finals); recipients are the finalists. Every eligible pair is kept, with `points = 0` when no points were given; self-votes are excluded.
- **Rest of the World televote** (2023 onwards) is excluded because it is not a country: 58 points per edition are not in the pair totals.
- **Historical entities.** Yugoslavia (`yu`) and Serbia & Montenegro (`cs`) use Belgrade for the capital distance and the union of their successor states for centroids and borders; West Germany is approximated by unified Germany (capital Berlin).
- **Proximity measures,** fixed before looking at the results and computed for the same pair set:
  1. `distance_km`: Haversine distance between capitals (Natural Earth "Admin-0 capital").
  2. `centroid_distance_km`: distance between polygon centroids computed in an equal-area projection (EPSG:6933), using mainland polygons only (polygons within 500 km of the largest one).
  3. `shared_border`: 1 if the mainland polygons are within 1 km of each other. Spain–Morocco counts as bordering (Ceuta and Melilla); sea neighbours such as Greece–Cyprus do not.

  The Natural Earth sub-region of each country is kept in `centroids_used.csv` (column `subregion`) and is used only to order countries in the notebook 02 heatmap, not as a proximity measure.
- **Scoring regimes:** `regime` is 1957–1974, 1975–2015 and 2016+ (separate jury and televote points, available only from 2016).

## Known limitations

- Every proximity measure is a proxy. Capital distance ignores where people live; centroids depend on territory shape (the centroids of Croatia and Israel fall outside the country, and Russia's lies in Siberia); borders ignore sea neighbours.
- 2024–2026 come from a different source than 1957–2023. The script checks the winners and total points of these editions against the official results.
- Voting rules, scoring systems and the number of participants changed over time, so raw points are not directly comparable across regimes.
- The data are observational: an association between proximity and points does not show that proximity causes voting preferences.
