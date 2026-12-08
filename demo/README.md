# PACE Manhattan walking demo

## Final project links

- **GitHub repository:** <https://github.com/rowen37/PACE>
- **Published project website:** <https://rowen37.github.io/PACE/>
- **Slides:** [PACE-final.pptx](PACE-final.pptx) — viewable online at
  <https://rowen37.github.io/PACE/slides/> (rendered pages, no download needed)
- **Demo data bundle (one-time download):**
  [pace-demo-data.tar.gz](https://github.com/rowen37/PACE/releases/tag/demo-data-v1)
- **Static site source:** [site/](site/)

The published website is a minimal cover page (mirroring the title slide of
`PACE-final.pptx`) linking to the quick-start guide and the slide deck
([site/slides/](site/slides/), rendered as browsable HTML pages). GitHub
Pages serves only static files, so the Manhattan recommender and optional
planning agent below run with the local Python service. Original research
snapshots and annotations remain unchanged. Street-view photographs are
excluded from the published site.

The landing page source lives in [site/](site/) — a single page mirroring
the title slide of `PACE-final.pptx` — and is deployed by
`.github/workflows/pages.yml`.

## Quick start (clone and run)

The engine data (~54 MB, gitignored) is distributed as a GitHub release asset.
From the repository root:

```sh
# 1. Fetch the prepared data (one-time; fills outputs/pace_manhattan/ and outputs/pace_demo/)
curl -L -o pace-demo-data.tar.gz \
  https://github.com/rowen37/PACE/releases/download/demo-data-v1/pace-demo-data.tar.gz
tar -xzf pace-demo-data.tar.gz

# 2. Install the six runtime packages (Python 3.11+, 3.12 tested)
python3.12 -m venv .venv
.venv/bin/python -m pip install -r demo/requirements.txt

# 3. Run
.venv/bin/python -B demo/serve.py
```

Open <http://127.0.0.1:8795>. Pick a starting point anywhere in Manhattan,
choose a theme and a time budget, and PACE grows a recommended area around you.
The original SoHo candidate browser stays at `/soho` (street-view photographs
are not distributed; block records and consensus labels still load).

Optional: place `DEEPSEEK_API_KEY=...` in a `.env.local` file at the repository
root to enable the agent planner's sourced place research. The file is
gitignored; without it the planner degrades to recorded place data.

## Local Manhattan recommender

The current local home page covers the entire Manhattan borough. The original
SoHo candidate browser remains at `/soho`.

Start the prepared demo (after the quick start above):

```sh
.venv/bin/python -B demo/serve.py
```

Optional DeepSeek place research uses `DEEPSEEK_API_KEY` from the server
environment or a local `.env.local` file at the repository root. That file is
gitignored; never put the key in the browser bundle. The route itself remains
validated by the local walking graph. At planning time the Agent searches for
opening hours, specific shop type, user ratings and the official website;
external facts are shown only when the response includes a source URL returned
by the search. Missing details stay blank. A rejected key shows a local fallback.
Food cuisine labels and the optional cuisine filter come from OSM's `cuisine`
tag in the prepared Manhattan data. OSM website tags are also retained. Yelp
enrichment has not been connected.

The product question is: when someone has only 15–120 minutes nearby, where can
they explore without wasting that gap? The input is total time available, not
walking time. Planning limits stop counts by theme and budget; food at 30–60
minutes means one quick-service place or small shop. The route reports walking
time and time left free, without predicting how long a shop visit will take.

Open <http://127.0.0.1:8795>. The current page recommends connected **areas**,
with theme/mixed-function POIs, local highlights, draggable snapped origins,
offline address/place search, arbitrary New York visit windows and night mode.
The reference walk is hidden by default. See [AREA_DEMO.md](AREA_DEMO.md) for
the current interface and constraints, and [MANHATTAN_METHOD.md](MANHATTAN_METHOD.md)
for the original graph/perception model and the earlier route-oriented version.

To reproduce the new data preparation (network access needed only for fetch):

```sh
.venv/bin/python -m pip install opening-hours-py==2.1.6
.venv/bin/python -m pip install --target /private/tmp/pace_manhattan_deps osmium==4.3.2
.venv/bin/python -B demo/data_prep/fetch_city.py
.venv/bin/python -B demo/data_prep/build_city.py
.venv/bin/python -B demo/data_prep/train_city.py
.venv/bin/python -B demo/data_prep/build_areas.py
.venv/bin/python -B demo/enrich_cuisine.py
.venv/bin/python -B demo/data_prep/check_areas.py
.venv/bin/python -B demo/check_agent.py
```

The city build currently reads the existing PACE NYCWalks snapshot and the
existing `../OpenCity/data/23_osm_extract/new_york_city-latest.osm.pbf` in
read-only mode. Generated artifacts are in `outputs/pace_manhattan/`.

## Public deployment (self-hosting)

`demo/serve.py` has a public mode for anyone who wants to self-host the demo:

- `PACE_PUBLIC=1` binds `0.0.0.0` (port from `PORT`, default 8795), disables
  the SoHo page, `/api/demo`, street-view images and the Foursquare
  configuration endpoint, and rate-limits the agent endpoints (6/hour per IP,
  60/hour global; tunable via `PACE_PLAN_PER_IP_HOUR` / `PACE_PLAN_GLOBAL_HOUR`).
- Public mode answers from recorded OSM data only. `DEEPSEEK_API_KEY` is
  optional (set it as an environment variable or secret); without it the
  agent planner degrades gracefully to the recorded place data.

A ready-made Docker image can be built from `demo/deploy/Dockerfile`
(six runtime packages from `demo/requirements.txt`; the research stack in
the top-level `requirements.txt` is not installed). Hugging Face Spaces
with a Docker SDK now requires a PRO subscription; with one,
`demo/deploy/push_space.py` creates and updates a Space in one command:

```sh
HF_TOKEN=hf_... .venv/bin/python demo/deploy/push_space.py --space USERNAME/pace-demo
```

The four engine data files in `outputs/pace_manhattan/` (~54 MB, gitignored)
are shipped in the `demo-data-v1` release asset, not in the Git repository.

## Original SoHo demo

Run from the repository root:

```sh
.venv/bin/python -B demo/build.py
.venv/bin/python -B demo/serve.py
```

Open <http://127.0.0.1:8795>. Change the port with `--port 8796`.
By default the server binds only to loopback and exposes the demo assets,
generated payload and existing SoHo images. It has no annotation-write
endpoints. The public mode used by the hosted demo is described above.

The demo uses the frozen `outputs/soho_aoi_candidates_v1/preview_data.json`
candidate bank. It requires the existing processed SoHo walk layer and the
local `nyc_streetview_v1` annotations and image files; these research inputs
are not bundled here. Generated display data lives in `outputs/pace_demo/`.

## Interactions

- Filter candidates by a 15–180 minute walking budget.
- Rank by the existing conductance, or by a selected broad POI category's share.
- Browse six representative candidates or the full filtered bank. The existing
  preview's 0.75 Jaccard gallery suppression affects presentation only.
- Pan and zoom the map, toggle POIs and click member blocks.
- View block-associated photographs and two-annotator consensus, including
  explicit missing or non-consensus states; enlarge and cycle photographs.
- Export the selected polygon as GeoJSON with its time assumption and source ID.

## Interpretation

Time follows the existing E4 display proxy: the sum of member blocks' attached
walk-segment lengths divided by 75 metres/minute (4.5 km/h). It is not an
optimized route or a duration including shop visits and crossing waits.

POI totals include all categories, including business services. These are
not counts of walk-in shops. Candidate boundaries are block unions, with
the limitations of that spatial unit. Human labels do not enter this demo's
candidate generation, budget filtering or ranking. Original-question consensus
uses the existing evaluation helpers: annotators 001 and 002 must agree on a
non-X value. Photos are associated with blocks; specific-street visibility has
not been verified. The demo displays evidence, not a newly measured accuracy.

Imagery remains local, as specified by the repository's image-storage convention.
No remote map, API key, new package, or network connection is needed to browse.
