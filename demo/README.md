# PACE Manhattan walking demo

The current home page covers the entire Manhattan borough. The original SoHo
candidate browser remains at `/soho`. Both are local-only; original PACE
research snapshots and annotations remain unchanged.

Start the prepared demo:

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
.venv/bin/python -m pip install --target /private/tmp/pace_manhattan_deps osmium==4.3.2 opening-hours-py==2.1.6
.venv/bin/python -B demo/fetch_city.py
.venv/bin/python -B demo/build_city.py
.venv/bin/python -B demo/train_city.py
.venv/bin/python -B demo/build_areas.py
.venv/bin/python -B demo/enrich_cuisine.py
.venv/bin/python -B demo/check_areas.py
.venv/bin/python -B demo/check_agent.py
```

The city build currently reads the existing PACE NYCWalks snapshot and the
existing `../OpenCity/data/23_osm_extract/new_york_city-latest.osm.pbf` in
read-only mode. Generated artifacts are in `outputs/pace_manhattan/`.

## Original SoHo demo

Run from the repository root:

```sh
.venv/bin/python -B demo/build.py
.venv/bin/python -B demo/serve.py
```

Open <http://127.0.0.1:8795>. Change the port with `--port 8796`.
The server binds only to loopback and exposes the demo assets, generated
payload and existing SoHo images. It has no annotation-write endpoints.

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
