# PACE — Place-Aware Citywalk Exploration

PACE answers a simple question: *"I have an hour near here — where is the
good stretch to wander, and how long do I need?"*

Instead of recommending shops (points) or routes (lines), PACE recommends
**areas**: connected, walkable districts with a boundary, a theme, and a
reference walking time. The recommended area is worth exploring on foot —
small storefronts, mixed uses, continuous sidewalks — and its quality is
checked against human judgments of street-level imagery, not just map data.

## Try the demo

**Project website:** [PACE on GitHub Pages](https://rowen37.github.io/PACE/)  
**Slides:** [view online](https://rowen37.github.io/PACE/slides/) ·
[PACE-final.pptx](demo/PACE-final.pptx)  
**Demo files and reproduction guide:** [demo/README.md](demo/README.md)

The published site is a minimal cover page linking to the quick-start guide
below and the slides. The full Manhattan recommender runs locally — clone,
fetch the
prepared data bundle (~54 MB) from the
[demo-data release](https://github.com/rowen37/PACE/releases/tag/demo-data-v1),
install six packages, and start the server:

```sh
curl -L -o pace-demo-data.tar.gz \
  https://github.com/rowen37/PACE/releases/download/demo-data-v1/pace-demo-data.tar.gz
tar -xzf pace-demo-data.tar.gz
python3.12 -m venv .venv
.venv/bin/python -m pip install -r demo/requirements.txt
.venv/bin/python -B demo/serve.py
```

Open http://127.0.0.1:8795. Pick a starting point anywhere in Manhattan,
choose what you feel like browsing (coffee, food, art, books, …) and how
long you want to walk. PACE grows a recommended area around you, shows its
boundary, highlights theme-dense corners, marks which places are open, and
can draft a visiting plan. Everything runs locally; no account, no tracking.
The optional agent planner uses a DeepSeek key from `.env.local` (gitignored);
without a key it falls back to recorded place data.

## How it works

1. **Data** — OpenStreetMap POIs and building footprints, the NYCWalks
   pedestrian network, OSM opening hours, and public Place Pulse street
   perception ratings. All frozen with SHA-256 manifests.
2. **Blocks** — Manhattan is cut into 5,612 street-bounded cells. POIs,
   buildings and walk segments are attached to the cell that contains them.
3. **Scoring** — each cell gets a "worth browsing" score: theme quantity,
   theme density, functional diversity and compactness. This is a fixed
   formula, not a trained model.
4. **Growth** — starting at your clicked origin, the system greedily adds
   adjacent cells that improve the score, while the walk network enforces a
   hard budget: the area's internal walking loop must fit your time at a
   strolling pace (4.5 km/h). An area is only returned if it is connected,
   has your theme plus at least three other kinds of activity.
5. **Serving** — the boundary is drawn, open shops are filtered by the
   chosen time window, and the reference walking time is shown honestly
   (walking only; shop stays are extra).

## Is it any good? (evaluation)

Two annotators rated 202 Manhattan blocks from street-view photos
(*browsing type*: browse / purpose / mixed / service / non-commercial).
Strict two-annotator consensus on 122 blocks is the frozen exam paper.
The same 122 origins each issue one query; all methods are scored identically.

| Method | Precision (share of captured human-rated "browse" blocks) |
| --- | --- |
| PACE's hand-crafted formula | **73%** (vs 66% random-placement base rate) |
| Same-size circle at the origin | 68% |
| Learned scorer (graph convolution on 93 labeled blocks) | adds nothing after training — it does not survive geographic transfer |
| Official business-district fences (BIDs) | no BID exists in either test window |

Negative-control tests found the real weakness, kept on record: from purely
residential origins the system still recommends thin retail instead of
saying "nothing worth browsing here" (fix registered, not yet shipped).

## Repository layout

```text
demo/         final project materials and interactive Manhattan recommender
  PACE-final.pptx   presentation slides
  site/       minimal cover page for GitHub Pages
  README.md   demo guide, sources, limitations, and reproduction steps
  data_prep/  build steps from raw snapshots to serving data
  engine/     the scoring + area-growth logic
  web/        the map interface
  evaluation/ image-based feature comparisons
experiments/
  annotation/  street-view labeling instrument (server, UI, question sets)
  consensus/   strict two-annotator label counting
  exam/        recommendation-quality benchmarks
  baselines/   learned baselines (kept as negative-result evidence)
data/annotations/  frozen human labels and exam papers (text committed;
                   street-view images stay local, hashed in manifests)
docs/         protocols, reports, slide deck, flow diagram
archive/      the earlier research workflow, moved intact — nothing deleted
```

## Setup notes

- Street-view image fetching needs `PACE_GSV_API_KEY` (Google) or
  `PACE_MAPILLARY_TOKEN`; keys are read from the environment only.
- Heavy artifacts (raw snapshots, street-view images, model outputs) are
  gitignored; their SHA-256 manifests are committed so anything can be
  verified or re-fetched.
- Historical research reports live in `docs/`; the archived research
  workflow lives in `archive/research_workflow_2026-11/`.
