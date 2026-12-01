# PACE — Place-Aware Citywalk Exploration

PACE recommends **walk-connected areas worth exploring on foot**, not routes
and not lists of places. A query is an origin, a theme and a walking budget;
the answer is a connected area boundary with a reference walking time, built
from map data alone and validated against independent human judgments of
street-level imagery.

## What runs today

The **Manhattan demo** (`demo/`, start with `.venv/bin/python demo/serve.py`
then open http://127.0.0.1:8795) recommends areas over the whole borough:
36,633 walk segments, 5,612 street-bounded cells, 16,045 themed POIs, offline
address/place search, OSM opening hours with a strict whole-window rule,
night mode, and an optional local-rules planner. Its method and limits are
documented in `demo/MANHATTAN_METHOD.md` and `demo/AREA_DEMO.md`.

## Repository layout

```text
demo/                 interactive Manhattan recommender
  data_prep/          fetch_city, build_city, train_city, build_areas,
                      business_hours, foursquare enrichment
  engine/             city_engine (graph + perception), area_engine
                      (area-first recommendation + planner)
  web/                city.html/css/js and the legacy SoHo browser
  evaluation/         visual-pilot scripts (map vs street-view features)
  serve.py            loopback-only entry point
experiments/          active evaluation pipeline
  annotation/         street-view annotation instrument (server, UI, points,
                      fetch, questions, dataset builders, safety checks)
  consensus/          strict two-annotator consensus counting
  exam/               recommendation-quality exams (v2 walkable-universe,
                      v3 three-way, balanced paper, Flushing negative probe)
  baselines/          learned baselines (linear graph convolution + ridge,
                      two-pole and ordinal variants)
data/
  annotations/        frozen human labels: nyc_streetview_v1 (research),
                      demo_stroll_eval_v1 (positive windows),
                      demo_stroll_neg_v1 (negative window),
                      demo_stroll_exam_merged_v1.json (balanced exam paper)
  raw/, processed/    frozen NYC snapshot and derived block inputs (gitignored;
                      SHA-256 manifests carry the record)
docs/                 protocols, experiment reports, slide deck, flow diagram
src/pace/             research model code (block-level, historical)
archive/
  research_workflow_2026-11/   the full 2026-11 research-line workflow
                      (block representations, SSL tournaments, partition
                      benchmarks, diagnostics) — kept intact as evidence;
                      entry points are unchanged, only relocated
```

## The evaluation chain (what the numbers say)

Human annotators rate blocks from street-view imagery on browsing mode
(`stroll`: five classes). Strict two-annotator consensus labels form the
independent exam paper — 122 blocks (46 browse / 27 non-commercial / 49
middle), frozen with SHA-256 before scoring. The same 122 origins each issue
one query; every method grows its answer in the same growth machine under
the same walkable-universe rules.

| Method | Per-query precision (balanced paper, 113 valid queries) |
| --- | --- |
| Hand-crafted statistics (demo default) | **0.732** vs 0.661 base rate (+7.1) |
| Footprint-matched circle baseline | 0.680 |
| Learned scorer (GCN, ordinal labels) | survives training-area CV (Spearman 0.43) but adds nothing in the machine (81/94 queries unchanged) |
| BID fence baseline | no BID exists in either exam window — itself a finding |

Negative-control windows show the honest failure mode: from non-commercial
origins in Flushing (protocol transplant) the growth shrinks instead of
fabricating; on-island Carnegie Hill exposes the real bug — 16/16 queries
recommended areas around 27 non-commercial blocks with zero refusals
("cannot recognize poverty"; an absolute-score threshold is the registered
fix).

Four independent experiments (Flushing held-out verdict, SSL tournament,
score-gate AUC 0.51→0.61, in-machine no-change) all point the same way:
learned representations do not survive geographic transfer here; the
hand-crafted composition formula stays the best scorer at zero label cost.

## Principles

1. **No hand-set thresholds** — every constant declares its provenance.
2. **Freeze before evaluate** — inputs, predictions and labels are hashed;
   results are superseded, never overwritten.
3. **Selection/audit separation** — the labels that choose a method are
   never the labels that grade it.
4. **Negative results are kept** — the archive preserves the full research
   workflow exactly because its failures carry evidence.

Street-view fetching requires `PACE_GSV_API_KEY` (Google) or
`PACE_MAPILLARY_TOKEN`; keys are never written to disk.
