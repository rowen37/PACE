# Manhattan demo: implemented method and limits

This is a deployment prototype, not an extension of the frozen PACE experiments.
It does not rewrite their inputs, labels, splits, or results.

## Data and coverage

- NYC DCP land-clipped borough boundary: `gthc-hcne`, Manhattan feature,
  retrieved from <https://data.cityofnewyork.us/resource/gthc-hcne.geojson>.
  The borough includes outlying islands, which remain separate walk components.
- Walk graph: existing `data/raw/nyc/2026-11-09/nycwalks.geojson`, EPSG:6538.
  Clip to the actual land geometry. Segments sharing original endpoints form
  an undirected line graph. Endpoint coordinates are rounded to 0.001 metres
  to remove floating point serialization noise, not to bridge missing links.
  Output: 36,633 segments, 24 components, 36,205 segments in the largest.
- Context: read-only local New York City OSM PBF, with input SHA-256 in
  `outputs/pace_manhattan/city.json`. Named amenities, shops, tourism and green
  places are mapped to six declared themes. No fabricated names or coordinates.
  Output: 15,616 theme places and 45,354 OSM building polygons. These counts
  describe mapped records, not complete business or building censuses.
- Perception: original human comparison file `votes_clean.csv`,
  <https://figshare.com/articles/dataset/Place_Pulse/11859993>, DOI
  `10.6084/m9.figshare.11859993.v1`, file 21739137. Of 1,565,723 rows,
  1,126 unique image locations are in the initial NYC-area bounding window,
  **444** fall inside the actual Manhattan boundary. There are 421–444
  locations per dimension. The original `place_id_*` fields identify cities;
  image IDs are `left`/`right`. The CSV latitude/longitude names are reversed
  for NYC, so coordinate ranges verify ordering. Only image IDs, coordinates
  and aggregate wins/counts are retained; no rater identifiers are saved.

## What the learned graph model does

Training targets are each location's original-human pairwise win fraction,
with a draw worth half a win. These are relative to sampled opponents; they
are not absolute scores, TrueSkill, crime risk, or contemporary visual ratings.

Each walk segment has features: named POI theme counts, nearest-associated
building count/area, length, graph degree, and orientation. Counts are log
transformed. The label-free deployment graph is standardized transductively;
bidirectional symmetric normalized adjacency includes self loops. Concatenate
local, one-hop, and two-hop graph features. A separate learned ridge regressor
predicts each of the six targets, with sqrt(comparison-count) sample weights.
No new visual encoder or image inference is claimed.

Model-selection grid, fixed before fitting: 0/1/2 hops and ridge alpha
1/10/100, plus a constant baseline. Spatial GroupKFold uses fixed 1 km cells,
five folds. Choose the lowest descriptive CV MSE; comparison targets at the
same location are aggregated before splitting. Hyperparameters are chosen
using these folds, so their scores are not an untouched final test. The global
comparison outcome mix, historic imagery, small samples and map time shift
are additional limits.

| Dimension | Locations | Selected estimator | CV MSE | Constant MSE |
| --- | ---: | --- | ---: | ---: |
| beautiful | 442 | constant fallback | .08157 | .08157 |
| lively | 444 | 2-hop graph ridge | .04252 | .05260 |
| boring | 426 | 2-hop graph ridge | .09272 | .09575 |
| depressing | 421 | 2-hop graph ridge | .10438 | .10862 |
| safety | 444 | non-graph ridge | .03552 | .03597 |
| wealthy | 432 | 1-hop graph ridge | .08925 | .08986 |

All inferred road values are explicitly marked as model predictions. Actual
human locations can be toggled independently on the map. Observations are
nearest-associated to walk segments; association distance is exposed. No
unbounded point interpolation is presented as additional human evaluation.

## Query and optimization

A query contains a clicked origin, theme, walking budget, and perception
preference. Theme matching is declared OSM tags or literal name/category
matching with Chinese aliases, not an unimplemented semantic embedding.

For segment i, use `sqrt(theme_count_i) * (1 + preference * quality_i)` as
the prize. `quality` is the arithmetic mean of predicted beauty, liveliness,
one minus boredom, and one minus depression. User preference is the explicit
tradeoff coefficient. Wealth and perceived safety do not enter the reward.
The square-root reward encodes diminishing marginal theme counts; it is an
explicit prototype objective, not an estimated user preference or an AOI
accuracy claim.

Starting at the snapped origin, repeatedly choose the shortest connecting
path with the largest additional prize per added metre that fits the remaining
budget. Recompute connectors from the growing set each iteration. This greedy
prize-collecting connected-subgraph heuristic is budget-feasible; it does not
prove global optimality. The root and every added segment remain connected.

The time bound is `2 * (sum(selected segment lengths) + origin access) / 75`,
using the existing PACE speed of 4.5 km/h. Any connected undirected network
can be covered by an out-and-back traversal, so this is a conservative
covering-walk bound. It is not a shortest tourist itinerary. POI access from
the path to an actual shop entrance, store visits, crossings and opening hours
are unmodelled. POI-to-line distances are displayed, not treated as proven
access paths. Missing links are never silently connected.

## What building footprints do

Buildings supply morphology features to the learned context model. For
display, associate each footprint to its nearest walk segment. For selected
segments, retain a footprint if its nearest geometric sight line to that
segment does not cross another building polygon. Union these first-row
footprints and show the connected walk lines separately. This creates
irregular building-level multi-polygons without filling a whole block or
wrapping everything in a constant-width buffer.

The result can have multiple polygons, because roads separate buildings.
Geometric frontage is not evidence of an entrance, commercial ground floor,
visibility from an actual camera, or access permission. The display says so.
Where no footprint is associated, the walk network remains visible rather
than fabricating a polygon. OSM multipolygon relation-only buildings may be
missing from the current way-based extraction.

## What remains unvalidated

A mechanism check toggled the perception preference from 0 to 1 for 16
origin/theme pairs (SoHo, Chelsea, Harlem, Inwood; coffee, art, food, shopping;
30-minute budget). Selected segment membership changed in only **2 of 16**
pairs. This shows the current perception term often has limited influence;
it does not establish an improvement. Exact set overlaps are recorded in
`outputs/pace_manhattan/perception_ablation.json`.

The feasibility check exercised 126 queries (seven origins, six themes,
15/30/60-minute budgets). All returned connected segment sets, respected the
covering-walk bound and produced valid footprint geometries. Theme pins
matched the requested declared category. HTTP checks also passed for gzip
city data, GeoJSON attachments, invalid origins and unknown routes.

This prototype does not establish recommendation accuracy, user satisfaction,
building-membership accuracy, or generalization to current visual perception
throughout Manhattan. Original PACE annotations remain suitable for local
case checks under their existing split rules, not for declaring full-island
success. Required next evaluation: POI-only versus graph/perception ablations,
same origin/budget/theme, and independent boundary/experience judgments.
