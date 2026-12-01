# Area-first PACE demo

Current entry point: `demo/serve.py`, <http://127.0.0.1:8795>.
Existing annotations, frozen NYCWalks/OSM inputs and fitted perception model
files remain unchanged. New area artifacts are under `outputs/pace_manhattan/`.

## An area is the result

`build_areas.py` polygonizes OSM street centre lines and selected named public
paths together with the Manhattan land boundary. Pavement crossings and unnamed
sidewalk lines are excluded from these dividers to avoid tiny road slivers.
The result is 5,612 street-bounded faces. Face adjacency requires a positive
shared boundary; point contact is insufficient. This is not a POI convex hull
or a constant-width buffer. Building footprints remain visible as context.

Grow adjacent faces, scoring theme quantity, theme density per hectare,
normalized primary-function entropy, geometric compactness and the selected
perception signal. Gains are compared per added reference walking cost. Keep
the highest scoring feasible prefix. New cell access is connected on the
existing NYCWalks graph, and traversed cells are closed over face adjacency.
This is a prototype heuristic, not a proof of globally optimal AOI boundaries.

Return at least two adjacent faces, a supported main theme, and **at least
three other primary functions**. Every POI has exactly one primary function;
overlapping fine themes do not inflate diversity. Unavailable queries return
an explanation rather than fabricated uses. Local theme-dense face groups
form up to three non-overlapping highlight patches.

The displayed reference walking time is an out-and-back coverage bound for
the selected representative access network, not an itinerary visiting every
POI or a claim that all stores can be toured within that time. The reference
walk is an Euler circuit on doubled actual walk segments, split at the snapped
origin. It is hidden by default. Store stays, real business entrances, wait
times and access permissions are not verified by this network.

## Themes, search and coordinates

14 declared OSM themes cover coffee, food, shopping, art, books, green space,
museums, heritage, markets, desserts, bars, second-hand/records, viewpoints and
street art. The theme selector shows these choices; availability is checked
when the user executes a search, and unsupported queries return an explanation.
Current fine-theme POIs: 16,045 records. OSM listings remain incomplete.

Map clicks, draggable origin markers, local search and optional browser
geolocation all resolve to a coordinate snapped to the nearest NYCWalks
segment. Browser location permission is requested only after clicking
"我的位置". There is no automatic geolocation or external geocoding. Search
uses 96,644 OSM address/place/street records plus named neighbourhood anchors.
Missing street addresses are explicitly reported as unrecorded, not silently
interpolated or sent to a third party.

## Visit windows and opening hours

Of the 16,045 current records, 7,837 have an OSM `opening_hours` expression.
The `opening-hours-py==2.1.6` parser handles weekday, date, holiday and overnight
rules with the explicit `America/New_York` timezone, country US, and place
coordinates for solar-time expressions. Nonexistent DST local times are
rejected. An arbitrary scheduled window may cross midnight and last up to
24 hours. "Now" uses the current New York minute and walking-budget duration.

A known-open POI must remain open throughout the **entire selected window**.
Known closures within the interval are excluded. Missing expressions, parser
failures or indeterminate states remain **unknown**, never open; a user may
exclude unknowns with the confirmed-hours checkbox. This whole-window rule
is conservative: a store open for only part of a long selected window may be
excluded. OSM hours are historic records, not a live confirmation by a business.
Scheduled windows are not availability guarantees or reservations.

Recommendation counts, mixed functions and available themes are recalculated
from the eligible POIs for each visit window. A 18:00–06:00 departure uses a
dark central map. Only known-open records emit subtle warm radial glows;
unknowns are displayed without those glows. Clickable POI cards disclose names,
recorded addresses, raw hours, availability status and the OSM source link.
No photos, prices, ratings or business descriptions are invented.

## Experiences and optional planning

Main-interface mood choices express intent: "去凑点热闹", "找个地方放空",
"边走边拍", "走得更自在". They map to the existing lively/boring,
lively/depressing, beautiful and perceived-safety signals, respectively.
Qualitative experience text uses the fitted relative signals and the actual
theme/functions. It is not an objective claim about safety or photographs.
The current beauty fallback lacks spatial discrimination, which is disclosed.
The perception model is not trained for time-of-day conditions; nighttime
opening filters and map styling do not constitute new nighttime visual scores.
Wealth is excluded from public model metadata, area scores and product copy.
Other model diagnostics remain in About instead of the main view.

"让 Agent 安排这段时间" opens an optional side panel. The user gives a total
time budget. Three styles choose theme-heavy, mixed-use or short exploration;
the local NYCWalks graph orders stops and reserves time beyond walking. Stop
counts follow explicit per-theme budget caps. Food plans of 30–60 minutes
select one quick-service place or small shop; if none fits, no food stop is
invented. The app reports walking and unallocated time without estimating
shop stays. With a valid server-side DeepSeek key, the Agent searches the web
at planning time for hours, finer type, real user ratings and official sites.
Each accepted external field must cite a URL returned by that search. No
rating appears without a supported source, and health grades are never used
as ratings. Missing, rejected or unavailable Agent results fall back to local
OSM data. A missing key leaves a clearly labelled local route. "随便逛逛"
draws a real feasible neighbourhood/theme query under the same constraints.

The food input can be narrowed by a cuisine from OSM's `cuisine` tag. Of the
5,663 food POIs in the current Manhattan snapshot, 4,253 have that tag. The
chosen cuisine participates in area scoring and pin selection; unlabelled
restaurants are not silently assigned a cuisine. No Yelp data is connected.

## Verification

Run `.venv/bin/python -B demo/check_areas.py`. Checks cover connected area faces
and walking segments, polygon validity, POI containment, mutually exclusive
function totals, diversity, reference-walk feasibility, strict known hours,
overnight/holiday rules, unknown/invalid expressions, DST rejection, snapping,
local search and the three planning styles. Native geolocation depends on
browser permission and was not exercised with the user's actual location.

The fixed-height interface opens with only a full-screen map and three basic
inputs. The optional time and mood controls are collapsed. Selecting a theme,
time or map origin does not run a recommendation: "探索片区" triggers it.
Afterwards, the inputs contract to a summary, and the area card places the
Agent planning button above a collapsed details section. Map pins and business
cards remain interactive; the reference route and technical notes are nested
within details. On narrow screens, the result becomes a bottom sheet. Long
lists scroll inside panels, not the page. The selected visit window is retained
for planner requests so a later "now" minute cannot silently change it.

The backdrop uses live OpenStreetMap Standard raster tiles for the current
viewport, with the required map attribution visible. A local EPSG:6538 to Web
Mercator calibration aligns the street-block boundaries and POI pins to those
tiles. The original local canvas map remains underneath if tiles cannot load.
The browser caches fetched tiles; the app does not prefetch or offer offline
tile downloads. Network access is needed for the detailed backdrop.
The OpenStreetMap Standard colors are lightly softened by a translucent white
overlay. The blue and charcoal panels follow the user-provided color reference.
