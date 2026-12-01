"""Small, analytic checks for accessibility geometry and Infomap invariants."""

import numpy as np
from shapely.geometry import Point, LineString

from infomap_walk_accessibility import block_access, infomap_partition


def main():
    walks = [({"edge_id": "s", "u": "u", "v": "c", "length_m": 10.0},
              LineString([(0, 0), (10, 0)]))]
    places = [({"place_id": "p"}, Point(2, 3))]
    access, _, _ = block_access(walks, places, {"c", "u"})
    # Three metres off the segment, then eight or two metres along it.
    assert access["c"][0] == 11 and access["u"][0] == 5
    other_walks = [({"edge_id": "t", "u": "c", "v": "v", "length_m": 10.0},
                    LineString([(10, 0), (20, 0)]))]
    other, _, _ = block_access(other_walks, [({"place_id": "q"}, Point(18, 4))], {"c"})
    # Combined one-interface access is (3+8)+(8+4)=23 metres.
    assert (access["c"][:, None] + other["c"][None, :])[0, 0] == 23
    walks.append(({"edge_id": "disconnected", "u": "x", "v": "y", "length_m": 10.0},
                  LineString([(100, 0), (110, 0)])))
    disconnected, _, _ = block_access(walks, [({"place_id": "z"}, Point(102, 3))], {"c"})
    assert np.isinf(disconnected["c"][0])
    no_walk, _, _ = block_access([], places, {"c"})
    assert np.isinf(no_walk["c"][0])
    empty, _, _ = block_access(walks, [], {"c"})
    assert empty == {}
    ordered, assignments, _ = block_access(walks, places, {"c"})
    reordered, assignments_reordered, _ = block_access(list(reversed(walks)), places, {"c"})
    np.testing.assert_array_equal(ordered["c"], reordered["c"])
    assert assignments == assignments_reordered
    keys = ["a", "b", "c", "isolated"]
    edges = [{"blocks": ["a", "b"], "weight": 2}, {"blocks": ["b", "c"], "weight": 3}]
    first = infomap_partition(keys, edges, 13)["groups"]
    scaled = infomap_partition(keys, [{**r, "weight": r["weight"] * 1000} for r in edges], 13)["groups"]
    assert first == scaled and ("isolated",) in first
    print("PASS: analytic access and interface distances; missing data; disconnection; segment-order invariance; isolated nodes; global weight-scale invariance")


if __name__ == "__main__":
    main()
