"""Prepare a neutral Hangzhou Zhongshan North Road familiar-place map.

Uses a saved OSM API snapshot, WGS84 -> UTM51N. No NYC projection,
commercial-area polygon, model output or human answers are loaded.
"""
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon, box, mapping
from shapely.ops import polygonize, transform, unary_union

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data/raw/hangzhou/2026-11-18"
OUTPUT = REPO / "outputs/hangzhou_zhongshan_reference_v2"
DIVIDERS = {"primary", "secondary", "tertiary", "residential", "unclassified", "living_street", "pedestrian", "service", "footway", "path", "steps", "cycleway"}


def parts(geom):
    if geom.geom_type == "LineString" and not geom.is_empty:
        return [geom]
    return [line for g in getattr(geom, "geoms", []) for line in parts(g)]


def build():
    source = RAW / "zhongshan_context.osm"
    manifest = json.loads((RAW / "download_manifest.json").read_text())
    to_m = Transformer.from_crs(4326, 32651, always_xy=True).transform
    to_ll = Transformer.from_crs(32651, 4326, always_xy=True).transform
    window = transform(to_m, box(*manifest["bbox_wgs84"]))
    x0, _, _, y0 = window.bounds
    def xy(c):
        return [round(c[0]-x0, 2), round(y0-c[1], 2)]
    root = ET.parse(source).getroot()
    nodes = {int(n.attrib["id"]): (float(n.attrib["lon"]), float(n.attrib["lat"])) for n in root.findall("node")}
    tags_of = lambda item: {t.attrib["k"]: t.attrib["v"] for t in item.findall("tag")}
    roads, dividers, context, landmarks = [], [window.boundary], [], []
    for way in root.findall("way"):
        tags = tags_of(way)
        refs = [int(n.attrib["ref"]) for n in way.findall("nd")]
        if len(refs)<2 or any(n not in nodes for n in refs):
            continue
        coords = [nodes[n] for n in refs]
        line = transform(to_m, LineString(coords))
        name = tags.get("name:zh") or tags.get("name", "")
        if "highway" in tags:
            if tags["highway"] in {"construction", "proposed", "platform"}:
                continue
            elevated = tags.get("bridge") not in (None,"no") or tags.get("layer", "0").lstrip("-").isdigit() and int(tags.get("layer","0"))!=0
            tunnel = tags.get("tunnel") not in (None,"no")
            if tunnel:
                continue
            for clipped in parts(line.intersection(window)):
                roads.append({"id": way.attrib["id"], "name": name, "highway": tags["highway"],
                              "target": name=="中山北路", "elevated": bool(elevated),
                              "coords": [xy(c) for c in clipped.coords], "length_m": clipped.length})
                if (tags["highway"] in DIVIDERS and not elevated
                        and tags.get("access") not in ("private", "no") and tags.get("foot") != "no"):
                    dividers.append(clipped)
        if len(coords)>=4 and coords[0]==coords[-1] and (tags.get("natural")=="water" or tags.get("leisure") in {"park","garden"}):
            polygon = transform(to_m, Polygon(coords))
            if polygon.is_valid:
                polygon=polygon.intersection(window)
                for part in ([polygon] if polygon.geom_type=="Polygon" else getattr(polygon,"geoms",[])):
                    if part.geom_type=="Polygon":
                        context.append({"kind": "water" if tags.get("natural")=="water" else "park", "name": name,
                                        "rings": [[xy(c) for c in ring.coords] for ring in [part.exterior,*part.interiors]]})
        if name and tags.get("amenity") in {"hospital","school","college","university","place_of_worship","theatre","library","marketplace"}:
            point=line.interpolate(.5,normalized=True)
            if window.contains(point):landmarks.append({"name": name, "xy": xy((point.x,point.y))})
    for n in root.findall("node"):
        tags=tags_of(n);name=tags.get("name:zh") or tags.get("name")
        if name and (tags.get("railway") in {"station","halt"} or tags.get("amenity") in {"hospital","school","marketplace"} or tags.get("place") in {"square","neighbourhood"}):
            p=transform(to_m, Point(nodes[int(n.attrib["id"])]))
            if window.contains(p):landmarks.append({"name":name,"xy":xy((p.x,p.y))})
    polygons=sorted(polygonize(unary_union(dividers)),key=lambda p:(-p.representative_point().y,p.representative_point().x,p.wkb))
    units=[]
    for i,polygon in enumerate(polygons,1):
        point=polygon.representative_point()
        units.append({"type":"Feature","geometry":mapping(transform(to_ll,polygon)),
                      "properties":{"unit_id":f"H{i:03d}","area_m2":polygon.area,
                                    "window_edge":polygon.boundary.intersection(window.boundary).length>0},
                      "rings":[[xy(c) for c in ring.coords] for ring in [polygon.exterior,*polygon.interiors]],
                      "label_xy":xy((point.x,point.y))})
    if not any(r["target"] for r in roads):raise ValueError("Target road missing from real OSM geometry")
    protocol={"version":"hangzhou_zhongshan_reference_v2","area":"hangzhou_zhongshan_north",
              "source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"download":manifest,
              "projection":"EPSG:32651","display_origin_m":[x0,y0],
              "divider_highways":sorted(DIVIDERS),
              "units":"faces enclosed by mapped public at-grade roads and paths, including unnamed alleys; window-edge faces flagged",
              "freehand":"arbitrary user-drawn polygons, independently stored; not snapped to inferred faces",
              "purpose":"neutral familiar-place pilot, not a prediction or benchmark result",
              "labels":{"inside":"definitely belongs","outside":"definitely outside","uncertain":"uncertain or mixed within this face"},
              "unlabeled":"unknown, never negative","official_AOI_boundary_used":False,"model_output_used":False,
              "limitations":["OSM coverage and POI names may be incomplete or stale","road-enclosed faces may be too coarse; uncertain is allowed","observation window is not an AOI boundary","no street-view collection or learned perception layer in this pilot"]}
    dataset_id=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    focus_points={}
    from shapely.ops import nearest_points
    target_lines=unary_union([LineString(r['coords']) for r in roads if r['target']])
    for name in ['凤起路','体育场路','庆春路']:
        matches=[LineString(r['coords']) for r in roads if r['name']==name]
        if matches:
            pair=nearest_points(target_lines,unary_union(matches))
            focus_points[name]=[round(pair[0].x,2),round(pair[0].y,2)]
    payload={"dataset_id":dataset_id,"area":protocol["area"],"title":"杭州 · 中山北路","units":units,
             "roads":roads,"context":context,"landmarks":landmarks,"manifest":protocol,
             "bounds":[0,0,window.bounds[2]-window.bounds[0],window.bounds[3]-window.bounds[1]],"focus_points":focus_points}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/"map_data.json").exists() and json.loads((OUTPUT/"map_data.json").read_text())["dataset_id"]!=dataset_id:
        raise ValueError("Existing map differs; preserve it and use a new output version")
    (OUTPUT/"map_data.json").write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":")))
    (OUTPUT/"protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n")
    template=(REPO/"experiments/place_reference.html").read_text()
    client=(REPO/"experiments/place_reference_client.js").read_text()
    (OUTPUT/"index.html").write_text(template.replace("__DATA__",json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")).replace("__CLIENT__",client))
    print(json.dumps({"output":str(OUTPUT),"dataset_id":dataset_id,"units":len(units),"roads":len(roads),"target_road_parts":sum(r["target"] for r in roads),"landmarks":len(landmarks)},ensure_ascii=False))
    return payload


if __name__=="__main__":build()
