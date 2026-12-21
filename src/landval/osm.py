"""OpenStreetMap layers for the study area (downloaded once through the Overpass API, then stored locally)."""
from __future__ import annotations

import json
import time

import geopandas as gpd
import requests
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from .config import CRS, DISTRICT_NAME, LAYERS, PAD, PROVINCE_NAME, RAW

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
HEADERS = {"User-Agent": "landval-course-project/1.0 (CME434 GIS)"}

# layer name -> Overpass selectors (run inside the padded study-area bbox)
POI_LAYERS = {
    "schools": ['nwr["amenity"~"^(school|college|university|kindergarten)$"]'],
    "hospitals": ['nwr["amenity"~"^(hospital|clinic)$"]', 'nwr["healthcare"~"^(hospital|clinic|centre)$"]'],
    "parks": ['nwr["leisure"~"^(park|recreation_ground|playground|garden)$"]["access"!~"private"]'],
    "bus_stops": ['node["highway"="bus_stop"]', 'nwr["public_transport"="platform"]["bus"="yes"]'],
    "stations": ['nwr["railway"~"^(station|halt)$"]', 'nwr["amenity"~"^(bus_station|ferry_terminal)$"]',
                 'nwr["public_transport"="station"]'],
    "motorway_junctions": ['node["highway"="motorway_junction"]'],
    "settlements": ['node["place"~"^(town|village|suburb|quarter|neighbourhood)$"]'],
}
LINE_LAYERS = {
    "roads_main": ['way["highway"~"^(motorway|trunk|primary|motorway_link|trunk_link|primary_link)$"]'],
    "roads_all": ['way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|'
                  'living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"]'],
    "coastline": ['way["natural"="coastline"]'],
    "rivers": ['way["waterway"~"^(river|stream|canal)$"]'],
}
AREA_LAYERS = {
    "water_bodies": ['nwr["natural"="water"]', 'nwr["landuse"="reservoir"]'],
    "industrial": ['nwr["landuse"="industrial"]'],
}


def overpass(query: str, cache_name: str) -> dict:
    cache = RAW / f"osm_{cache_name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    last = None
    for attempt in range(20):
        url = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        try:
            r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=300)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                data = r.json()
                if "remark" in data and not data.get("elements"):
                    raise ValueError(data["remark"])
                cache.write_text(r.text, encoding="utf-8")
                return data
            last = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            last = repr(e)[:120]
        print(f"  overpass {url.split('/')[2]}: {last}, retrying")
        time.sleep(10 * (attempt // len(OVERPASS_MIRRORS) + 1))
    raise RuntimeError(f"Overpass failed: {last}")


def _ring_lines(el) -> list[LineString]:
    out = []
    for m in el.get("members", []):
        g = m.get("geometry")
        if m.get("type") == "way" and g and len(g) >= 2:
            out.append(LineString([(p["lon"], p["lat"]) for p in g]))
    return out


def _geom(el, kind: str):
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way" and "geometry" in el:
        pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
        if kind == "area" and len(pts) >= 4 and pts[0] == pts[-1]:
            return Polygon(pts)
        if kind == "point":
            ls = LineString(pts) if len(pts) > 1 else Point(pts[0])
            return ls.centroid if len(pts) < 4 or pts[0] != pts[-1] else Polygon(pts).representative_point()
        return LineString(pts) if len(pts) > 1 else None
    if el["type"] == "relation":
        lines = _ring_lines(el)
        if not lines:
            return None
        if kind == "line":
            return unary_union(lines)
        polys = list(polygonize(unary_union(lines)))
        if not polys:
            return None
        poly = unary_union(polys)
        return poly.representative_point() if kind == "point" else poly
    return None


def to_gdf(data: dict, kind: str) -> gpd.GeoDataFrame:
    rows = []
    for el in data.get("elements", []):
        g = _geom(el, kind)
        if g is None or g.is_empty:
            continue
        tags = el.get("tags", {})
        rows.append({"osm_id": f"{el['type'][0]}{el['id']}", "name": tags.get("name"),
                     "kind": next((tags[k] for k in ("amenity", "highway", "leisure", "railway", "public_transport",
                                                     "healthcare", "place", "natural", "waterway", "landuse")
                                   if k in tags), None),
                     "geometry": g})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return gdf.drop_duplicates("osm_id")


def district_boundary() -> gpd.GeoDataFrame:
    q = f"""[out:json][timeout:180];
area["name"="{PROVINCE_NAME}"]["admin_level"="4"]->.p;
rel(area.p)["boundary"="administrative"]["admin_level"="6"]["name"="{DISTRICT_NAME}"];
out geom;"""
    data = overpass(q, "boundary")
    el = data["elements"][0]
    poly = unary_union(list(polygonize(unary_union(_ring_lines(el)))))
    return gpd.GeoDataFrame({"name": [DISTRICT_NAME], "osm_id": [f"r{el['id']}"]}, geometry=[poly], crs="EPSG:4326")


def mahalle_boundaries(boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    q = f"""[out:json][timeout:180];
rel({boundary.osm_id.iloc[0][1:]});map_to_area->.d;
rel(area.d)["boundary"="administrative"]["admin_level"="8"];
out geom;"""
    data = overpass(q, "mahalle")
    rows = []
    for el in data["elements"]:
        polys = list(polygonize(unary_union(_ring_lines(el))))
        if polys:
            rows.append({"mahalle": el.get("tags", {}).get("name"), "osm_id": f"r{el['id']}",
                         "geometry": unary_union(polys)})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326").to_crs(CRS)
    full_area = gdf.area
    clipped = gdf.copy()
    clipped["geometry"] = gdf.intersection(boundary.to_crs(CRS).geometry.iloc[0])
    # drop neighbours of other districts that only touch the border
    clipped = clipped[clipped.area > 0.5 * full_area]
    return clipped.to_crs("EPSG:4326").reset_index(drop=True)


def download_all() -> None:
    boundary = district_boundary()
    utm = boundary.to_crs(CRS)
    minx, miny, maxx, maxy = utm.buffer(PAD).to_crs("EPSG:4326").total_bounds
    bbox = f"{miny:.5f},{minx:.5f},{maxy:.5f},{maxx:.5f}"
    gpkg = LAYERS / "osm.gpkg"
    gpkg.unlink(missing_ok=True)
    boundary.to_file(gpkg, layer="district", driver="GPKG")
    print("district area km²:", round(utm.area.iloc[0] / 1e6, 1))

    mah = mahalle_boundaries(boundary)
    mah.to_file(gpkg, layer="mahalle", driver="GPKG")
    print("mahalle polygons:", len(mah))

    for layers, kind in ((POI_LAYERS, "point"), (LINE_LAYERS, "line"), (AREA_LAYERS, "area")):
        for name, sels in layers.items():
            body = "".join(f"{s}({bbox});" for s in sels)
            q = f"[out:json][timeout:300];({body});out geom;"
            gdf = to_gdf(overpass(q, name), kind)
            if kind == "area":
                gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
            gdf.to_file(gpkg, layer=name, driver="GPKG")
            print(f"{name:20s} {len(gdf):6d} features")
            time.sleep(2)
