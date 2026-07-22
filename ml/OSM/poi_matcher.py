# =============================================================
# poi_matcher.py  —  Spatial enrichment for untagged buildings
#
# When a building has no functional tags of its own (just
# building=yes), this looks for the nearest standalone OSM point
# (amenity=, shop=, office=, ...) within a distance threshold and
# borrows its tags. This is an APPROXIMATION — nearest point within
# a radius, not true point-in-polygon — because the pipeline only
# keeps building centroids, not full footprint geometry.
#
# Every enrichment is tagged with '_poi_match_id' and
# '_poi_match_distance_m' so it stays distinguishable downstream
# from a building's own, directly-tagged classification.
# =============================================================

import math

from .classifier import classify_building

# Tag keys that make a standalone node a usable "function" signal.
# Mirrors the categories classify_building() already treats as
# authoritative (see maps.py) — kept in one place so the two stay
# in sync; edit here AND maps.py if you add a new category.
FUNCTIONAL_NODE_KEYS = [
    "amenity", "healthcare", "leisure", "tourism", "military", "office", "shop",
]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points, in meters."""
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def extract_poi_nodes(osm_data: dict) -> list[dict]:
    """
    Pulls standalone nodes carrying a functional tag out of a raw
    Overpass response. Returns a list of
    {'id': 'node/<id>', 'lat': .., 'lon': .., 'tags': {...}}.
    Elements without a functional key, or without coordinates, are skipped.
    """
    pois = []
    for el in osm_data.get("elements", []):
        if el.get("type") != "node":
            continue
        tags = el.get("tags", {})
        if not any(key in tags for key in FUNCTIONAL_NODE_KEYS):
            continue
        lat, lon = el.get("lat"), el.get("lon")
        if lat is None or lon is None:
            continue
        pois.append({"id": f"node/{el.get('id', '')}", "lat": lat, "lon": lon, "tags": tags})
    return pois


def find_nearest_poi(lat: float, lon: float, pois: list[dict], max_distance_m: float):
    """Returns (poi, distance_m) for the closest POI within max_distance_m, or (None, None)."""
    best, best_d = None, None
    for poi in pois:
        d = haversine_m(lat, lon, poi["lat"], poi["lon"])
        if d <= max_distance_m and (best_d is None or d < best_d):
            best, best_d = poi, d
    return best, best_d


def enrich_unknown_buildings(features: list[dict], osm_data: dict,
                             radius_m: float) -> list[dict]:
    """
    For every building Feature that classify_building() would call
    'unknown', looks for the nearest functional POI node (from the same
    raw osm_data) within radius_m and merges its tags into the building's
    own properties. Buildings that already classify successfully, or that
    have no POI close enough, are left untouched. Mutates and returns
    `features`.
    """
    pois = extract_poi_nodes(osm_data)
    if not pois:
        return features

    for feature in features:
        cls, _ = classify_building(feature["properties"])
        if cls != "unknown":
            continue

        lon, lat = feature["geometry"]["coordinates"]
        poi, dist = find_nearest_poi(lat, lon, pois, radius_m)
        if not poi:
            continue

        # building's own tags win on key conflicts; poi tags fill the gaps
        merged = {**poi["tags"], **feature["properties"]}
        merged["_poi_match_id"]         = poi["id"]
        merged["_poi_match_distance_m"] = round(dist, 1)
        feature["properties"] = merged

    return features
