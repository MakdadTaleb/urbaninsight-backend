# =============================================================
# pipeline.py — Backend-facing entry point for ml/OSM.
# No image, no drawing, no local files. Takes a bbox, returns a
# final CLASSIFIED GeoJSON FeatureCollection (solution 3: tag →
# POI-match → statistical-default layers), ready to hand to
# utils/storage.py's upload_geojson().
# renderer.py stays untouched for standalone/manual visualization
# use (main.py) — this file does not import it.
# =============================================================

from .fetcher import fetch_osm_buildings, overpass_to_geojson
from .classifier import classify_building, detect_granularity, apply_statistical_default
from .poi_matcher import find_nearest_poi
from .config import (ENABLE_POI_ENRICHMENT, POI_MATCH_RADIUS_M,
                   ENABLE_STATISTICAL_FALLBACK, STATISTICAL_FALLBACK_CLASS)


def classify_geojson_features(features: list[dict],
                              enable_fallback: bool = ENABLE_STATISTICAL_FALLBACK,
                              fallback_class: str = STATISTICAL_FALLBACK_CLASS) -> list[dict]:
    """
    Runs classify_building() (+ the statistical fallback) on every feature
    and writes the result INTO each feature's own properties — there's no
    CSV or image left to carry it. Uses an underscore prefix on the keys
    we compute ('_class', '_reason', '_classification_source'), matching
    the '_poi_match_id' / '_poi_match_distance_m' convention poi_matcher.py
    already uses, so real OSM tags stay distinguishable from our output.
    """
    for feature in features:
        tags = feature["properties"]
        cls, reason = classify_building(tags)

        if tags.get("_poi_match_id"):
            source = "poi_match"
        elif cls != "unknown":
            source = "tag"
        else:
            source = "no_data"

        if cls == "unknown" and enable_fallback:
            cls, reason = apply_statistical_default(cls, reason, fallback_class)
            source = "statistical_default"

        cls = detect_granularity(tags, cls)

        feature["properties"]["_class"]                 = cls
        feature["properties"]["_reason"]                = reason
        feature["properties"]["_classification_source"] = source

    return features


def run_osm_classification(south: float, west: float,
                           north: float, east: float,
                           enrich_unknown: bool = ENABLE_POI_ENRICHMENT,
                           poi_radius_m: float = POI_MATCH_RADIUS_M,
                           enable_fallback: bool = ENABLE_STATISTICAL_FALLBACK,
                           fallback_class: str = STATISTICAL_FALLBACK_CLASS) -> dict | None:
    """
    The single call the backend needs. Fetches OSM buildings for the bbox,
    applies POI enrichment + the statistical fallback, and returns a final
    classified GeoJSON FeatureCollection entirely in memory — no file I/O.
    Returns None if the Overpass fetch failed on every server.
    """
    osm_data = fetch_osm_buildings(south, west, north, east)
    if osm_data is None:
        return None

    geojson = overpass_to_geojson(osm_data, south, west, north, east,
                                  enrich_unknown=enrich_unknown, poi_radius_m=poi_radius_m)
    geojson["features"] = classify_geojson_features(geojson["features"],
                                                     enable_fallback=enable_fallback,
                                                     fallback_class=fallback_class)
    return geojson


# ── matching a CV-detected building (from ml/yolo) to a classified OSM
#    feature — same nearest-within-radius pattern poi_matcher.py already
#    uses, just applied to a different pair of point sets ──────────────

CV_MATCH_RADIUS_M = 25  # a detected building footprint is small; keep this tight


def match_buildings_to_osm(buildings: list[dict], osm_features: list[dict],
                           max_distance_m: float = CV_MATCH_RADIUS_M) -> list[dict]:
    """
    For each CV-detected building (dict with 'building_id', 'centroid_lat',
    'centroid_lng'), finds the nearest classified OSM feature within
    max_distance_m and copies its classification onto the building dict:
    'function', 'classification_reason', 'classification_source',
    'source_osm_id', 'match_distance_m'. No numeric confidence score —
    OSM doesn't produce one, so 'classification_source' (tag / poi_match /
    statistical_default / no_data) plus the raw 'match_distance_m' ARE the
    reliability signal; analysis.py's collect_hitl_issues() reads
    classification_source directly instead of thresholding a fake number.
    Buildings with no OSM match nearby get function=None, source='no_data'.
    Mutates and returns `buildings`.
    """
    poi_like = [
        {"id": f["id"],
         "lat": f["geometry"]["coordinates"][1],
         "lon": f["geometry"]["coordinates"][0],
         "tags": f["properties"]}
        for f in osm_features
    ]

    for building in buildings:
        lat, lon = building.get("centroid_lat"), building.get("centroid_lng")
        match, dist = (None, None)
        if lat is not None and lon is not None:
            match, dist = find_nearest_poi(lat, lon, poi_like, max_distance_m)

        if match:
            props = match["tags"]
            building["function"]              = props["_class"]
            building["classification_reason"] = props["_reason"]
            building["classification_source"] = props["_classification_source"]
            building["source_osm_id"]         = match["id"]
            building["match_distance_m"]      = round(dist, 1)
        else:
            building["function"]              = None
            building["classification_reason"] = "no OSM data within range"
            building["classification_source"] = "no_data"
            building["source_osm_id"]         = None
            building["match_distance_m"]      = None

    return buildings
