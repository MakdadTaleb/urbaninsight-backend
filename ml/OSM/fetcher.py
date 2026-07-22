# =============================================================
# fetcher.py — Fetching + converting OSM building data (backend
# context: pure in-memory, no local file I/O, no input()). The
# disk-writing / interactive helpers from the standalone dev
# project (save_response, save_raw_response, load_osm_file,
# _read_point, the __main__ block) are intentionally left out —
# pipeline.py never touches disk.
# =============================================================

import requests
import time

from .config import ENABLE_POI_ENRICHMENT, POI_MATCH_RADIUS_M
from .poi_matcher import enrich_unknown_buildings, FUNCTIONAL_NODE_KEYS


_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
]

_HEADERS = {"User-Agent": "UrbanInsight-OSM/1.0"}


def fetch_osm_buildings(south: float, west: float,
                        north: float, east: float,
                        timeout: int = 60, retries: int = 2,
                        fetch_pois: bool = ENABLE_POI_ENRICHMENT) -> dict | None:
    """
    Queries Overpass API for all buildings inside the bounding box.
    When fetch_pois=True, also fetches standalone points (amenity/shop/
    office/...) in the same box — used later by overpass_to_geojson() to
    enrich buildings that have no functional tags of their own.
    Tries multiple servers; retries each one a few times (public Overpass
    instances fail transiently under load fairly often) before moving on.
    Returns parsed JSON or None if every server/attempt failed.
    """
    poi_keys_regex = "|".join(FUNCTIONAL_NODE_KEYS)
    poi_clause = (
        f'  node[~"^({poi_keys_regex})$"~"."]({south},{west},{north},{east});\n'
        if fetch_pois else ""
    )

    query = f"""
    [out:json][timeout:{max(timeout - 10, 10)}];
    (
      way["building"]({south},{west},{north},{east});
      relation["building"]({south},{west},{north},{east});
{poi_clause}    );
    out body center tags;
    """

    for server in _SERVERS:
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(
                    server,
                    data={"data": query},
                    headers=_HEADERS,
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    return resp.json()
            except Exception:
                pass

            if attempt < retries:
                time.sleep(3)

    return None


def _element_to_feature(element: dict) -> dict | None:
    """
    Converts a single Overpass element (way / relation / node) into a
    standard GeoJSON Point Feature. Ways/relations use their pre-computed
    'center'; nodes use their own lat/lon.
    """
    center = element.get("center")
    if center:
        lat, lon = center.get("lat"), center.get("lon")
    elif element.get("type") == "node":
        lat, lon = element.get("lat"), element.get("lon")
    else:
        lat, lon = None, None

    if lat is None or lon is None:
        return None

    return {
        "type": "Feature",
        "id": f"{element.get('type', '')}/{element.get('id', '')}",
        "geometry": {
            "type": "Point",
            "coordinates": [lon, lat],   # GeoJSON order is [lon, lat]
        },
        "properties": element.get("tags", {}),
    }


def overpass_to_geojson(osm_data: dict,
                        south: float, west: float,
                        north: float, east: float,
                        enrich_unknown: bool = ENABLE_POI_ENRICHMENT,
                        poi_radius_m: float = POI_MATCH_RADIUS_M) -> dict:
    """
    Converts a raw Overpass JSON response into a standard GeoJSON FeatureCollection.
    Only elements carrying a 'building' tag become Features — standalone POI
    nodes fetched alongside them (see fetch_osm_buildings) are used purely as
    a lookup source for enrich_unknown_buildings(), not turned into features
    of their own.
    """
    building_elements = [el for el in osm_data.get("elements", [])
                         if "building" in el.get("tags", {})]

    features = []
    for element in building_elements:
        feature = _element_to_feature(element)
        if feature:
            features.append(feature)

    if enrich_unknown:
        features = enrich_unknown_buildings(features, osm_data, poi_radius_m)

    return {
        "type": "FeatureCollection",
        # standard GeoJSON bbox member: [minLon, minLat, maxLon, maxLat]
        "bbox": [west, south, east, north],
        "features": features,
    }
