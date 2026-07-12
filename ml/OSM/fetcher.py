# =============================================================
# fetcher.py  —  Fetching building data from OpenStreetMap
# Run this script directly to download OSM data for an area.
# Output: osm_raw_response_<timestamp>.json
# =============================================================

import requests
import json
from datetime import datetime


_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
]

_HEADERS = {"User-Agent": "BuildingClassifier/1.0"}


def fetch_osm_buildings(south: float, west: float,
                        north: float, east: float) -> dict | None:
    """
    Queries Overpass API for all buildings inside the bounding box.
    Tries multiple servers; returns parsed JSON or None on failure.
    """
    query = f"""
    [out:json][timeout:30];
    (
      way["building"]({south},{west},{north},{east});
      relation["building"]({south},{west},{north},{east});
    );
    out body center tags;
    """

    for server in _SERVERS:
        try:
            resp = requests.post(
                server,
                data={"data": query},
                headers=_HEADERS,
                timeout=30,
            )
            if resp.status_code == 200:
                print(f"✓ Got data from {server}")
                return resp.json()
            print(f"✗ {server} returned HTTP {resp.status_code}")
        except Exception as e:
            print(f"✗ {server} error: {e}")

    return None


def save_response(south, west, north, east,
                  south_pt, west_pt, north_pt, east_pt,
                  osm_data: dict) -> str:
    """Wraps OSM data with bbox metadata and saves to a timestamped file."""
    payload = {
        "bbox": {"south": south, "west": west, "north": north, "east": east},
        "input_points": {
            "south_point": {"lat": south_pt[0], "lon": south_pt[1]},
            "west_point":  {"lat": west_pt[0],  "lon": west_pt[1]},
            "north_point": {"lat": north_pt[0], "lon": north_pt[1]},
            "east_point":  {"lat": east_pt[0],  "lon": east_pt[1]},
        },
        "osm_data": osm_data,
    }
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"osm_raw_response_{ts}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return filename


def _read_point(label: str) -> tuple[float, float]:
    text = input(f"Enter {label} coordinates as  lat, lon : ")
    lat_s, lon_s = text.split(",")
    return float(lat_s.strip()), float(lon_s.strip())


def load_osm_file(json_path: str) -> tuple[list, float, float, float, float]:
    """Loads elements and bbox from a saved JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    bbox     = data["bbox"]
    elements = data["osm_data"].get("elements", [])
    return elements, bbox["west"], bbox["south"], bbox["east"], bbox["north"]


# ── run directly to fetch data ────────────────────────────────
if __name__ == "__main__":
    south_pt = _read_point("south")
    west_pt  = _read_point("west")
    north_pt = _read_point("north")
    east_pt  = _read_point("east")

    all_lats = [p[0] for p in (south_pt, west_pt, north_pt, east_pt)]
    all_lons = [p[1] for p in (south_pt, west_pt, north_pt, east_pt)]
    south, north = min(all_lats), max(all_lats)
    west,  east  = min(all_lons), max(all_lons)

    osm_data = fetch_osm_buildings(south, west, north, east)

    if osm_data:
        filename = save_response(
            south, west, north, east,
            south_pt, west_pt, north_pt, east_pt,
            osm_data,
        )
        print(f"✓ Saved to: {filename}")
        print(f"  BBox  → south={south}  west={west}  north={north}  east={east}")
    else:
        print("✗ Failed to get data from all Overpass servers")