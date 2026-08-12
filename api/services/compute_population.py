import json
import logging
from utils.supabase_client import supabase
from api.services.calculator import compute_building_population
from utils.storage import upload_geojson

logger = logging.getLogger(__name__)


def _enrich_buildings_with_population(buildings: list) -> list:
    """
    يضيف population_estimate لكل مبنى في الـ accumulator
    ويحفظه في DB.
    """
    for b in buildings:
        footprint = b.get("footprint_area_m2") or 0.0
        floors    = b.get("floors") or 1
        function  = b.get("function")
        b["population_estimate"] = compute_building_population(
            footprint, floors, function
        )

    # update كل مبنى منفرداً بدل upsert
    for b in buildings:
        if not b.get("building_id"):
            continue
        try:
            supabase.table("buildings").update({
                "population_estimate": b["population_estimate"],
            }).eq("id", b["building_id"]).execute()
        except Exception as e:
            logger.warning(f"population update failed for {b['building_id']}: {e}")

    return buildings

async def _save_population_heatmap_geojson(
    image_id:  str,
    buildings: list,
) -> None:
    """
    يبني GeoJSON من نقاط الكثافة السكانية ويحفظه في Storage.
    كل feature = مبنى واحد بـ Point geometry + population + weight.
    """

    points = []
    for b in buildings:
        lat = b.get("centroid_lat")
        lng = b.get("centroid_lng")
        if lat is None or lng is None:
            continue
        points.append({
            "population":  b.get("population_estimate", 0),
            "lat":         lat,
            "lng":         lng,
            "building_id": b.get("building_id", ""),
            "function":    b.get("function"),
        })

    if not points:
        return

    # تعيير weight
    max_pop = max(p["population"] for p in points) or 1
    features = []
    for p in points:
        features.append({
            "type": "Feature",
            "geometry": {
                "type":        "Point",
                "coordinates": [p["lng"], p["lat"]],
            },
            "properties": {
                "population":  p["population"],
                "weight":      round(p["population"] / max_pop, 4),
                "building_id": p["building_id"],
                "function":    p["function"],
            },
        })

    geojson = {
        "type":     "FeatureCollection",
        "features": features,
        "metadata": {
            "max_population": max_pop,
            "total_points":   len(features),
        },
    }

    geojson_bytes = json.dumps(geojson, ensure_ascii=False).encode("utf-8")
    path = await upload_geojson(
        f"masks/heatmap/{image_id}.geojson",
        geojson_bytes,
    )

    # حفظ الـ path في analysis_metrics
    supabase.table("analysis_metrics").update({
        "population_heatmap_path": path,
    }).eq("image_id", image_id).execute()

    logger.info(f"population heatmap GeoJSON saved: {path}")