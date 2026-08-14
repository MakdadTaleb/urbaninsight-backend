import json
import logging
from typing import Optional
from api.schemas.hitl import IssueListResponse
from utils.supabase_client import supabase
from utils.storage import get_signed_url
from api.services.hitl_service import get_image_issues

logger = logging.getLogger(__name__)

SIGNED_URL_TTL = 86_400  # 24 ساعة


async def get_image_results(image_id: str, user_id: str) -> dict:
    """
    يجمع كل نتائج التحليل لصورة واحدة.
    يتحقق من ownership قبل أي شيء.
    """
    # ── 1. تحقق من وجود الصورة والـ ownership ────────────
    image_resp = (
        supabase.table("images")
        .select("id, location_name, status, user_id")
        .eq("id", image_id)
        .single()
        .execute()
    )
    if not image_resp.data:
        raise ValueError(f"Image {image_id} not found")

    image = image_resp.data
    if image["user_id"] != user_id:
        raise PermissionError("Access denied")

    # ── 2. جلب المباني + heights + functions بـ join ─────
    buildings_raw = (
        supabase.table("buildings")
        .select(
            "id,centroid_lat, centroid_lng, footprint_area, population_estimate, "
            "shape_ratio, detection_confidence, mask_path, "
            "building_heights(height, floors, status, confidence_level), "
            "building_functions(function, classification_reason, match_distance_m)"
        )
        .eq("image_id", image_id)
        .execute()
    ).data or []

    # ── 3. بناء buildings list ────────────────────────────
    buildings = []
    buildings_geojson_path = None

    for b in buildings_raw:
        # mask_path نفسه لكل المباني (FeatureCollection واحد)
        if not buildings_geojson_path and b.get("mask_path"):
            buildings_geojson_path = b["mask_path"]

        height_data = (b.get("building_heights") or [{}])[0] \
            if isinstance(b.get("building_heights"), list) \
            else (b.get("building_heights") or {})

        func_data = (b.get("building_functions") or [{}])[0] \
            if isinstance(b.get("building_functions"), list) \
            else (b.get("building_functions") or {})

        buildings.append({
            "building_id":           b["id"],
            "centroid_lat":          b.get("centroid_lat"),
            "centroid_lng":          b.get("centroid_lng"),
            "footprint_area_m2":     b.get("footprint_area"),
            "shape_ratio":           b.get("shape_ratio"),
            "detection_confidence":  b.get("detection_confidence"),
            "population_estimate":  b.get("population_estimate", 0),
            # FR-5
            "height_m":              height_data.get("height"),
            "floors":                height_data.get("floors"),
            "shadow_status": height_data.get("status") or (
                "no_shadow_found"       
                if not height_data      
                else None
            ),
            "height_confidence":     height_data.get("confidence_level"),
            # FR-6
            "function":              func_data.get("function"),
            "classification_reason": func_data.get("classification_reason"),
            "match_distance_m":      func_data.get("match_distance_m"),

        })

    # ── 4. Signed URL للـ GeoJSON ─────────────────────────
    buildings_geojson_url = (
        get_signed_url(buildings_geojson_path, expires_in=SIGNED_URL_TTL)
        if buildings_geojson_path
        else None
    )

    # ── 5. Land Use ───────────────────────────────────────
    land_use_raw = (
        supabase.table("land_use_results")
        .select("*")
        .eq("image_id", image_id)
        .maybe_single()
        .execute()
    ).data

    land_use = None
    if land_use_raw:
        land_use_url = (
            get_signed_url(land_use_raw["mask_path"], expires_in=SIGNED_URL_TTL)
            if land_use_raw.get("mask_path")
            else None
        )
        land_use = {
            "built_percentage": land_use_raw.get("built_percentage"),
            "green_percentage": land_use_raw.get("green_percentage"),
            "open_percentage":  land_use_raw.get("open_percentage"),
            "road_percentage":  land_use_raw.get("road_percentage"),  # ← جديد
            "built_m2":         land_use_raw.get("built_m2"),
            "green_m2":         land_use_raw.get("green_m2"),
            "open_m2":          land_use_raw.get("open_m2"),
            "road_m2":          land_use_raw.get("road_m2"),          # ← جديد
            "geojson_url":      land_use_url,
        }

    # ── 6. Density + Textual Analysis ─────────────────────
    try:
        metrics_raw = (
            supabase.table("analysis_metrics")
            .select("*")
            .eq("image_id", image_id)
            .maybe_single()
            .execute()
        ).data
    except Exception:
        metrics_raw = None

    density = None
    textual_analysis = None

    if metrics_raw:
        density = {
            "total_buildings":       metrics_raw.get("total_buildings"),
            "avg_height_m":          metrics_raw.get("avg_height"),
            "avg_floors":            metrics_raw.get("avg_floors"),
            "total_floor_area_m2":   metrics_raw.get("total_floor_area"),
            "far":                   metrics_raw.get("FAR"),
            "population_estimate":   metrics_raw.get("population_estimate"),
            "function_distribution": metrics_raw.get("function_distribution"),
            
        }
        population_heatmap_url = (
            get_signed_url(
                metrics_raw["population_heatmap_path"],
                expires_in=SIGNED_URL_TTL,
            )
            if metrics_raw.get("population_heatmap_path")
                        else None
            )
        raw_text = metrics_raw.get("textual_analysis")
        if raw_text:
            try:
                parsed = json.loads(raw_text) if isinstance(raw_text, str) else raw_text
                textual_analysis = {
                    "executive_summary":   parsed.get("executive_summary"),
                    "density_analysis":    parsed.get("density_analysis"),
                    "land_use_analysis":   parsed.get("land_use_analysis"),
                    "risks_observations":  parsed.get("risks_observations"),
                    "recommendations":     parsed.get("recommendations"),
                }
            except (json.JSONDecodeError, AttributeError) as e:
                logger.warning(f"Failed to parse textual_analysis for {image_id}: {e}")

    # ── 7. HITL issues check ──────────────────────────────

    issues_data = await get_image_issues(image_id, user_id)

    return {
        "image_id":               image_id,
        "location_name":          image["location_name"],
        "status":                 image["status"],
        "buildings_geojson_url":  buildings_geojson_url,
        "buildings":              buildings,
        "land_use":               land_use,
        "density":                density,
        "textual_analysis":       textual_analysis,
        "population_heatmap_url": population_heatmap_url,
        "total_buildings":        len(buildings),
        "has_hitl_issues":        issues_data["pending"] > 0,
        "issues":                 IssueListResponse(**issues_data)
    }
