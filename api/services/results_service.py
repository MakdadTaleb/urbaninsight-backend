import json
import logging
import asyncio
from typing import Optional
from api.schemas.hitl import IssueListResponse
from repositories.analysis_metrics_repository import _fetch_metrics_raw_sync
from repositories.buildings_repository import _fetch_buildings_raw_sync
from repositories.lands_repository import _fetch_land_use_raw_sync
from repositories.ownership import _fetch_image_ownership_sync
from utils.supabase_client import supabase
from utils.storage import get_signed_url
from api.services.hitl_service import get_image_issues

logger = logging.getLogger(__name__)

SIGNED_URL_TTL = 86_400  # 24 ساعة

 
def _build_buildings_list(buildings_raw: list) -> tuple:
    """
    يبني قائمة الـ buildings النهائية، ويرجّع معها مسار الـ geojson المشترك.
    """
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
 
    return buildings, buildings_geojson_path
 
 
def _build_land_use(land_use_raw) -> dict:
    """
    يبني dict الـ land use النهائي من البيانات الخام، مع signed URL للـ geojson.
    """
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
            "road_percentage":  land_use_raw.get("road_percentage"),  
            "built_m2":         land_use_raw.get("built_m2"),
            "green_m2":         land_use_raw.get("green_m2"),
            "open_m2":          land_use_raw.get("open_m2"),
            "road_m2":          land_use_raw.get("road_m2"),        
            "geojson_url":      land_use_url,
        }
    return land_use
 
 
def _build_textual_analysis(metrics_raw: dict, image_id: str):
    """
    يستخرج ويحلل textual_analysis من metrics_raw (JSON parsing).
    """
    textual_analysis = None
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
    return textual_analysis
 
 
def _build_density_and_textual(metrics_raw, image_id: str) -> tuple:
    """
    يبني density dict + population_heatmap_url + textual_analysis من metrics_raw.
    """
    density = None
    textual_analysis = None
    population_heatmap_url = None
 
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
        textual_analysis = _build_textual_analysis(metrics_raw, image_id)
 
    return density, textual_analysis, population_heatmap_url
 
 
# ═══════════════════════════════════════════════════════════
# Orchestrator
# فقط تنسيق النداءات (متوازية عبر to_thread) وتجميع النتائج
# ═══════════════════════════════════════════════════════════
 
async def get_image_results(image_id: str, user_id: str) -> dict:
    """
    يجمع كل نتائج التحليل لصورة واحدة.
    يتحقق من ownership قبل أي شيء.
    """
    # ── 1. تحقق من وجود الصورة والـ ownership ────────────
    image = await asyncio.to_thread(_fetch_image_ownership_sync, image_id, user_id)
 
    # ── 2-3-5-6-7. باقي الاستعلامات المستقلة تشتغل بالتوازي ─
    buildings_raw, land_use_raw, metrics_raw, issues_data = await asyncio.gather(
        asyncio.to_thread(_fetch_buildings_raw_sync, image_id),
        asyncio.to_thread(_fetch_land_use_raw_sync, image_id),
        asyncio.to_thread(_fetch_metrics_raw_sync, image_id),
        get_image_issues(image_id, user_id, skip_ownership_check=True),
    )
 
    # ── 3. بناء buildings list ────────────────────────────
    buildings, buildings_geojson_path = _build_buildings_list(buildings_raw)
 
    # ── 4. Signed URL للـ GeoJSON ─────────────────────────
    buildings_geojson_url = (
        get_signed_url(buildings_geojson_path, expires_in=SIGNED_URL_TTL)
        if buildings_geojson_path
        else None
    )
 
    # ── 5. Land Use ───────────────────────────────────────
    land_use = _build_land_use(land_use_raw)
 
    # ── 6. Density + Textual Analysis ─────────────────────
    density, textual_analysis, population_heatmap_url = _build_density_and_textual(
        metrics_raw, image_id
    )
 
    # ── 7. HITL issues check (تم جلبها أعلاه ضمن gather) ───
 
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

