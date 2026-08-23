import logging
from typing import Optional

from utils.storage import _remove_building_from_geojson
from utils.supabase_client import supabase

logger = logging.getLogger(__name__)


async def insert_building_from_accumulator(
    image_id: str,
    building: dict
) -> str:
    """
    تأخذ Accumulator dict مباشرة وتحفظه في DB.
    ترجع building_id المحفوظ في DB.
    """
    try:
        response = supabase.table("buildings").insert({
            "id":                   building["building_id"],
            "image_id":             image_id,
            "bbox_x":               building["bbox_x"],
            "bbox_y":               building["bbox_y"],
            "bbox_width":           building["bbox_width"],
            "bbox_height":          building["bbox_height"],
            "footprint_area":       building["footprint_area_m2"],
            "centroid_lat":         building["centroid_lat"],
            "centroid_lng":         building["centroid_lng"],
            "shape_ratio":          building["shape_ratio"],
            "detection_confidence": building["detection_confidence"],
            "mask_path":            building.get("mask_path"),
        }).execute()

        if not response.data:
            raise Exception("No data returned from insert")

        return response.data[0]["id"]

    except Exception as e:
        logger.error(f"insert_building_from_accumulator error: {e}")
        raise


async def get_buildings_by_image(image_id: str) -> list:
    try:
        response = supabase.table("buildings").select(
            "*, building_heights(*), building_functions(*)"
        ).eq("image_id", image_id).execute()
        return response.data if response.data else []
    except Exception as e:
        logger.error(f"get_buildings_by_image error: {e}")
        raise


async def get_building_by_id(building_id: str) -> dict:
    try:
        response = supabase.table("buildings").select(
            "*, building_heights(*), building_functions(*)"
        ).eq("id", building_id).single().execute()
        return response.data if response.data else {}
    except Exception as e:
        logger.error(f"get_building_by_id error: {e}")
        raise


async def exclude_building(building_id: str) -> None:
    """يُستخدم في HITL — يستبعد المبنى من كل الحسابات."""
    try:
        supabase.table("buildings").update({
            "status": "excluded"
        }).eq("id", building_id).execute()
    except Exception as e:
        logger.error(f"exclude_building error: {e}")
        raise

async def delete_building(building_id: str) -> None:
    """يحذف المبنى من DB ويزيله من الـ GeoJSON بالـ Storage."""
    
    # 1. جلب image_id و mask_path من DB قبل الحذف
    building_resp = (
        supabase.table("buildings")
        .select("image_id, mask_path")
        .eq("id", building_id)
        .single()
        .execute()
    )
    if not building_resp.data:
        raise ValueError(f"Building {building_id} not found")
    
    image_id  = building_resp.data["image_id"]
    mask_path = building_resp.data["mask_path"]

    # 2. حذف من DB (cascade تلقائي لـ heights و functions)
    supabase.table("buildings").delete().eq("id", building_id).execute()

    # 3. تحديث GeoJSON بالـ Storage — إزالة الـ feature الخاص بهذا المبنى
    if mask_path:
        await _remove_building_from_geojson(mask_path, building_id)

    logger.info(f"Building {building_id} deleted from DB + GeoJSON")



async def update_building_height(
    building_id:      str,
    shadow_length:    Optional[float],
    height:           Optional[float],
    floors:           Optional[int],
    confidence_level: Optional[str],
    status:           str,
) -> None:
    """
    يحفظ نتيجة FR-5 في جدول building_heights.
    مسؤولية واحدة: كتابة DB فقط.
    """
    try:
        supabase.table("building_heights").insert({
            "building_id":    building_id,
            "shadow_length":  shadow_length,
            "height":         height,
            "floors":         floors,
            "confidence_level": confidence_level,
            "status":         status,
        }).execute()
        logger.info(f"building_heights saved: {building_id} | h={height}m | status={status}")
    except Exception as e:
        logger.error(f"update_building_height error: {e}")
        raise


async def update_building_function(
    building_id:            str,
    function:                str,
    classification_reason:  str,
    classification_source:  str,
    source_osm_id:           Optional[str]   = None,
    match_distance_m:        Optional[float] = None,
    status:                  str = "auto",
) -> None:
    try:
        supabase.table("building_functions").upsert(
            {
                "building_id":           building_id,
                "function":              function,
                "classification_reason": classification_reason,
                "classification_source": classification_source,
                "source_osm_id":         source_osm_id,
                "match_distance_m":      match_distance_m,
                "status":                status,
            },
            on_conflict="building_id",
        ).execute()
    except Exception as e:
        logger.error(f"update_building_function error: {e}")
        raise


async def insert_buildings_batch(image_id: str, buildings: list) -> None:
    """يحفظ كل المباني في request واحد بدل N requests."""
    try:
        rows = [
            {
                "id":                   b["building_id"],
                "image_id":             image_id,
                "bbox_x":               b["bbox_x"],
                "bbox_y":               b["bbox_y"],
                "bbox_width":           b["bbox_width"],
                "bbox_height":          b["bbox_height"],
                "footprint_area":       b["footprint_area_m2"],
                "centroid_lat":         b["centroid_lat"],
                "centroid_lng":         b["centroid_lng"],
                "shape_ratio":          b["shape_ratio"],
                "detection_confidence": b["detection_confidence"],
                "mask_path":            b.get("mask_path"),
            }
            for b in buildings
        ]
        supabase.table("buildings").insert(rows).execute()
        logger.info(f"insert_buildings_batch: {len(rows)} buildings saved")
    except Exception as e:
        logger.error(f"insert_buildings_batch error: {e}")
        raise


async def insert_building_heights_batch(height_results: list) -> None:
    """يحفظ كل الارتفاعات في request واحد."""
    try:
        rows = [
            {
                "building_id":     r["building_id"],
                "shadow_length":   r["shadow_length"],
                "height":          r["height"],
                "floors":          r["floors"],
                "confidence_level": r["confidence_level"],
                "status":          r["status"],
            }
            for r in height_results
            if r["height"] is not None
        ]
        if rows:
            supabase.table("building_heights").insert(rows).execute()
            logger.info(f"insert_building_heights_batch: {len(rows)} heights saved")
    except Exception as e:
        logger.error(f"insert_building_heights_batch error: {e}")
        raise


async def insert_building_functions_batch(functions: list) -> None:
    """يحفظ كل الوظائف في request واحد."""
    try:
        if functions:
            supabase.table("building_functions").upsert(
                functions,
                on_conflict="building_id"
            ).execute()
            logger.info(f"insert_building_functions_batch: {len(functions)} functions saved")
    except Exception as e:
        logger.error(f"insert_building_functions_batch error: {e}")
        raise


async def _fetch_heights_map(height_building_ids: list) -> dict:
    """
    يجلب ارتفاعات المباني دفعة واحدة (batch) بدل استعلام لكل مبنى.
    """
    try:
        heights_map = {}
        if height_building_ids:
            heights_resp = (
                supabase.table("building_heights")
                .select("building_id, height")
                .in_("building_id", height_building_ids)
                .execute()
            )
            heights_map = {
                h["building_id"]: h["height"] for h in (heights_resp.data or [])
            }
        return heights_map
 
    except Exception as e:
        logger.warning(f"get_image_issues: failed to fetch heights batch | {e}")
        return {}


async def _fetch_functions_map(function_building_ids: list) -> dict:
    """
    يجلب تصنيفات وظائف المباني دفعة واحدة (batch) بدل استعلام لكل مبنى.
    """
    try:
        functions_map = {}
        if function_building_ids:
            functions_resp = (
                supabase.table("building_functions")
                .select("building_id, function")
                .in_("building_id", function_building_ids)
                .execute()
            )
            functions_map = {
                f["building_id"]: f["function"] for f in (functions_resp.data or [])
            }
        return functions_map
 
    except Exception as e:
        logger.warning(f"get_image_issues: failed to fetch functions batch | {e}")
        return {}

def _fetch_buildings_raw_sync(image_id: str) -> list:
    """
    يجلب المباني الخام مع heights و functions بـ join.
    """
    return (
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