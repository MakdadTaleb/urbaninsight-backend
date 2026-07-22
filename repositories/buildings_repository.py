import logging
from typing import Optional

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