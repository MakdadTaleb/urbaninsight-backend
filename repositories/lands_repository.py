import logging
from utils.supabase_client import supabase


logger = logging.getLogger(__name__)

async def save_land_use_results(
    image_id:         str,
    built_percentage: float,
    green_percentage: float,
    open_percentage:  float,
    road_percentage:  float,
    built_m2:          float,
    green_m2:          float,
    open_m2:           float,
    road_m2:           float,
    mask_path:        str,
) -> None:
    try:
        supabase.table("land_use_results").insert({
            "image_id":         image_id,
            "built_percentage": built_percentage,
            "green_percentage": green_percentage,
            "open_percentage":  open_percentage,
            "road_percentage":  road_percentage,
            "built_m2":          built_m2,
            "green_m2":          green_m2,
            "open_m2":           open_m2,
            "road_m2":           road_m2,
            "mask_path":        mask_path,
        }).execute()
        logger.info(f"land_use_results saved for image {image_id}")
    except Exception as e:
        logger.error(f"save_land_use_results error: {e}")
        raise