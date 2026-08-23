from utils.supabase_client import supabase
import logging

logger = logging.getLogger(__name__)


async def _fetch_issues_raw(image_id: str) -> list:
    """
    يجلب الـ issues الخام مع بيانات المبنى المرافقة.
    """
    try:
        issues_resp = (
            supabase.table("hitl_issues")
            .select(
                "id, fr, type, status, building_id, resolution_value, "
                "buildings(centroid_lat, centroid_lng, detection_confidence)"
            )
            .eq("image_id", image_id)
            .order("created_at")
            .execute()
        )
 
        return issues_resp.data or []
 
    except Exception as e:
        logger.error(f"get_image_issues: failed to fetch issues | image={image_id} | {e}")
        raise RuntimeError(f"Failed to fetch HITL issues: {e}")