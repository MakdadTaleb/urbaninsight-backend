from utils.supabase_client import supabase
import logging

logger = logging.getLogger(__name__)

async def _check_image_ownership(image_id: str, user_id: str) -> None:
    """
    يتحقق من وجود الصورة وملكية المستخدم لها.
    """
    try:
        image_resp = (
            supabase.table("images")
            .select("id, user_id")
            .eq("id", image_id)
            .single()
            .execute()
        )
 
        if not image_resp or not image_resp.data:
            raise ValueError(f"Image {image_id} not found")
 
        if image_resp.data["user_id"] != user_id:
            raise PermissionError("Access denied")
 
    except ValueError:
        raise
    except PermissionError:
        raise
    except Exception as e:
        logger.error(f"get_image_issues: ownership check failed | {e}")
        raise ValueError(f"Failed to verify image ownership: {e}")


def _fetch_image_ownership_sync(image_id: str, user_id: str) -> dict:
    """
    يتحقق من وجود الصورة وملكية المستخدم لها، ويرجّع بيانات الصورة.
    """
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
 
    return image
