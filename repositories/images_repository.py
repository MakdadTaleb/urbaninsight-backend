import logging
from typing import Optional

from utils.supabase_client import supabase

logger = logging.getLogger(__name__)


async def create_image(
    transform,
    user_id:          str,
    image_path:       str,
    gsd:              float,
    crs:              str,
    lng:              float,
    lat:              float,
    captured_at:      Optional[str],
    sun_azimuth:      Optional[float] = None,
    sun_elevation:    Optional[float] = None,
    original_width:   int = 0,
    original_height:  int = 0,
    location_name:    Optional[str] = None,
) -> dict:
    try:
        response = supabase.table("images").insert({
            "user_id":                user_id,
            "image_path":             image_path,
            "gsd":                    gsd,
            "crs":                    crs,
            "captured_at":            captured_at,
            "sun_azimuth":            sun_azimuth,
            "sun_elevation":          sun_elevation,
            "original_width":         original_width,
            "original_height":        original_height,
            "lng":                    lng,
            "lat":                    lat,
            "status":                 "processing",
            "progress":               0,
            "skip_height_estimation": False,
            "transform":              transform,
            "location_name":          location_name,
        }).execute()

        if not response.data:
            raise Exception("No data returned from insert")

        return response.data[0]

    except Exception as e:
        logger.error(f"create_image error: {e}")
        raise


async def get_user_images(user_id: str) -> list:
    try:
        response = supabase.table("images").select(
            "id, location_name ,thumbnail_path, status, gsd, captured_at, created_at, progress"
        ).eq("user_id", user_id).order("created_at", desc=True).execute()
        return response.data if response.data else []
    except Exception as e:
        logger.error(f"get_user_images error: {e}")
        raise


async def get_user_images_filtered(
    user_id:  str,
    status:   Optional[str] = None,   # completed | processing | needs_review | failed
    sort_by:  str = "created_at",     # created_at | captured_at | location_name
    order:    str = "desc",           # desc | asc
) -> list:
    """
    يجلب صور المستخدم مع دعم الفلترة والترتيب.
    """
    try:
        ALLOWED_SORT   = {"created_at", "captured_at", "location_name"}
        ALLOWED_STATUS = {"completed", "processing", "needs_review", "failed"}

        sort_by = sort_by if sort_by in ALLOWED_SORT else "created_at"
        desc    = order != "asc"

        query = supabase.table("images").select(
            "id, thumbnail_path, status, gsd, captured_at, created_at, "
            "progress, location_name"
        ).eq("user_id", user_id)

        if status and status in ALLOWED_STATUS:
            query = query.eq("status", status)

        query = query.order(sort_by, desc=desc)

        response = query.execute()
        return response.data if response.data else []

    except Exception as e:
        logger.error(f"get_user_images_filtered error: {e}")
        raise


async def get_image_by_id(image_id: str, user_id: str) -> dict:
    try:
        response = supabase.table("images").select("*").eq(
            "id", image_id
        ).eq("user_id", user_id).single().execute()
        return response.data if response.data else {}
    except Exception as e:
        logger.error(f"get_image_by_id error: {e}")
        raise


async def get_image_by_id_internal(image_id: str) -> dict:
    try:
        response = supabase.table("images").select("*").eq(
            "id", image_id
        ).single().execute()
        return response.data if response.data else {}
    except Exception as e:
        logger.error(f"get_image_by_id_internal error: {e}")
        raise


async def update_image_status(

    image_id: str,
    status:   str,
    progress: int  = 0,
    stage:    str  = "",
) -> None:    
    try:
        response = supabase.table("images").update({
            "status":   status,
            "progress": progress,
            "stage":    stage,
        }).eq("id", image_id).execute()

        if not response.data:
            raise Exception("No data returned from update")

        return response.data[0]

    except Exception as e:
        logger.error(f"update_image_status error: {e}")
        raise


async def update_image_metadata(image_id: str, fields: dict) -> dict:
    try:
        response = supabase.table("images").update(fields).eq(
            "id", image_id
        ).execute()

        if not response.data:
            raise Exception("No data returned from update")

        return response.data[0]

    except Exception as e:
        logger.error(f"update_image_metadata error: {e}")
        raise


async def delete_image(image_id: str, user_id: str) -> None:
    try:
        supabase.table("images").delete().eq(
            "id", image_id
        ).eq("user_id", user_id).single().execute()
    except Exception as e:
        logger.error(f"delete_image error: {e}")
        raise


async def update_image_thumbnail(image_id: str, thumbnail_path: str) -> None:
    supabase.table("images").update({
        "thumbnail_path": thumbnail_path
    }).eq("id", image_id).execute()


async def search_user_images(user_id: str, q: str) -> list:
    try:
        resp = supabase.table("images").select(
            "id, thumbnail_path, status, gsd, captured_at, created_at, location_name"
        ).eq("user_id", user_id)\
         .ilike("location_name", f"%{q}%")\
         .order("created_at", desc=True)\
         .limit(20).execute() # ← أضف limit — لا داعي لإرجاع 1000 نتيجة
        
        return resp.data or []
    except Exception as e:
        logger.error(f"search_user_images error: {e}")
        raise


async def get_user_images_paginated(
    user_id:  str,
    status:   Optional[str] = None,
    sort_by:  str = "created_at",
    order:    str = "desc",
    page:     int = 1,
    limit:    int = 12,
) -> dict:
    """
    يجلب صور المستخدم بـ pagination.
    يرجع: items + total + page + limit + total_pages
    """
    try:
        ALLOWED_SORT   = {"created_at", "captured_at", "location_name"}
        ALLOWED_STATUS = {"completed", "processing", "needs_review", "failed"}

        sort_by = sort_by if sort_by in ALLOWED_SORT else "created_at"
        limit   = max(1, min(limit, 50))   # بين 1 و 50
        page    = max(1, page)
        offset  = (page - 1) * limit
        desc    = order != "asc"

        # Base query
        query = supabase.table("images").select(
            "id, thumbnail_path, status, gsd, "
            "captured_at, created_at, location_name",
            count="exact"           # ← يرجع total_count تلقائياً
        ).eq("user_id", user_id)

        if status and status in ALLOWED_STATUS:
            query = query.eq("status", status)

        response = query\
            .order(sort_by, desc=desc)\
            .range(offset, offset + limit - 1)\
            .execute()

        total       = response.count or 0
        total_pages = max(1, -(-total // limit))  # ceiling division

        return {
            "items":       response.data or [],
            "total":       total,
            "page":        page,
            "limit":       limit,
            "total_pages": total_pages,
            "has_next":    page < total_pages,
            "has_prev":    page > 1,
        }

    except Exception as e:
        logger.error(f"get_user_images_paginated error: {e}")
        raise