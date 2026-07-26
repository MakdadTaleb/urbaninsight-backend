# ═══════════════════════════════════════════════════════════
# api/routes/geometry.py  — ملف جديد
# ═══════════════════════════════════════════════════════════

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from api.auth import get_current_user
from api.schemas.geometry import GeometryChangesRequest, GeometryChangesResponse
from api.services.geometry_service import apply_geometry_changes

router = APIRouter(prefix="/images", tags=["geometry"])
logger = logging.getLogger(__name__)



# ── Endpoint ──────────────────────────────────────────────

@router.patch(
    "/{image_id}/geometry",
    response_model=GeometryChangesResponse,
    summary="Apply geometry changes (add/update/delete buildings)",
    description="""
    يطبق batch من التعديلات الهندسية على مباني صورة معينة.
    
    - **update**: تعديل شكل مبنى موجود (يحدّث DB + GeoJSON)
    - **add**: إضافة مبنى جديد رسمه المستخدم
    - **delete**: حذف مبنى من DB + GeoJSON
    
    الفشل في تغيير واحد لا يوقف الباقين.
    يرجع تفصيل النتائج والأخطاء لكل تغيير.
    """,
)
async def apply_changes(
    image_id: str,
    body:     GeometryChangesRequest,
    user=Depends(get_current_user),
) -> GeometryChangesResponse:
    try:
        # تحويل Pydantic models → dicts للـ service
        changes_raw = [
            {
                "action":      c.action,
                "building_id": c.building_id,
                "geometry":    c.geometry.model_dump() if c.geometry else None,
            }
            for c in body.changes
        ]

        data = await apply_geometry_changes(
            image_id = image_id,
            user_id  = user.id,
            changes  = changes_raw,
        )
        return GeometryChangesResponse(**data)

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except PermissionError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this image.",
        )
    except Exception as e:
        logger.error(f"apply_changes error | image={image_id} | {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to apply geometry changes.",
        )
