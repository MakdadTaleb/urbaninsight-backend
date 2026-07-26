# ═══════════════════════════════════════════════════════════
# api/routes/geometry.py  — ملف جديد
# ═══════════════════════════════════════════════════════════

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, field_validator, model_validator

from api.auth import get_current_user
from api.services.geometry_service import apply_geometry_changes

router = APIRouter(prefix="/images", tags=["geometry"])
logger = logging.getLogger(__name__)


# ── Schemas ───────────────────────────────────────────────

class GeoJSONGeometry(BaseModel):
    type:        Literal["Polygon"]
    coordinates: List[List[List[float]]]

    @field_validator("coordinates")
    @classmethod
    def validate_coordinates(cls, v):
        if not v or not v[0]:
            raise ValueError("coordinates must have at least one ring")
        if len(v[0]) < 4:  # 3 نقاط + إغلاق
            raise ValueError("Polygon ring must have at least 4 points (3 + closing)")
        return v


class GeometryChange(BaseModel):
    action:      Literal["add", "update", "delete"]
    building_id: Optional[str] = None
    geometry:    Optional[GeoJSONGeometry] = None

    @model_validator(mode="after")
    def validate_action_fields(self):
        if self.action in ("update", "delete") and not self.building_id:
            raise ValueError(f"action '{self.action}' requires building_id")
        if self.action in ("add", "update") and not self.geometry:
            raise ValueError(f"action '{self.action}' requires geometry")
        return self


class GeometryChangesRequest(BaseModel):
    changes: List[GeometryChange]

    @field_validator("changes")
    @classmethod
    def validate_changes(cls, v):
        if not v:
            raise ValueError("changes list cannot be empty")
        if len(v) > 100:
            raise ValueError("Too many changes in one request (max 100)")
        return v


class ChangeResult(BaseModel):
    action:      str
    building_id: Optional[str] = None
    area_m2:     Optional[float] = None


class ChangeError(BaseModel):
    index:  int
    action: Optional[str]
    error:  str


class GeometryChangesResponse(BaseModel):
    applied: int
    failed:  int
    results: List[ChangeResult]
    errors:  List[ChangeError]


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


# ═══════════════════════════════════════════════════════════
# أضف بـ main.py
# ═══════════════════════════════════════════════════════════

# from api.routes import geometry
# app.include_router(geometry.router, prefix="/api")