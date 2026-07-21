# ═══════════════════════════════════════════════════════════
# api/routes/dashboard.py  — ملف جديد
# ═══════════════════════════════════════════════════════════

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from api.auth import get_current_user
from api.services.dashboard_service import get_user_dashboard_stats
import logging

router = APIRouter(prefix="/dashboard", tags=["dashboard"])
logger = logging.getLogger(__name__)


# ── Schemas ───────────────────────────────────────────────

class ProjectStats(BaseModel):
    total:        int
    completed:    int
    processing:   int
    needs_review: int
    failed:       int


class BuildingStats(BaseModel):
    total_analyzed: int


class AggregatedStats(BaseModel):
    avg_far:                    Optional[float]
    avg_height_m:               Optional[float]
    total_population_estimate:  int
    most_dense_project_id:      Optional[str]
    most_dense_population:      Optional[int]


class DashboardStatsResponse(BaseModel):
    projects:   ProjectStats
    buildings:  BuildingStats
    aggregated: AggregatedStats


# ── Endpoint ──────────────────────────────────────────────

@router.get("/stats", response_model=DashboardStatsResponse)
async def get_dashboard_stats(user=Depends(get_current_user),
) -> DashboardStatsResponse:
    """
    إحصائيات الـ Home Page للمستخدم.
    منفصل تماماً عن GET /api/images (قائمة المشاريع).
    """
    try:
        stats = await get_user_dashboard_stats(user.id)
        return DashboardStatsResponse(**stats)
    except Exception as e:
        logger.error(f"get_dashboard_stats error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

