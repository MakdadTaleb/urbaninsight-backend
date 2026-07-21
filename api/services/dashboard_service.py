# ═══════════════════════════════════════════════════════════
# api/services/dashboard_service.py
# ═══════════════════════════════════════════════════════════

import logging
from typing import Optional
from utils.supabase_client import supabase

logger = logging.getLogger(__name__)


async def get_user_dashboard_stats(user_id: str) -> dict:
    """
    يحسب إحصائيات الـ Home Page للمستخدم.
    مسؤولية واحدة: تجميع الأرقام من DB فقط.
    """
    try:
        # جلب كل صور المستخدم
        images_resp = supabase.table("images").select(
            "id, status"
        ).eq("user_id", user_id).execute()
        images = images_resp.data or []

        # إحصائيات المشاريع
        total_projects  = len(images)
        completed       = sum(1 for i in images if i["status"] == "completed")
        processing      = sum(1 for i in images if i["status"] == "processing")
        needs_review    = sum(1 for i in images if i["status"] == "needs_review")
        failed          = sum(1 for i in images if i["status"] == "failed")

        if not images:
            return _empty_stats()

        image_ids = [i["id"] for i in images]

        # إجمالي المباني
        buildings_resp = supabase.table("buildings").select(
            "id, image_id"
        ).in_("image_id", image_ids).execute()
        buildings = buildings_resp.data or []
        total_buildings = len(buildings)

        # مؤشرات الكثافة من analysis_metrics
        metrics_resp = supabase.table("analysis_metrics").select(
            "image_id, total_buildings, avg_height, avg_floors, FAR, population_estimate"
        ).in_("image_id", image_ids).execute()
        metrics = metrics_resp.data or []

        # حساب المتوسطات الإجمالية
        avg_far              = _safe_avg(metrics, "FAR")
        avg_height           = _safe_avg(metrics, "avg_height")
        total_population     = sum(m.get("population_estimate") or 0 for m in metrics)

        # أكثر مشروع كثافة
        most_dense = max(
            metrics,
            key=lambda m: m.get("population_estimate") or 0,
            default=None,
        )

        return {
            "projects": {
                "total":        total_projects,
                "completed":    completed,
                "processing":   processing,
                "needs_review": needs_review,
                "failed":       failed,
            },
            "buildings": {
                "total_analyzed": total_buildings,
            },
            "aggregated": {
                "avg_far":                round(avg_far, 3)   if avg_far   else None,
                "avg_height_m":           round(avg_height, 2) if avg_height else None,
                "total_population_estimate": total_population,
                "most_dense_project_id":  most_dense["image_id"] if most_dense else None,
                "most_dense_population":  most_dense.get("population_estimate") if most_dense else None,
            },
        }

    except Exception as e:
        logger.error(f"get_user_dashboard_stats error: {e}")
        raise


def _safe_avg(items: list, field: str) -> Optional[float]:
    values = [i[field] for i in items if i.get(field) is not None]
    return sum(values) / len(values) if values else None


def _empty_stats() -> dict:
    return {
        "projects": {
            "total": 0, "completed": 0,
            "processing": 0, "needs_review": 0, "failed": 0,
        },
        "buildings":   {"total_analyzed": 0},
        "aggregated":  {
            "avg_far": None, "avg_height_m": None,
            "total_population_estimate": 0,
            "most_dense_project_id": None,
            "most_dense_population": None,
        },
    }