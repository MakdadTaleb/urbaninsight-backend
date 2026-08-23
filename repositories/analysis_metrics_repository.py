import json
import logging
from typing import Optional
from api.services.calculator import DensityMetrics
from utils.supabase_client import supabase
 
logger = logging.getLogger(__name__)
 
 
async def save_analysis_metrics(
    image_id: str,
    metrics:  DensityMetrics,
) -> None:
    """
    يحفظ نتائج FR-8 في جدول analysis_metrics.
    مسؤولية واحدة: كتابة DB فقط.
    """
    try:
        supabase.table("analysis_metrics").insert({
            "image_id":             image_id,
            "total_buildings":      metrics.total_buildings,
            "avg_height":           metrics.avg_height_m,
            "avg_floors":           metrics.avg_floors,
            "total_floor_area":     metrics.total_floor_area_m2,
            "FAR":                  metrics.far,
            "population_estimate":  metrics.population_estimate,
            "function_distribution": metrics.function_distribution,
        }).execute()
        logger.info(f"analysis_metrics saved for image {image_id}")
    except Exception as e:
        logger.error(f"save_analysis_metrics error: {e}")
        raise
 
 
async def get_analysis_metrics(image_id: str) -> Optional[dict]:
    """يجلب مؤشرات الكثافة لصورة معينة."""
    try:
        resp = supabase.table("analysis_metrics").select("*").eq(
            "image_id", image_id
        ).single().execute()
        return resp.data
    except Exception as e:
        logger.error(f"get_analysis_metrics error: {e}")
        return None

def _fetch_metrics_raw_sync(image_id: str):
    """
    يجلب بيانات analysis metrics الخام لصورة معينة.
    """
    try:
        return (
            supabase.table("analysis_metrics")
            .select("*")
            .eq("image_id", image_id)
            .maybe_single()
            .execute()
        ).data
    except Exception:
        return None

async def save_textual_analysis(
    image_id: str,
    result,   
) -> None:
    """يحفظ التحليل النصي بجدول analysis_metrics."""
    try:
        supabase.table("analysis_metrics").update({
            "textual_analysis": json.dumps({
                "executive_summary":   result.executive_summary,
                "density_analysis":    result.density_analysis,
                "land_use_analysis":   result.land_use_analysis,
                "risks_observations":  result.risks_observations,
                "recommendations":     result.recommendations,
            }, ensure_ascii=False),
        }).eq("image_id", image_id).execute()
        logger.info(f"textual_analysis saved for image {image_id}")
    except Exception as e:
        logger.error(f"save_textual_analysis error: {e}")
        raise