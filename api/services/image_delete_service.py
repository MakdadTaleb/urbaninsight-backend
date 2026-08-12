# ═══════════════════════════════════════════════════════════
# api/services/image_delete_service.py
# مسؤولية واحدة: حذف مشروع كامل (Storage + DB).
# ═══════════════════════════════════════════════════════════

import logging
from utils.supabase_client import supabase
from utils.storage import delete_file

logger = logging.getLogger(__name__)

# مسارات الملفات المرتبطة بكل مشروع في Storage
_STORAGE_PATH_TEMPLATES = [
    "geotiffs/{image_id}.tif",
    "thumbnails/{image_id}.jpg",
    "masks/buildings/{image_id}.geojson",
    "masks/landuse/{image_id}.geojson",
    "masks/heatmap/{image_id}.geojson",
    "reports/{image_id}.pdf",
]


async def handle_image_delete(image_id: str, user_id: str) -> None:
    """
    يحذف المشروع كاملاً:
    1. يتحقق من الـ ownership
    2. يمنع حذف مشروع قيد المعالجة
    3. يحذف ملفات Storage
    4. يحذف سجلات DB (CASCADE يتكفل بالجداول الفرعية)
    """

    # 1. التحقق من الـ ownership
    img_resp = supabase.table("images").select(
        "id, user_id, status"
    ).eq("id", image_id).execute()

    if not img_resp.data:
        raise ValueError("Image not found")

    img = img_resp.data[0]

    if img["user_id"] != user_id:
        raise PermissionError("Access denied")

    # 2. منع حذف مشروع قيد المعالجة
    if img["status"] == "processing":
        raise ValueError("Cannot delete an image while it is being processed")

    # 3. حذف ملفات Storage (non-critical — نكمل حتى لو فشل بعضها)
    for template in _STORAGE_PATH_TEMPLATES:
        path = template.format(image_id=image_id)
        try:
            await delete_file(path)
        except Exception as e:
            logger.warning(f"Storage delete failed for {path}: {e}")

    # 4. حذف من DB — CASCADE يحذف تلقائياً:
    # buildings → building_heights → building_functions
    # hitl_issues, land_use_results, analysis_metrics, reports
    supabase.table("images").delete().eq("id", image_id).execute()

    logger.info(f"Image {image_id} deleted by user {user_id}")