# api/services/report_service.py
import asyncio
import logging
from typing import Optional
from fastapi import HTTPException, Depends

from api.services.report_pdf import generate_pdf
from api.services.results_service import get_image_results
from utils.supabase_client import supabase
from utils.storage import BUCKET
from api.auth import get_current_user  # عدّل المسار حسب مشروعك

logger = logging.getLogger(__name__)


async def create_report(image_id: str, user_id: str) -> dict:
    """
    يولّد PDF ويحفظه في Supabase Storage + DB.
    يرجع { report_id, pdf_url }
    """
    # ── 1. جلب البيانات ───────────────────────────────────
    data = await get_image_results(image_id, user_id)
    if not data:
        raise ValueError(f"Image {image_id} not found")

    # ── 2. جلب الـ thumbnail ─────────────────────────────
    thumbnail_bytes = None
    try:
        image_resp = (
            supabase.table("images")
            .select("thumbnail_path")
            .eq("id", image_id)
            .single()
            .execute()
        )
        if image_resp.data and image_resp.data.get("thumbnail_path"):
            thumbnail_bytes = await asyncio.to_thread(
                supabase.storage.from_(BUCKET).download,
                image_resp.data["thumbnail_path"]
            )
    except Exception as e:
        logger.warning(f"Thumbnail fetch failed: {e}")

    # ── 3. توليد PDF بـ Playwright ────────────────────────
    pdf_bytes = await generate_pdf(data, thumbnail_bytes)

    # ── 4. رفع لـ Storage (مع upsert) ────────────────────
    pdf_path = f"reports/{image_id}.pdf"
    try:
        await asyncio.to_thread(
            _upload_pdf,
            pdf_path=pdf_path,
            pdf_bytes=pdf_bytes,
        )
    except Exception as e:
        logger.error(f"Storage upload failed: {e}")
        raise RuntimeError(f"Failed to upload PDF: {e}")

    # ── 5. Signed URL ────────────────────────────────────
    try:
        signed = await asyncio.to_thread(
            supabase.storage.from_(BUCKET).create_signed_url,
            pdf_path,
            86_400,
        )
        pdf_url = signed.get("signedURL") or signed.get("signedUrl")
    except Exception as e:
        logger.error(f"Signed URL failed: {e}")
        pdf_url = None

    # ── 6. حفظ في DB (بدون upsert — update أو insert) ──
    report_id = await _save_report_db(image_id, pdf_path)

    return {
        "report_id": report_id,
        "pdf_url":   pdf_url,
        "size_kb":   round(len(pdf_bytes) / 1024, 1),
    }


def _upload_pdf(pdf_path: str, pdf_bytes: bytes) -> None:
    """يرفع PDF مع استبدال إذا موجود."""
    try:
        supabase.storage.from_(BUCKET).upload(
            path=pdf_path,
            file=pdf_bytes,
            file_options={"content-type": "application/pdf", "upsert": "true"},
        )
    except Exception as e:
        err = str(e).lower()
        if any(x in err for x in ["duplicate", "already exists", "409"]):
            supabase.storage.from_(BUCKET).remove([pdf_path])
            supabase.storage.from_(BUCKET).upload(
                path=pdf_path,
                file=pdf_bytes,
                file_options={"content-type": "application/pdf"},
            )
        else:
            raise


async def _save_report_db(image_id: str, pdf_path: str) -> Optional[str]:
    """
    يحفظ أو يُحدّث سجل التقرير في DB.
    لا يستخدم upsert (لتجنب مشاكل constraint).
    """
    try:
        # محاولة التحديث
        update_resp = (
            supabase.table("reports")
            .update({"pdf_path": pdf_path, "updated_at": "now()"})
            .eq("image_id", image_id)
            .execute()
        )
        if update_resp.data:
            return update_resp.data[0]["id"]

        # إن لم يوجد، إدراج جديد
        insert_resp = (
            supabase.table("reports")
            .insert({"image_id": image_id, "pdf_path": pdf_path})
            .execute()
        )
        return insert_resp.data[0]["id"] if insert_resp.data else None

    except Exception as e:
        logger.error(f"DB save failed: {e}")
        return None