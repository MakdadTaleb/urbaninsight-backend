import logging
import uuid
from utils.supabase_client import supabase
import os
import cv2
import numpy as np
from io import BytesIO
import asyncio
import json
import httpx
from config import get_app_config


cfg = get_app_config()

BUCKET = cfg.storage_bucket

logger = logging.getLogger(__name__)


async def upload_geotiff(contents: bytes, filename: str, user_id: str) -> str:
    try:
        ext = filename.split(".")[-1]
        path = f"{user_id}/{uuid.uuid4()}.{ext}"

        def _do_upload():
            supabase.storage.from_(BUCKET).upload(
                path=path,
                file=contents,
                file_options={"content-type": "image/tiff" , "upsert": "true"}
            )

        await asyncio.to_thread(_do_upload)
        logger.info(f"upload_geotiff: uploaded {len(contents)/1024/1024:.1f}MB → {path}")
        return path
    except Exception as e:
        logger.error(f"upload_geotiff error: {str(e)}")
        raise

async def download_file(file_path: str) -> bytes:
    """
    تنزيل ملف من Supabase Storage بمهلة قراءة طويلة
    مع إعادة المحاولة عند أخطاء الاتصال المؤقتة.
    """
    max_attempts = 3

    timeout = httpx.Timeout(
        connect=30.0,
        read=300.0,
        write=30.0,
        pool=30.0,
    )

    try:
        # إنشاء رابط مؤقت للملف الخاص.
        signed_response = await asyncio.to_thread(
            supabase.storage
            .from_(BUCKET)
            .create_signed_url,
            file_path,
            1800,
        )

        if isinstance(signed_response, dict):
            signed_url = (
                signed_response.get("signedURL")
                or signed_response.get("signedUrl")
                or signed_response.get("signed_url")
            )
        else:
            signed_url = getattr(
                signed_response,
                "signed_url",
                None,
            )

        if not signed_url:
            raise RuntimeError(
                f"Could not create signed URL for: {file_path}"
            )

        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            http2=False,
        ) as client:

            for attempt in range(1, max_attempts + 1):
                try:
                    logger.info(
                        "download_file: attempt %d/%d → %s",
                        attempt,
                        max_attempts,
                        file_path,
                    )

                    response = await client.get(signed_url)
                    response.raise_for_status()

                    contents = response.content

                    if not contents:
                        raise RuntimeError(
                            f"Downloaded file is empty: {file_path}"
                        )

                    logger.info(
                        "download_file: %.1fMB ← %s",
                        len(contents) / 1024 / 1024,
                        file_path,
                    )

                    return contents

                except (
                    httpx.ReadTimeout,
                    httpx.ConnectTimeout,
                    httpx.RemoteProtocolError,
                    httpx.NetworkError,
                ) as exc:

                    if attempt == max_attempts:
                        raise

                    wait_seconds = 2 ** (attempt - 1)

                    logger.warning(
                        "download_file: attempt %d failed: %s. "
                        "Retrying after %d seconds",
                        attempt,
                        exc,
                        wait_seconds,
                    )

                    await asyncio.sleep(wait_seconds)

        raise RuntimeError(
            f"Failed to download file: {file_path}"
        )

    except Exception as exc:
        logger.exception(
            "download_file error for %s: %s",
            file_path,
            exc,
        )
        raise

async def get_image_url(image_path: str) -> str:
    try:
        response = supabase.storage.from_(BUCKET).get_public_url(image_path)
        return response
    except Exception as e:
        logger.error(f"⚠️ get_image_url error: {str(e)}")
        return ""


async def upload_pdf(contents: bytes, report_id: str) -> str:
    try:
        path = f"reports/{report_id}.pdf"
        supabase.storage.from_(BUCKET).upload(
            path=path,
            file=contents,
            file_options={"content-type": "application/pdf", "upsert": "true"}
        )
        return path
    except Exception as e:
        logger.error(f"⚠️ upload_pdf error: {str(e)}")
        raise


async def get_file_stream(file_path: str):
    try:
        response = supabase.storage.from_(BUCKET).download(file_path)
        
        return BytesIO(response)
    
    except Exception as e:
        logger.error(f" get_file_stream error: {str(e)}")
        raise

async def upload_file(contents: bytes, filename: str, content_type: str) -> str:
    try:
        supabase.storage.from_(BUCKET).upload(
            path=f"outputs/{filename}",
            file=contents,
            file_options={"content-type": content_type, "upsert": "true"}
        )
        return f"outputs/{filename}"
    except Exception as e:
        logger.error(f"upload_file error: {str(e)}")
        raise



async def delete_file(image_path: str) -> None:
    supabase.storage.from_(BUCKET).remove([image_path])


async def upload_geojson(path: str, contents: bytes) -> str:
    try:
        supabase.storage.from_(BUCKET).upload(
            path=path,
            file=contents,
            file_options={"content-type": "application/geo+json", "upsert": "true"}
        )
        return path
    except Exception as e:
        logger.error(f"upload_geojson error: {e}")
        raise


def get_signed_url(path: str, expires_in: int = 3600) -> str:
    """
    يولّد URL مؤقت صالح لـ expires_in ثانية (افتراضي ساعة).
    """
    response = supabase.storage.from_(BUCKET).create_signed_url(
        path=path,
        expires_in=expires_in,
    )
    return response["signedURL"]


def get_signed_urls_batch(paths: list[str], expires_in: int = 86400) -> dict[str, str]:
    """
    يولّد signed URLs لعدة ملفات بطلب واحد بدل N طلبات منفصلة.
    بيرجع dict: path -> signed_url
    """
    if not paths:
        return {}

    response = supabase.storage.from_(BUCKET).create_signed_urls(
        paths=paths,
        expires_in=expires_in,
    )

    # الاستجابة عبارة عن list من dicts فيها path و signedURL (أو error لو فشل)
    url_map = {}
    for item in response:
        if item.get("signedURL"):
            url_map[item["path"]] = item["signedURL"]
    return url_map

def geotiff_to_rgb_thumbnail(
    image_raw: np.ndarray,
    max_size:  int = 800,
) -> bytes:
    """
    يحوّل الصورة الخام (float32) → JPEG thumbnail صغير للعرض.
    max_size: أكبر بُعد بالبكسل (يحافظ على النسبة)
    """
    # percentile normalize → uint8
    out = np.zeros_like(image_raw, dtype=np.float32)
    for i in range(image_raw.shape[2]):
        band    = image_raw[:, :, i]
        nonzero = band[band > 0]
        if nonzero.size == 0:
            continue
        p2, p98 = np.percentile(nonzero, (2, 98))
        out[:, :, i] = np.clip((band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255)
    img_uint8 = out.astype(np.uint8)

    # resize مع الحفاظ على النسبة
    h, w = img_uint8.shape[:2]
    if max(h, w) > max_size:
        scale   = max_size / max(h, w)
        new_w   = int(w * scale)
        new_h   = int(h * scale)
        img_uint8 = cv2.resize(img_uint8, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # RGB → BGR لـ cv2 ثم encode
    bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
    success, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise RuntimeError("Failed to encode thumbnail")
    return buf.tobytes()


async def upload_thumbnail(thumbnail_bytes: bytes, image_id: str) -> str:
    """يرفع الـ thumbnail ويرجع المسار."""
    path = f"thumbnails/{image_id}.jpg"
    supabase.storage.from_(BUCKET).upload(
        path       = path,
        file       = thumbnail_bytes,
        file_options = {"content-type": "image/jpeg", "upsert": "true"}
    )
    return path


async def update_image_thumbnail(image_id: str, thumbnail_path: str) -> None:
    supabase.table("images").update({
        "thumbnail_path": thumbnail_path
    }).eq("id", image_id).execute()

async def _remove_building_from_geojson(mask_path: str, building_id: str) -> None:
    """يحمّل الـ GeoJSON من Storage، يحذف الـ feature، يرفعه مجدداً."""

    try:
        # تحميل الملف الحالي
        raw = supabase.storage.from_(BUCKET).download(mask_path)
        geojson = json.loads(raw)

        # إزالة الـ feature الخاص بهذا المبنى
        original_count = len(geojson["features"])
        geojson["features"] = [
            f for f in geojson["features"]
            if f["properties"].get("building_id") != building_id
        ]
        new_count = len(geojson["features"])

        # رفع الملف المحدّث
        updated_bytes = json.dumps(geojson).encode("utf-8")
        
        supabase.storage.from_(BUCKET).update(
            path=mask_path,
            file=updated_bytes,
            file_options={"content-type": "application/geo+json"},
        )

        logger.info(
            f"GeoJSON updated: removed building {building_id} "
            f"({original_count} → {new_count} features)"
        )
    except Exception as e:
        # لا نوقف العملية لو فشل تحديث الـ GeoJSON
        # المبنى محذوف من DB وهذا الأهم
        logger.error(f"_remove_building_from_geojson error: {e}")