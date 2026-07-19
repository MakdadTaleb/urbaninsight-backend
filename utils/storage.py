import logging
import uuid
from utils.supabase_client import supabase
import os
import cv2
import numpy as np
from io import BytesIO
import asyncio

BUCKET = os.getenv("STORAGE_BUCKET", "urbaninsight-images")

logger = logging.getLogger(__name__)


async def upload_geotiff(contents: bytes, filename: str, user_id: str) -> str:
    try:
        ext = filename.split(".")[-1]
        path = f"{user_id}/{uuid.uuid4()}.{ext}"

        def _do_upload():
            supabase.storage.from_(BUCKET).upload(
                path=path,
                file=contents,
                file_options={"content-type": "image/tiff"}
            )

        await asyncio.to_thread(_do_upload)
        logger.info(f"upload_geotiff: uploaded {len(contents)/1024/1024:.1f}MB → {path}")
        return path
    except Exception as e:
        logger.error(f"upload_geotiff error: {str(e)}")
        raise

async def download_file(file_path: str) -> bytes:
    try:
        response = await asyncio.to_thread(
            supabase.storage.from_(BUCKET).download, file_path
        )
        logger.info(f"download_file: {len(response)/1024/1024:.1f}MB ← {file_path}")
        return response
    except Exception as e:
        logger.error(f"download_file error: {e}")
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
            file_options={"content-type": "application/pdf"}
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
            file_options={"content-type": content_type}
        )
        return f"outputs/{filename}"
    except Exception as e:
        logger.error(f"upload_file error: {str(e)}")
        raise

async def upload_model_output(contents: bytes, image_id: str, model_name: str) -> str:
    """
    رفع صورة output لكل موديل
    model_name: original / yolo / sam / segformer / unet / kbs
    """
    try:
        path = f"outputs/{image_id}/{model_name}.png"
        supabase.storage.from_(BUCKET).upload(
            path=path,
            file=contents,
            file_options={"content-type": "image/png"}
        )
        return path
    except Exception as e:
        logger.error(f"upload_model_output error: {str(e)}")
        raise


async def delete_file(image_path: str) -> None:
    supabase.storage.from_(BUCKET).remove([image_path])


async def upload_geojson(path: str, contents: bytes) -> str:
    try:
        supabase.storage.from_(BUCKET).upload(
            path=path,
            file=contents,
            file_options={"content-type": "application/geo+json"}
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
        file_options = {"content-type": "image/jpeg"}
    )
    return path


async def update_image_thumbnail(image_id: str, thumbnail_path: str) -> None:
    supabase.table("images").update({
        "thumbnail_path": thumbnail_path
    }).eq("id", image_id).execute()