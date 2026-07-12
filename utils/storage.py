import logging
import uuid
from utils.supabase_client import supabase
import os
from io import BytesIO

BUCKET = os.getenv("STORAGE_BUCKET", "urbaninsight-images")

logger = logging.getLogger(__name__)


async def upload_geotiff(contents: bytes, filename: str, user_id: str) -> str:
    try:
        ext = filename.split(".")[-1]
        path = f"{user_id}/{uuid.uuid4()}.{ext}"

        supabase.storage.from_(BUCKET).upload(
            path=path,
            file=contents,
            file_options={"content-type": "image/tiff"}
        )
        return path
    except Exception as e:
        logger.error(f"upload_geotiff error: {str(e)}")
        raise

async def download_file(file_path: str) -> bytes:
    try:
        response = supabase.storage.from_(BUCKET).download(file_path)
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