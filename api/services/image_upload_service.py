import logging
from typing import Optional
from fastapi import HTTPException
from api.services.run_pipeline import process_image
from utils.geo import get_location_name, validate_geotiff
from utils.solar import parse_json_metadata, parse_xml_metadata
from utils.storage import geotiff_to_rgb_thumbnail, upload_geotiff, delete_file
from repositories.images_repository import (
    create_image, delete_image, update_image_metadata,
    update_image_status, get_image_by_id,
    update_image_thumbnail,
)
from api.schemas.image import ImageUploadResponse
from utils.solar import _parse_datetime_string
from pysolar.solar import get_altitude, get_azimuth
from utils.geo import load_image_array
from utils.storage import geotiff_to_rgb_thumbnail, upload_thumbnail
import asyncio


logger = logging.getLogger(__name__)

async def handle_image_upload(
    contents:      bytes,
    filename:      str,
    user_id:       str,
    location_name: Optional[str] = None,   # ← أضف هذا
) -> ImageUploadResponse:

    image_path = None
    image = None # نقطة الـ rollback

    try:
        #المرحلة الأولى: validations — لا كتابة 
        _validate_extension(filename)
        meta = _validate_file(contents)
        warnings = _build_warnings(meta)

        #   أول كتابة — Storage 
        image_path = await _upload_file(contents, filename, user_id)

        image_raw       = load_image_array(contents)
        thumbnail_bytes = geotiff_to_rgb_thumbnail(image_raw)

        # ── المرحلة الثالثة: ثاني كتابة — DB 
        # لو فشلت نحذف الملف من Storage
        image = await _save_image_record(user_id, image_path, meta, location_name)
        
        thumbnail_path = await upload_thumbnail(thumbnail_bytes, image["id"])
        await update_image_thumbnail(image["id"], thumbnail_path)

        # ── المرحلة الرابعة: HITL check 
        if meta["hitl_required"]:
            await update_image_status(image["id"], "awaiting_metadata")
            hitl = _build_hitl_options(image["id"])
            return ImageUploadResponse(
                image_id=image["id"],
                warnings=warnings,
                **hitl
            )

        # ── المرحلة الخامسة: ابدأ الـ pipeline 
        # asyncio.create_task(process_image(image["id"]))

        asyncio.create_task(
            process_image(
                image_id    = image["id"],
                image_array = image_raw, 
            )
        )
        return ImageUploadResponse(
            image_id=image["id"],
            status="processing",
            warnings=warnings
        )

    except HTTPException:
        if image_path:
            await _delete_file(image_path)
        raise

    except Exception as e:

        logger.error(f"handle_image_upload unexpected error: {e}")
        if image_path:
            await _delete_file(image_path)

        if image and image.get("id"):
            await delete_image(image["id"])

        raise HTTPException(
            status_code=500,
            detail={
                "error": "upload_failed",
                "message": "An unexpected error occurred during upload."
            }
        )


async def handle_metadata_file(image_id: str,user_id: str,file_contents: bytes,filename: str) -> ImageUploadResponse:

    image = await _get_image_awaiting(image_id, user_id)

    # نحدد النوع من الامتداد
    if filename.lower().endswith(".json"):
        solar = parse_json_metadata(file_contents)
    else:  # .xml, .imd, .dim
        solar = parse_xml_metadata(file_contents)

    if not solar:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "metadata_parse_failed",
                "message": "Could not extract sun angles or timestamp from the provided file."
            }
        )

    # لو ما وجدنا sun angles مباشرة لكن وجدنا timestamp → نحسب بـ pysolar
    if solar.get("sun_azimuth") is None and solar.get("captured_at"):

        lat = image.get("lat")
        lng = image.get("lng")

        if lat and lng:
            timestamp = _parse_datetime_string(solar["captured_at"])
            if timestamp:
                sun_elevation = get_altitude(lat, lng, timestamp)
                sun_azimuth   = get_azimuth(lat, lng, timestamp)

                if sun_elevation > 0:
                    solar["sun_azimuth"]   = round(sun_azimuth, 4)
                    solar["sun_elevation"] = round(sun_elevation, 4)

    if not solar.get("sun_azimuth"):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "solar_angles_unavailable",
                "message": "Could not determine sun angles. Please enter timestamp manually."
            }
        )

    return await _apply_solar_and_start(image_id, solar)


async def handle_metadata_manual(image_id: str, user_id: str, timestamp_str: str) -> ImageUploadResponse:

    image = await _get_image_awaiting(image_id, user_id)

    # 1. parse الـ timestamp
    timestamp = _parse_datetime_string(timestamp_str)
    if not timestamp:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_timestamp",
                "message": "Invalid timestamp format. Expected: YYYY-MM-DD HH:MM:SS"
            }
        )

    # 2. lat/lng من DB
    lat = image.get("lat")
    lng = image.get("lng")
    if lat is None or lng is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "missing_coordinates",
                "message": "Image center coordinates not found."
            }
        )

    # 3. احسب solar angles
    try:
        sun_elevation = get_altitude(lat, lng, timestamp)
        sun_azimuth   = get_azimuth(lat, lng, timestamp)
    except Exception as e:
        logger.error(f"handle_metadata_manual: pysolar error — {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "solar_computation_failed",
                "message": "Could not compute solar angles from provided timestamp."
            }
        )

    if sun_elevation <= 0:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "sun_below_horizon",
                "message": f"Sun is below horizon at this time ({sun_elevation:.1f}°). Please verify the timestamp."
            }
        )

    # 4. ابدأ الـ pipeline
    return await _apply_solar_and_start(image_id, {
        "sun_azimuth":   round(sun_azimuth, 4),
        "sun_elevation": round(sun_elevation, 4),
        "captured_at":   timestamp.isoformat(),
    })


async def handle_metadata_skip(image_id: str,user_id: str,confirm_skip: bool) -> ImageUploadResponse:

    await _get_image_awaiting(image_id, user_id)

    if not confirm_skip:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "confirmation_required",
                "message": "Please confirm you understand that height estimation will not be available."
            }
        )

    await update_image_metadata(image_id, {
        "skip_height_estimation": True,
        "status": "processing",
    })

    asyncio.create_task(process_image(image_id))

    return ImageUploadResponse(
        image_id=image_id,
        status="processing",
        warnings=["Height estimation, floor count, FAR, and population estimate will not be available."]
    )

def _validate_extension(filename: str) -> None:
    if not filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_format",
                "message": "Only GeoTIFF files are accepted."
            }
        )
    

def _validate_file(contents: bytes) -> dict:
    meta = validate_geotiff(contents)

    if meta is None:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "CORRUPT_FILE",
                "message": "File could not be read as a GeoTIFF.",
                "hint": "Ensure the file is a valid GeoTIFF (.tif, .tiff)."
            }
        )

    if not meta.get("valid"):
        raise HTTPException(
            status_code=422,
            detail={
                "error": meta["error_code"],
                "message": meta["detail"],
                "hint": _get_hint(meta["error_code"])
            }
        )

    return meta


def _get_hint(error_code: str) -> str:
    hints = {
        "NO_CRS":          "File must be a georeferenced GeoTIFF with a valid CRS.",
        "GSD_UNREADABLE":  "File transform is missing or invalid.",
        "GSD_OUT_OF_RANGE": "Acceptable resolution is between 0.05m and 5.0m per pixel.",
    }
    return hints.get(error_code, "Please verify the file and try again.")

async def _upload_file(contents: bytes, filename: str, user_id: str) -> str:
    image_path = await upload_geotiff(contents, filename, user_id)
    if not image_path:
        raise Exception("Storage upload returned no path")
    return image_path


async def _save_image_record(
    user_id:       str,
    image_path:    str,
    meta:          dict,
    location_name: Optional[str] = None,
) -> dict:
    
    if not location_name:
        lat = meta.get("lat")
        lng = meta.get("lng")
        if lat and lng:
            location_name = await get_location_name(lat, lng)

    image = await create_image(
        transform=meta["transform"],
        user_id=user_id,
        image_path=image_path,
        gsd=meta["gsd"],
        crs=meta["crs"],
        lng=meta["lng"],
        lat=meta["lat"],
        captured_at=meta.get("captured_at"),
        sun_azimuth=meta.get("sun_azimuth"),
        sun_elevation=meta.get("sun_elevation"),
        original_width=meta["width"],
        original_height=meta["height"],
        location_name=location_name,
    )
    return image


def _build_warnings(meta: dict) -> list[str]:
    warnings = []
    if meta.get("sun_elevation") and meta["sun_elevation"] < 15:
        warnings.append(
            f"Low sun elevation ({meta['sun_elevation']:.1f}°) — "
            "height estimation may be unreliable."
        )
    return warnings


def _build_hitl_options(image_id: str) -> dict:
    return {
        "status": "awaiting_metadata",
        "hitl_required": True,
        "hitl_message": (
            "Timestamp not found in image. "
            "Solar angles are required for height estimation."
        ),
        "hitl_options": [
            {
                "option": "upload_file",
                "label": "Upload metadata file (XML, IMD, JSON)",
                "endpoint": f"/api/images/{image_id}/metadata/file"
            },
            {
                "option": "manual_entry",
                "label": "Enter GSD and timestamp manually",
                "endpoint": f"/api/images/{image_id}/metadata/manual"
            },
            {
                "option": "skip_heights",
                "label": "Continue without height estimation",
                "endpoint": f"/api/images/{image_id}/metadata/skip"
            }
        ]
    }

async def _delete_file(image_path: str) -> None:
    try:
        await delete_file(image_path)
    except Exception as e:
        logger.error(f"rollback _delete_file failed: {e}")
        


    


async def _get_image_awaiting(image_id: str, user_id: str) -> dict:
    image = await get_image_by_id(image_id, user_id)
    if not image:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": "Image not found."})
    if image.get("status") != "awaiting_metadata":
        raise HTTPException(status_code=400, detail={"error": "invalid_state", "message": f"Image status is '{image['status']}', expected 'awaiting_metadata'."})
    return image


async def _apply_solar_and_start(image_id: str, solar: dict) -> ImageUploadResponse:

    captured_at = solar.get("captured_at")

    # نحوّل لـ ISO format لو كان بصيغة غير معيارية
    if captured_at:
        parsed = _parse_datetime_string(str(captured_at))
        captured_at = parsed.isoformat() if parsed else None

    await update_image_metadata(image_id, {
        "sun_azimuth":   solar["sun_azimuth"],
        "sun_elevation": solar["sun_elevation"],
        "captured_at":   captured_at,
        "status":        "processing",
    })
    asyncio.create_task(process_image(image_id))

    return ImageUploadResponse(image_id=image_id, status="processing")






