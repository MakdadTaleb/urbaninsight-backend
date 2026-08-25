import io
import logging
import math
from typing import Optional
import httpx
import numpy as np
from celery import result
from utils.solar import extract_solar
import rasterio

logger = logging.getLogger(__name__)

MIN_GSD = 0  
MAX_GSD = 5.0


def validate_geotiff(contents: bytes) -> Optional[dict]:
    """
    يتحقق من صحة ملف GeoTIFF ويستخرج كل الـ metadata اللازمة.
    يرجع dict أو None لو فشل التحقق الأساسي.
    """
    try:
        with rasterio.open(io.BytesIO(contents)) as src:

            # 1. التحقق من CRS
            if src.crs is None:
                logger.warning("validate_geotiff: no CRS found")
                return {
                    "valid": False,
                    "error_code": "NO_CRS",
                    "detail": "File has no coordinate reference system."
                }
                        
            logger.info(f"validate_geotiff: CRS={src.crs.to_string()}")

            # 2. استخراج GSD
            gsd = _extract_gsd(src)
            if gsd is None:
                logger.warning("validate_geotiff: could not compute GSD")
                return {
                    "valid": False, 
                    "error_code": "GSD_UNREADABLE",
                    "detail": "Could not extract GSD from transform."
                }
                        
            logger.info(f"validate_geotiff: GSD={gsd}m")

            if not (MIN_GSD <= gsd <= MAX_GSD):
                logger.warning(
                    f"validate_geotiff: GSD={gsd}m out of range "
                    f"[{MIN_GSD}, {MAX_GSD}]"
                )
                return {
                    "valid": False,
                    "error_code": "GSD_OUT_OF_RANGE", 
                    "detail": f"GSD={gsd}m — must be between {MIN_GSD}m and {MAX_GSD}m."
                }

            # 3. استخراج Solar angles من solar.py
            solar = extract_solar(src)

            # 4. تجميع النتيجة
            result = {
                "gsd":             gsd,
                "crs":             src.crs.to_string(),
                "width":           src.width,
                "height":          src.height,
                "transform":       list(src.transform)[:6],
                "band_count":      src.count,
                "sun_azimuth":     solar.get("sun_azimuth"),
                "sun_elevation":   solar.get("sun_elevation"),
                "captured_at":     solar.get("captured_at"),
                "lng":             solar.get("lng"),
                "lat":             solar.get("lat"),
                "solar_available": (
                    solar.get("sun_azimuth") is not None
                    and solar.get("sun_elevation") is not None
                ),
                "hitl_required":   False,
            }

            if not result["solar_available"]:
                result["hitl_required"] = True
                logger.info(
                    "validate_geotiff: solar angles missing — "
                    "HITL will be triggered"
                )

        return {"valid": True, **result}
    
    except rasterio.errors.RasterioIOError as e:
        logger.warning(f"validate_geotiff: invalid raster file — {e}")
        return None
    except Exception as e:
        logger.error(f"validate_geotiff error: {e}")
        return None


def _extract_gsd(src) -> Optional[float]:
    try:
        pixel_x = abs(src.transform.a)
        pixel_y = abs(src.transform.e)

        if src.crs and src.crs.is_geographic:
            # لازم نعرف خط العرض (latitude) الفعلي للصورة عشان نصحح longitude
            bounds = src.bounds
            center_lat = (bounds.top + bounds.bottom) / 2

            meters_per_degree_lat = 111_320
            meters_per_degree_lon = 111_320 * math.cos(math.radians(center_lat))

            pixel_x = pixel_x * meters_per_degree_lon   # longitude
            pixel_y = pixel_y * meters_per_degree_lat   # latitude

        return round((pixel_x + pixel_y) / 2, 4)

    except Exception as e:
        logger.error(f"_extract_gsd error: {e}")
        return None
    

# utils/geo.py
def load_image_array(image_bytes: bytes) -> np.ndarray:
    """
    يقرأ GeoTIFF من bytes ويرجع RGB float32 خام.
    لا يطبق أي normalization — كل pipeline مسؤول عن normalizationه.
    """
    with rasterio.open(io.BytesIO(image_bytes)) as src:
        if src.count >= 3:
            img = src.read([1, 2, 3]).transpose(1, 2, 0)
        else:
            band = src.read(1)
            img = np.stack([band, band, band], axis=-1)
    
        if src.dtypes[0] == 'uint8':
            return img.astype(np.uint8)

    return img.astype(np.float32)

async def get_location_name(lat: float, lng: float) -> str:
    """يستخرج اسم المنطقة من الإحداثيات عبر Nominatim."""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={
                    "lat":             lat,
                    "lon":             lng,
                    "format":          "json",
                    "zoom":            14,
                    "accept-language": "ar",
                },
                headers={"User-Agent": "UrbanInsight/1.0"},
                timeout=5.0,
            )
        addr = resp.json().get("address", {})
        return (
            addr.get("suburb")       or
            addr.get("city_district") or
            addr.get("town")         or
            addr.get("city")         or
            addr.get("county")       or
            "منطقة غير محددة"
        )
    except Exception as e:
        logger.warning(f"Reverse geocoding failed: {e}")
        return "منطقة غير محددة"
