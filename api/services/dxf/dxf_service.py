"""
UrbanInsight — DXF Export Service
"""

import asyncio
import json
import logging
from typing import Optional

from api.services.dxf.generator import generate_dxf
from utils.supabase_client import supabase
from utils.storage import BUCKET, get_signed_url
from api.services.results_service import get_image_results

logger = logging.getLogger(__name__)


async def _download_geojson(path: str) -> Optional[dict]:
    """يحمّل GeoJSON من Storage ويحوّله لـ dict."""
    try:
        raw = await asyncio.to_thread(
            supabase.storage.from_(BUCKET).download, path
        )
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"GeoJSON download failed ({path}): {e}")
        return None


async def create_dxf_export(image_id: str, user_id: str) -> bytes:
    # 1. جلب البيانات
    data = await get_image_results(image_id, user_id)
    if not data:
        raise ValueError(f"Image {image_id} not found")

    # 2. تحميل الـ GeoJSONs
    buildings_geojson = None
    landuse_geojson   = None

    first_building = (
        supabase.table("buildings")
        .select("mask_path")
        .eq("image_id", image_id)
        .limit(1)
        .execute()
    )
    if first_building.data:
        buildings_path = first_building.data[0].get("mask_path")
        if buildings_path:
            buildings_geojson = await _download_geojson(buildings_path)

    landuse_raw = (
        supabase.table("land_use_results")
        .select("mask_path")
        .eq("image_id", image_id)
        .maybe_single()
        .execute()
    ).data
    if landuse_raw and landuse_raw.get("mask_path"):
        landuse_geojson = await _download_geojson(landuse_raw["mask_path"])

    # 3. توليد DXF وإرجاعه مباشرة
    dxf_bytes = await asyncio.to_thread(
        generate_dxf, data, buildings_geojson, landuse_geojson
    )

    logger.info(f"DXF generated: {len(dxf_bytes)/1024:.1f}KB | image={image_id}")
    return dxf_bytes