import asyncio
import logging

import numpy as np

from api.services.analysis import (
    _prepare_meta_only,
    _prepare_pipeline_data,
    _save_hitl_issues,
    collect_hitl_issues,
    run_building_detection,
    run_density_metrics,
    run_function_classification,
    run_land_use_segmentation,
    run_llm_analysis,
    run_shadow_and_height,
)
from repositories.images_repository import update_image_status

logger = logging.getLogger(__name__)


async def process_image(
    image_id:    str,
    image_array: np.ndarray | None  = None,
) -> None:
    try:
        await update_image_status(image_id, "processing", progress=10)

        if  image_array is not None:
            # الحالة 1 — metadata كانت كاملة، البيانات ممررة من الذاكرة
            meta = await _prepare_meta_only(image_id)
        else:
            # الحالة 2 — HITL أو Retry، ننزّل من Storage
            image_array, meta = await _prepare_pipeline_data(image_id)

        # FR-2/3 needs the original GeoTIFF bytes, while FR-4 needs the numpy array.
 
        buildings = await run_building_detection(image_id, image_array, meta)

        await update_image_status(image_id, "processing", progress=15, stage="Building Detection")

        land_use_result = await run_land_use_segmentation(image_id, image_array, meta)

        await update_image_status(image_id, "processing", progress=45, stage="Land Use Analysis")

        # FR-5 — shadow detection and height estimation.
        if meta.get("skip_height_estimation", False):
            for building in buildings:
                building["shadow_status"] = "skipped"
                building["height_m"] = None
                building["shadow_length_m"] = None
                building["floors"] = None
                building["height_confidence"] = None
        else:
            buildings = await run_shadow_and_height(
                image_raw=image_array,
                buildings=buildings,
                meta=meta,
            )
        await update_image_status(image_id, "processing", progress=65, stage="Height Estimation")

        # FR-6 — calculate the image bbox from the stored GeoTIFF transform,
        # fetch/classify OSM buildings, match them to YOLO buildings, and save
        # the result in building_functions.
        buildings = await run_function_classification(
            image_id=image_id,
            buildings=buildings,
            image_array=image_array,
            meta=meta,
        )
        await update_image_status(image_id, "processing", progress=80, stage="Function Classification")

        # FR-8 — density metrics.
        density_metrics = await run_density_metrics(
            image_id=image_id,
            buildings=buildings,
            land_use_result=land_use_result,
        )
        await update_image_status(image_id, "processing", progress=88, stage="Density Metrics")

        # FR-9 — textual analysis.
        try:
            await run_llm_analysis(
                image_id=image_id,
                buildings=buildings,
                land_use_result=land_use_result,
                density_metrics=density_metrics,
            )
            await update_image_status(image_id, "processing", progress=95, stage="AI Analysis")
            
        except Exception as e:
            logger.warning(f"FR-9 LLM failed (non-critical): {e}")

        issues = collect_hitl_issues(buildings)
        if issues:
            await _save_hitl_issues(image_id, issues)
            await update_image_status(image_id, "needs_review", progress=100)
        else:
            await update_image_status(image_id, "completed", progress=100)

    except Exception:
        logger.exception("process_image failed for image_id=%s", image_id)
        try:
            await update_image_status(image_id, "failed", progress=0)
        except Exception:
            logger.exception("Could not mark image %s as failed", image_id)
        raise
