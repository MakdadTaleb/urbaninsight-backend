import asyncio
import logging
from api.services.analysis import(
     _percentile_normalize, _prepare_pipeline_data, _save_hitl_issues, 
     collect_hitl_issues, run_building_detection, run_density_metrics, 
     run_land_use_segmentation, run_llm_analysis, run_shadow_and_height
)
from repositories.images_repository import update_image_status

logger = logging.getLogger(__name__)


async def process_image(image_id: str):
    try:
        await update_image_status(image_id, "processing", progress=10)

        image_raw, meta = await _prepare_pipeline_data(image_id)

        # FR-2/3 (YOLO) و FR-4 (SegFormer) بالتوازي
        buildings, land_use_result = await asyncio.gather(
            run_building_detection(image_id, image_raw, meta),
            run_land_use_segmentation(image_id, image_raw, meta),
        )

        if meta['skip_height_estimation']:
            await update_image_status(image_id, "processing", progress=55)
        else:
            # FR-5 — Shadow Detection + Ray Casting
            buildings = await run_shadow_and_height(
            image_raw = image_raw,
            buildings   = buildings,
            meta        = meta,
        )
        
        await update_image_status(image_id, "processing", progress=75)

        # FR-6 — لاحقاً

        density_metrics = await run_density_metrics(
            image_id        = image_id,
            buildings       = buildings,
            land_use_result = land_use_result,  
        )
        await update_image_status(image_id, "processing", progress=85)


        llm_result = await run_llm_analysis(
            image_id        = image_id,
            buildings       = buildings,
            land_use_result = land_use_result,
            density_metrics = density_metrics,
        )
        await update_image_status(image_id, "processing", progress=92)


        #Collect HITL issues + تحديد الحالة النهائية
        issues = collect_hitl_issues(buildings)
        if issues:
            await _save_hitl_issues(image_id, issues)
            await update_image_status(image_id, "needs_review", progress=100)
        else:
            await update_image_status(image_id, "completed", progress=100)

    except Exception as e:
        logger.error(f"process_image error: {e}")
        await update_image_status(image_id, "failed", progress=0)