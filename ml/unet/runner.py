"""
UrbanInsight — FR-5 UNet Runner
يُستدعى من api/services/analysis.py

المدخل : image_uint8 (np.ndarray uint8 RGB — بعد percentile normalize)
المخرج : ShadowResult جاهز لـ ray_casting
"""

import logging
from typing import Optional

import numpy as np

from config import get_ml_config
from ml.unet.pipeline import ShadowPipeline, ShadowResult, UNetModelManager

logger = logging.getLogger(__name__)

# ── Lazy init — نفس نمط YOLO + SegFormer ─────────────────────
_manager:  Optional[UNetModelManager] = None
_pipeline: Optional[ShadowPipeline]   = None

cfg = get_ml_config()

def get_pipeline() -> ShadowPipeline:
    global _manager, _pipeline
    if _pipeline is None:
        _manager  = UNetModelManager(
            weights_path = cfg.unet_weights_path,
            device       = cfg.unet_device,
        )
        _pipeline = ShadowPipeline(_manager)
        logger.info("FSDNet shadow pipeline ready")
    return _pipeline


def run_shadow_detection(image_uint8: np.ndarray) -> ShadowResult:
    """
    الدالة الرئيسية — inference فقط، لا DB ولا Storage.
    مسؤولية واحدة: يشغّل FSDNet ويرجع ShadowResult.

    image_uint8: np.ndarray uint8 RGB (بعد percentile normalize من load_image_array)
    """
    pipeline = get_pipeline()
    result   = pipeline.predict(image_uint8)

    logger.info(
        f"run_shadow_detection: {len(result.shadow_objects)} shadow objects | "
        f"{result.inference_time_ms:.0f}ms"
    )

    return result
