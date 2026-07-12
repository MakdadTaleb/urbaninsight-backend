"""
UrbanInsight — FR-4 Runner
يُستدعى من api/services/analysis.py

المدخل : image_raw (np.ndarray float32 RGB خام من load_image_array)
المخرج : dict جاهز للـ analysis.py (percentages + mask_png_bytes + mask np.ndarray)
"""

import logging
from typing import Optional

import cv2
import numpy as np

from ml.segformer.pipeline import (
    IGNORE_INDEX,
    InferenceConfig,
    ModelManager,
    SegmentationPipeline,
    SegmentationResult,
)
from rasterio.features import shapes
from rasterio.crs import CRS
import json

logger = logging.getLogger(__name__)

WEIGHTS_PATH = "models/segfromerB2-land_cover-FR4.pth"

# ── Lazy init — نفس نمط YOLO runner ─────────────────────────
_manager:  Optional[ModelManager]       = None
_pipeline: Optional[SegmentationPipeline] = None


def get_pipeline() -> SegmentationPipeline:
    global _manager, _pipeline
    if _pipeline is None:
        _manager = ModelManager(
            model_path=WEIGHTS_PATH,
            device="auto",
            dtype="float32",
            warmup=True,
        )
        cfg = InferenceConfig(
            tile_size=512,
            stride=256,
            batch_size=8,
            use_tta=False,
        )
        _pipeline = SegmentationPipeline(_manager, cfg)
        logger.info("SegFormer land-cover pipeline ready")
    return _pipeline


def run_land_use(image_raw: np.ndarray) -> dict:
    """
    الدالة الرئيسية — تُستدعى من analysis.py

    image_raw : np.ndarray float32 RGB خام (من load_image_array)

    يرجع:
    {
        "land_use_mask":     np.ndarray uint8 [H,W] — في memory فقط، للـ FR-5/6
        "built_percentage":  float,
        "green_percentage":  float,
        "open_percentage":   float,
        "mask_png_bytes":    bytes  — PNG ملون للرفع على Storage
        "image_shape":       (H, W),
        "inference_time_ms": float,
    }

    ملاحظة: لا يكتب في DB ولا Storage — مسؤولية analysis.py
    """
    pipeline = get_pipeline()
    result   = pipeline.predict(image_raw)

    logger.info(
        f"run_land_use: built={result.class_stats.get('Built-up')}% "
        f"green={result.class_stats.get('Green')}% "
        f"open={result.class_stats.get('Open')}% "
        f"({result.inference_time_ms:.0f}ms)"
    )

    mask_png_bytes = _encode_mask_to_png(pipeline, result.mask)

    return {
        "land_use_mask":     result.mask,
        "built_percentage":  result.class_stats.get("Built-up", 0.0),
        "green_percentage":  result.class_stats.get("Green",    0.0),
        "open_percentage":   result.class_stats.get("Open",     0.0),
        "mask_png_bytes":    mask_png_bytes,
        "image_shape":       result.image_shape,
        "inference_time_ms": result.inference_time_ms,
    }


def compute_green_ratio_around_point(
    mask:      np.ndarray,
    px:        float,
    py:        float,
    radius_px: int,
) -> float:
    """
    نسبة الخضرة (class=1) ضمن دائرة نصف قطرها radius_px حول نقطة (px, py).
    يُستخدم لاحقاً في FR-6 لتصنيف وظيفة المبنى.

    radius_px = round(50 / gsd)  — يُحسب من الـ caller
    """
    h, w = mask.shape
    y0, y1 = max(0, int(py - radius_px)), min(h, int(py + radius_px))
    x0, x1 = max(0, int(px - radius_px)), min(w, int(px + radius_px))

    if y1 <= y0 or x1 <= x0:
        return 0.0

    yy, xx   = np.ogrid[y0:y1, x0:x1]
    circle   = (yy - py) ** 2 + (xx - px) ** 2 <= radius_px ** 2
    region   = mask[y0:y1, x0:x1]
    total    = int(circle.sum())

    if total == 0:
        return 0.0

    green = int(((region == 1) & circle).sum())
    return round(green / total * 100, 2)


# ── Private ───────────────────────────────────────────────────

def _encode_mask_to_png(pipeline: SegmentationPipeline, mask: np.ndarray) -> bytes:
    """يحوّل mask → PNG ملون (RGB) → bytes للرفع على Storage."""
    color_mask_rgb = pipeline.visualize(mask)
    color_mask_bgr = cv2.cvtColor(color_mask_rgb, cv2.COLOR_RGB2BGR)
    success, buf   = cv2.imencode(".png", color_mask_bgr)
    if not success:
        raise RuntimeError("Failed to encode land use mask to PNG")
    return buf.tobytes()


def mask_to_geojson(
    mask:      np.ndarray,
    transform, # Affine transform من meta
) -> dict:
    """
    يحوّل land use mask → GeoJSON FeatureCollection بـ lat/lng حقيقية.
    كل منطقة متجاورة من نفس الفئة تصبح Polygon مستقل.
    """


    features = []
    for geom, value in shapes(mask, transform=transform):
        value = int(value)
        if value == IGNORE_INDEX:
            continue
        features.append({
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "class_id":   value,
                "class_name": {0: "built", 1: "green", 2: "open"}.get(value, "unknown"),
            }
        })

    return {
        "type": "FeatureCollection",
        "features": features,
    }