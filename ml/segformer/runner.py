import logging
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage

from ml.segformer.pipeline import (
    IGNORE_INDEX,
    InferenceConfig,
    ModelManager,
    SegmentationPipeline,
)
from rasterio.features import shapes
from rasterio.crs import CRS
from pyproj import Transformer
from utils.polygon_simplifiction import _simplify_polygon_geometry , _get_epsilon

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
            device="cpu",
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
    transform,
    crs:       str = None,   
) -> dict:

    # حساب epsilon الصحيح حسب CRS
    actual_epsilon = _get_epsilon(crs)

    # rasterio.shapes يحتاج int32 — نحوّل مرة واحدة
    mask_int32 = mask.astype(np.int32)

    # نبني الـ transformer مرة واحدة خارج الحلقة
    transformer = None
    if crs:
        src_crs = CRS.from_string(crs)
        if not src_crs.is_geographic:
            transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)

    features = []
    for geom, value in shapes(mask_int32, transform=transform):
        value = int(value)
        if value == IGNORE_INDEX:
            continue

        # geom = _simplify_polygon_geometry(geom, epsilon=actual_epsilon)

        # تحويل للـ WGS84 لو مش geographic أصلاً
        if transformer:
            coords = geom["coordinates"]
            geom["coordinates"] = _transform_coords(coords, transformer)

        features.append({
            "type": "Feature",
            "geometry": geom,
            "properties": {
                "class_id":   value,
                "class_name": {0: "built", 1: "green", 2: "open"}.get(value, "unknown"),
            }
        })

    return {"type": "FeatureCollection", "features": features}

def clean_mask(mask: np.ndarray) -> np.ndarray:
    """يحذف البكسلات المنفردة (noise) بالـ morphological opening."""
    cleaned = mask.copy()  # ← نبدأ بالأصل
    for cls in [0, 1, 2]:
        binary = (mask == cls).astype(np.uint8)
        cleaned_cls = ndimage.binary_opening(binary, iterations=1)
        # نحذف فقط البكسلات التي كانت من هذا الـ class وتمت إزالتها
        noise = (mask == cls) & (~cleaned_cls)
        cleaned[noise] = 0   # نرجعها لـ 0 (built) — أو نتركها كما هي
    return cleaned


def _transform_coords(coords, transformer):
    """يحوّل إحداثيات GeoJSON بشكل recursive (يدعم Polygon + MultiPolygon).
    
    GeoJSON structure:
      Point:        [x, y]
      Ring:         [[x,y], [x,y], ...]
      Polygon:      [ring, ring, ...]
      MultiPolygon: [[ring,...], ...]
    """
    # نقطة واحدة — [x, y] — كلاهما أرقام
    if len(coords) >= 2 and isinstance(coords[0], (int, float)) and isinstance(coords[1], (int, float)):
        x, y = transformer.transform(coords[0], coords[1])
        return [x, y]
    # قائمة من قوائم — ندخل recursively
    return [_transform_coords(c, transformer) for c in coords]

def compute_land_use_areas(
    mask:            np.ndarray,
    built_percentage: float,
    green_percentage: float,
    open_percentage:  float,
    gsd:             float,
) -> dict:
    """
    يحسب المساحة الفعلية بالمتر المربع لكل فئة.
    مسؤولية واحدة: حساب فقط، لا inference ولا DB.
    """
    pixel_area_m2 = gsd ** 2
    total_pixels  = mask.size

    

    return {
        "built_m2": round((built_percentage / 100) * total_pixels * pixel_area_m2, 2),
        "green_m2": round((green_percentage / 100) * total_pixels * pixel_area_m2, 2),
        "open_m2":  round((open_percentage  / 100) * total_pixels * pixel_area_m2, 2),
    }