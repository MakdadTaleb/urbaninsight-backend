import logging
import uuid
import cv2
import numpy as np
from typing import Optional

from ml.yolo.pipeline import UrbanInsightPipeline
from ml.yolo.merge import merge_detections

logger = logging.getLogger(__name__)

CONF_THRESHOLD    = 0.25
HITL_THRESHOLD    = 0.60
WEIGHTS_PATH      = "models/yolo-seg8-building-detection-FR3&4.pt"
MERGE_THRESHOLD   = 0.05

# تحميل الموديل مرة واحدة عند بدء الـ worker
_pipeline: Optional[UrbanInsightPipeline] = None


def get_pipeline() -> UrbanInsightPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = UrbanInsightPipeline(
            weights_path   = WEIGHTS_PATH,
            tile_size      = 640,
            overlap        = 0.25,
            conf           = CONF_THRESHOLD,
            color_transfer = True,
            device         = "cpu",  
        )
        logger.info("YOLOv8 pipeline loaded")
    return _pipeline


def run_yolo(image_raw: np.ndarray, meta: dict) -> list:
    """
    الدالة الرئيسية — تُستدعى من analysis.py

    image_bytes : bytes الصورة من Supabase Storage
    meta        : dict فيه gsd, transform, crs من FR-1

    يرجع: list of building dicts (Accumulator Pattern)
    """
    pipeline = get_pipeline()

    # 1. Inference
    result = pipeline.predict(image_raw, draw_mode=None)

    img_h, img_w = result["image_size"]

    # 2. Merge
    merged = merge_detections(
        result["detections"],
        img_shape     = (img_h, img_w),
        iou_threshold = MERGE_THRESHOLD,
    )

    logger.info(f"run_yolo: {len(merged)} buildings detected")

    # 3. بناء الـ Accumulator لكل مبنى
    buildings = []
    for det in merged:
        building = _build_accumulator(det, meta, img_w, img_h)
        if building:
            buildings.append(building)

    return buildings


# ── Private ──────────────────────────────────────────────────────

def _build_accumulator(det: dict, meta: dict, img_w: int, img_h: int) -> Optional[dict]:
    """
    يحوّل detection واحد → Accumulator dict كامل.
    """
    try:
        mask_px = det["mask_px"]           # np.array [[x,y], ...]
        bbox    = det["bbox"]              # [x, y, w, h]
        conf    = det["conf"]

        # bbox
        bx, by, bw, bh = bbox

        # centroid بالبكسل — مركز الـ bbox
        cx = bx + bw / 2
        cy = by + bh / 2

        # centroid → lat/lng
        centroid_lat, centroid_lng = _pixel_to_latlon(cx, cy, meta)

        # footprint area
        footprint_area_m2 = _compute_footprint_area(mask_px, meta["gsd"])

        # shape ratio (width / height)
        shape_ratio = round(bw / bh, 4) if bh > 0 else 1.0
        
        # تحويل mask → GeoJSON
        mask_geojson = _mask_to_geojson(mask_px, meta)

        # binary mask جاهز للـ FR-5 — نفس منطق النوتبوك
        _pts   = np.array(mask_px, dtype=np.int32)
        _bmask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(_bmask, [_pts], 1)

        return {
            # ── IDs ──────────────────────────────────────────
            "building_id":          str(uuid.uuid4()),

            # ── bbox بالبكسل (للـ DB) ────────────────────────
            "bbox_x":               bx,
            "bbox_y":               by,
            "bbox_width":           bw,
            "bbox_height":          bh,

            # ── mask كامل (للـ FR-5 و FR-6) ──────────────────
            "mask_px":              mask_px,  # np.array — لا يُحفظ في DB
            "mask":                 _bmask,    # binary [H,W] — للـ FR-5 مباشرة
            "mask_geojson": mask_geojson,  # للـ Flutter والخريطة

            # ── centroid ─────────────────────────────────────
            "centroid_orig":        (cx, cy),
            "centroid_lat":         centroid_lat,
            "centroid_lng":         centroid_lng,

            # ── metrics ──────────────────────────────────────
            "footprint_area_m2":    footprint_area_m2,
            "shape_ratio":          shape_ratio,
            "detection_confidence": conf,

            # ── HITL flag ────────────────────────────────────
            "needs_hitl":           conf < HITL_THRESHOLD,

            # ── FR-5, FR-6 يضيفون هنا لاحقاً ─────────────────
            "shadow_status":        None,
            "height_m":             None,
            "floors":               None,
            "height_confidence":    None,
            "function":             None,
            "classification_source": None,
            "source_osm_id":         None,
            "match_distance_m":      None,
            "classification_reason": None,
            "shadow_candidates":      None,
        }

    except Exception as e:
        logger.error(f"_build_accumulator error: {e}")
        return None


def _pixel_to_latlon(px: float, py: float, meta: dict):
    """يحوّل بكسل → lat/lng باستخدام rasterio transform."""
    try:
        import rasterio.transform as rt
        from pyproj import Transformer

        transform = meta["transform"]
        lon, lat  = rt.xy(transform, py, px)

        if meta.get("crs"):
            import rasterio.crs as rcrs
            crs = rcrs.CRS.from_string(meta["crs"])
            if not crs.is_geographic:
                transformer = Transformer.from_crs(
                    crs, "EPSG:4326", always_xy=True
                )
                lon, lat = transformer.transform(lon, lat)

        return round(float(lat), 6), round(float(lon), 6)

    except Exception as e:
        logger.error(f"_pixel_to_latlon error: {e}")
        return None, None


def _compute_footprint_area(mask_px: np.ndarray, gsd: float) -> float:
    """يحسب مساحة المبنى بالمتر المربع من الـ polygon."""
    try:
        # مساحة الـ polygon بالبكسل بـ Shoelace formula
        area_px = 0.5 * abs(
            np.dot(mask_px[:, 0], np.roll(mask_px[:, 1], 1)) -
            np.dot(mask_px[:, 1], np.roll(mask_px[:, 0], 1))
        )
        return round(area_px * (gsd ** 2), 2)
    except Exception as e:
        logger.error(f"_compute_footprint_area error: {e}")
        return 0.0
    

def _mask_to_geojson(mask_px: np.ndarray, meta: dict) -> dict:
    """
    يحوّل polygon بالبكسل → GeoJSON Polygon بـ lat/lng.
    """
    coordinates = []
    for pt in mask_px:
        lat, lng = _pixel_to_latlon(float(pt[0]), float(pt[1]), meta)
        if lat is not None:
            coordinates.append([lng, lat])  # GeoJSON: [lng, lat]

    # GeoJSON يحتاج أول نقطة = آخر نقطة (مغلق)
    if coordinates and coordinates[0] != coordinates[-1]:
        coordinates.append(coordinates[0])

    return {
        "type": "Polygon",
        "coordinates": [coordinates]
    }