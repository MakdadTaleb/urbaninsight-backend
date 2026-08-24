import logging
import uuid
import cv2
import numpy as np
from typing import Optional

from config import get_ml_config
from ml.yolo.pipeline import UrbanInsightPipeline
from ml.yolo.merge import merge_detections
from ml.yolo.polygon_regularizer import regularize_building_polygon

logger = logging.getLogger(__name__)

# تحميل الموديل مرة واحدة عند بدء الـ worker
_pipeline: Optional[UrbanInsightPipeline] = None


cfg = get_ml_config()

CONF_THRESHOLD  = cfg.yolo_conf_threshold
HITL_THRESHOLD  = cfg.yolo_hitl_threshold
MERGE_THRESHOLD = cfg.yolo_merge_threshold

def get_pipeline() -> UrbanInsightPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = UrbanInsightPipeline(
            weights_path = cfg.yolo_weights_path,
            tile_size    = cfg.yolo_tile_size,
            overlap      = cfg.yolo_overlap,
            conf         = cfg.yolo_conf_threshold,
            color_transfer = True,
            device       = cfg.yolo_device,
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

def _build_accumulator(
    det: dict,
    meta: dict,
    img_w: int,
    img_h: int,
) -> Optional[dict]:
    """
    يحوّل detection واحد إلى Accumulator dict كامل.

    نحافظ على:
        mask_px
        mask_parts_px
        mask

    كما خرجت من YOLO / merge لاستخدامها في التحليل.

    ونضيف:
        cad_polygon_px
        cad_polygon_parts_px

    كنسخة هندسية مبسطة ونظيفة للاستخدام لاحقاً في DXF / AutoCAD.
    """

    try:

        # ========================================================
        # 1. Original YOLO geometry
        # ========================================================

        mask_px = np.asarray(
            det["mask_px"],
            dtype=np.int32,
        )

        mask_parts_px = det.get(
            "mask_parts_px",
            [mask_px],
        )

        # تحويل جميع أجزاء المبنى إلى numpy arrays
        mask_parts_px = [
            np.asarray(
                part,
                dtype=np.int32,
            )
            for part in mask_parts_px
            if (
                part is not None
                and len(part) >= 3
            )
        ]

        if not mask_parts_px:

            logger.warning(
                "_build_accumulator: "
                "building has no valid mask parts"
            )

            return None


        # ========================================================
        # 2. CAD Polygon Regularization
        # ========================================================
        #
        # هنا نبني نسخة ثانية فقط.
        #
        # mask_parts_px:
        #     YOLO الأصلي
        #
        # cad_polygon_parts_px:
        #     النسخة الهندسية النظيفة
        #
        # ========================================================

        cad_results = []

        cad_polygon_parts_px = []

        for part_index, part in enumerate(
            mask_parts_px,
            start=1,
        ):

            regularized = regularize_building_polygon(
                part
            )

            cad_points = np.asarray(
                regularized["points"],
                dtype=np.int32,
            )

            if (
                cad_points.ndim == 2
                and cad_points.shape[1] == 2
                and len(cad_points) >= 3
            ):

                cad_results.append(
                    regularized
                )

                cad_polygon_parts_px.append(
                    cad_points
                )

                # ----------------------------------------------
                # Debug information
                # ----------------------------------------------

                logger.info(
                    "CAD regularization part=%d: "
                    "%d -> %d vertices | "
                    "mode=%s | "
                    "IoU=%.4f | "
                    "area_error=%.2f%%",
                    part_index,
                    regularized[
                        "original_points"
                    ],
                    regularized[
                        "final_points"
                    ],
                    regularized[
                        "mode"
                    ],
                    regularized[
                        "iou"
                    ],
                    regularized[
                        "area_error"
                    ] * 100.0,
                )


        # ========================================================
        # Fallback
        # ========================================================
        #
        # إذا regularization فشلت لأي سبب
        # لا نخسر المبنى.
        #
        # نرجع إلى YOLO الأصلي.
        # ========================================================

        if not cad_polygon_parts_px:

            logger.warning(
                "CAD regularization failed, "
                "using original YOLO geometry"
            )

            cad_polygon_parts_px = [
                part.copy()
                for part in mask_parts_px
            ]


        # ========================================================
        # أكبر CAD Polygon
        # ========================================================
        #
        # للتوافق مع أي كود مستقبلي يحتاج Polygon واحد.
        #
        # أما الشكل الكامل:
        #
        # cad_polygon_parts_px
        #
        # ========================================================

        cad_polygon_px = max(
            cad_polygon_parts_px,
            key=lambda pts: abs(
                cv2.contourArea(
                    np.asarray(
                        pts,
                        dtype=np.int32,
                    ).reshape(
                        -1,
                        1,
                        2,
                    )
                )
            ),
        )


        # ========================================================
        # 3. Detection information
        # ========================================================

        bbox = det["bbox"]

        conf = float(
            det["conf"]
        )

        bx, by, bw, bh = bbox


        # ========================================================
        # 4. Centroid
        # ========================================================
        #
        # حالياً نحافظ على نفس منطقك:
        # مركز Bounding Box.
        #
        # ========================================================

        cx = (
            bx
            +
            bw / 2
        )

        cy = (
            by
            +
            bh / 2
        )

        centroid_lat, centroid_lng = (
            _pixel_to_latlon(
                cx,
                cy,
                meta,
            )
        )


        # ========================================================
        # 5. Original footprint area
        # ========================================================
        #
        # مهم:
        #
        # المساحة تبقى محسوبة من YOLO الأصلي.
        #
        # لا نحسبها من CAD polygon حتى لا نغير نتائج التحليل.
        #
        # ========================================================

        footprint_area_m2 = round(
            sum(
                _compute_footprint_area(
                    part,
                    meta["gsd"],
                )
                for part
                in mask_parts_px
            ),
            2,
        )


        # ========================================================
        # 6. Shape Ratio
        # ========================================================

        shape_ratio = (
            round(
                bw / bh,
                4,
            )
            if bh > 0
            else 1.0
        )


        # ========================================================
        # 7. Original GeoJSON
        # ========================================================
        #
        # حالياً الخريطة تبقى تعرض YOLO الأصلي.
        #
        # لاحقاً إذا أحببنا عرض الـ CAD polygon
        # نبدل فقط هذا السطر.
        #
        # ========================================================

        mask_geojson = (
            _mask_parts_to_geojson(
                mask_parts_px,
                meta,
            )
        )


        # ========================================================
        # 8. Original Binary Mask
        # ========================================================
        #
        # هذا الماسك يبقى YOLO الأصلي.
        #
        # يستخدم في FR-5 / FR-6.
        #
        # لا نستخدم cad_polygon_parts_px هنا.
        #
        # ========================================================

        _bmask = np.zeros(
            (
                img_h,
                img_w,
            ),
            dtype=np.uint8,
        )

        fill_parts = [
            np.asarray(
                part,
                dtype=np.int32,
            )
            for part
            in mask_parts_px
        ]

        cv2.fillPoly(
            _bmask,
            fill_parts,
            1,
        )


        # ========================================================
        # 9. CAD statistics
        # ========================================================

        original_vertex_count = sum(
            len(part)
            for part
            in mask_parts_px
        )

        cad_vertex_count = sum(
            len(part)
            for part
            in cad_polygon_parts_px
        )


        logger.info(
            "Building CAD geometry: "
            "%d -> %d total vertices",
            original_vertex_count,
            cad_vertex_count,
        )


        # ========================================================
        # 10. Return Accumulator
        # ========================================================

        return {

            # ----------------------------------------------------
            # IDs
            # ----------------------------------------------------

            "building_id":
                str(
                    uuid.uuid4()
                ),


            # ----------------------------------------------------
            # Bounding Box
            # ----------------------------------------------------

            "bbox_x":
                bx,

            "bbox_y":
                by,

            "bbox_width":
                bw,

            "bbox_height":
                bh,


            # ====================================================
            # ORIGINAL YOLO GEOMETRY
            # ====================================================
            #
            # لا يتم تعديلها.
            #
            # ====================================================

            "mask_px":
                mask_px,

            "mask_parts_px":
                mask_parts_px,

            "mask":
                _bmask,

            "mask_geojson":
                mask_geojson,


            # ====================================================
            # CAD GEOMETRY
            # ====================================================
            #
            # هذه النسخة الجديدة النظيفة.
            #
            # لاحقاً نستخدمها في:
            #
            # DXF
            # AutoCAD
            # وربما Flutter map.
            #
            # ====================================================

            "cad_polygon_px":
                cad_polygon_px,

            "cad_polygon_parts_px":
                cad_polygon_parts_px,

            # مفيدة للـ debugging
            "original_vertex_count":
                original_vertex_count,

            "cad_vertex_count":
                cad_vertex_count,


            # ----------------------------------------------------
            # Centroid
            # ----------------------------------------------------

            "centroid_orig":
                (
                    cx,
                    cy,
                ),

            "centroid_lat":
                centroid_lat,

            "centroid_lng":
                centroid_lng,


            # ----------------------------------------------------
            # Metrics
            # ----------------------------------------------------

            "footprint_area_m2":
                footprint_area_m2,

            "shape_ratio":
                shape_ratio,

            "detection_confidence":
                conf,

            "population_estimate": 
                None,
            # ----------------------------------------------------
            # HITL
            # ----------------------------------------------------

            "needs_hitl":
                conf
                <
                HITL_THRESHOLD,


            # ----------------------------------------------------
            # FR-5 / FR-6
            # ----------------------------------------------------

            "shadow_status":
                None,

            "height_m":
                None,

            "floors":
                None,

            "height_confidence":
                None,


            # ----------------------------------------------------
            # Classification
            # ----------------------------------------------------

            "function":
                None,

            "classification_source":
                None,

            "source_osm_id":
                None,

            "match_distance_m":
                None,

            "classification_reason":
                None,


            # ----------------------------------------------------
            # Shadow candidates
            # ----------------------------------------------------

            "shadow_candidates":
                None,
        }


    except Exception as e:

        logger.exception(
            "_build_accumulator error: %s",
            e,
        )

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
    
def _mask_parts_to_geojson(
    mask_parts_px: list,
    meta: dict,
) -> dict:
    """
    يحول جميع أجزاء نفس المبنى إلى GeoJSON واحد.

    جزء واحد:
        Polygon

    أكثر من جزء:
        MultiPolygon

    مهم:
    MultiPolygon هنا ما زال يمثل Building واحد فقط.
    """

    polygon_rings = []

    for part in mask_parts_px:

        part = np.asarray(
            part,
            dtype=np.int32,
        )

        if (
            part.ndim != 2
            or part.shape[1] != 2
            or len(part) < 3
        ):
            continue

        ring = []

        for pt in part:

            lat, lng = _pixel_to_latlon(
                float(pt[0]),
                float(pt[1]),
                meta,
            )

            if (
                lat is not None
                and lng is not None
            ):
                ring.append(
                    [
                        lng,
                        lat,
                    ]
                )

        if len(ring) < 3:
            continue

        # إغلاق الحلقة
        if ring[0] != ring[-1]:
            ring.append(
                ring[0]
            )

        polygon_rings.append(
            ring
        )

    # لا توجد أجزاء صالحة
    if not polygon_rings:

        return {
            "type": "Polygon",
            "coordinates": [],
        }

    # مبنى من Polygon واحد
    if len(polygon_rings) == 1:

        return {
            "type": "Polygon",
            "coordinates": [
                polygon_rings[0]
            ],
        }

    # مبنى واحد يتكون من عدة أجزاء
    return {
        "type": "MultiPolygon",
        "coordinates": [
            [
                ring
            ]
            for ring in polygon_rings
        ],
    }