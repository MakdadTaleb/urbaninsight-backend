import logging
from typing import Dict

import cv2
import numpy as np


logger = logging.getLogger(__name__)


# ================================================================
# Configuration
# ================================================================


RECTANGLE_IOU_THRESHOLD = 0.88

TARGET_IOU = 0.95
MAX_AREA_ERROR = 0.07

PRUNING_TARGET_IOU = 0.93
PRUNING_MAX_AREA_ERROR = 0.07

MIN_CAD_VERTICES = 4

MIN_EDGE_PX = 4.0

COLLINEAR_TOLERANCE_DEG = 15.0


# ================================================================
# Main
# ================================================================

def regularize_building_polygon(
    mask_px: np.ndarray,
    rectangle_iou: float = RECTANGLE_IOU_THRESHOLD,
    target_iou: float = TARGET_IOU,
    max_area_error: float = MAX_AREA_ERROR,
    pruning_target_iou: float = PRUNING_TARGET_IOU,
    pruning_max_area_error: float = PRUNING_MAX_AREA_ERROR,
    min_vertices: int = MIN_CAD_VERTICES,
    min_edge_px: float = MIN_EDGE_PX,
    collinear_tolerance_deg: float = COLLINEAR_TOLERANCE_DEG,
) -> Dict:
    """
    YOLO polygon -> CAD-friendly polygon.

    المراحل:
    1. Rasterize original polygon.
    2. Smooth small jagged noise.
    3. Rectangle test.
    4. Adaptive Douglas-Peucker.
    5. Remove near-collinear points.
    6. Remove tiny edges.
    7. Greedy vertex pruning.
    8. Return simplified CAD geometry.

    mask_px الأصلي لا يتغير.
    """

    original = np.asarray(
        mask_px,
        dtype=np.int32,
    )

    # ============================================================
    # Validation
    # ============================================================

    if (
        original.ndim != 2
        or original.shape[1] != 2
        or len(original) < 3
    ):
        return {
            "points": original,
            "mode": "invalid",
            "original_points": len(original),
            "final_points": len(original),
            "iou": 1.0,
            "area_error": 0.0,
            "dp_points": len(original),
        }

    original_points_count = len(original)

    contour = original.reshape(
        -1,
        1,
        2,
    )

    # ============================================================
    # Local canvas
    # ============================================================

    x, y, w, h = cv2.boundingRect(
        contour
    )

    pad = 10

    offset_x = x - pad
    offset_y = y - pad

    canvas_w = w + 2 * pad
    canvas_h = h + 2 * pad

    shifted = original.copy()

    shifted[:, 0] -= offset_x
    shifted[:, 1] -= offset_y

    # ============================================================
    # Original mask
    # ============================================================

    original_mask = np.zeros(
        (
            canvas_h,
            canvas_w,
        ),
        dtype=np.uint8,
    )

    cv2.fillPoly(
        original_mask,
        [
            shifted.reshape(
                -1,
                1,
                2,
            )
        ],
        1,
    )

    # ============================================================
    # Smooth tiny YOLO irregularities
    # ============================================================

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3),
    )

    # يغلق التجاويف الصغيرة
    cleaned_mask = cv2.morphologyEx(
        original_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    )

    # يزيل النتوءات الصغيرة
    cleaned_mask = cv2.morphologyEx(
        cleaned_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    # ============================================================
    # Extract cleaned contour
    # ============================================================

    contours, _ = cv2.findContours(
        cleaned_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return {
            "points": original,
            "mode": "original",
            "original_points": original_points_count,
            "final_points": original_points_count,
            "iou": 1.0,
            "area_error": 0.0,
            "dp_points": original_points_count,
        }

    clean_contour = max(
        contours,
        key=cv2.contourArea,
    )

    if len(clean_contour) < 3:
        return {
            "points": original,
            "mode": "original",
            "original_points": original_points_count,
            "final_points": original_points_count,
            "iou": 1.0,
            "area_error": 0.0,
            "dp_points": original_points_count,
        }

    reference_area = float(
        np.count_nonzero(
            cleaned_mask
        )
    )

    # ============================================================
    # STEP 1 — Rectangle test
    # ============================================================

    rect = cv2.minAreaRect(
        clean_contour
    )

    box = cv2.boxPoints(
        rect
    )

    box = np.round(
        box
    ).astype(
        np.int32
    )

    rectangle_mask = np.zeros_like(
        cleaned_mask
    )

    cv2.fillPoly(
        rectangle_mask,
        [
            box.reshape(
                -1,
                1,
                2,
            )
        ],
        1,
    )

    rect_iou_value = _mask_iou(
        cleaned_mask,
        rectangle_mask,
    )

    rectangle_area = float(
        np.count_nonzero(
            rectangle_mask
        )
    )

    rectangle_area_error = (
        abs(
            rectangle_area
            - reference_area
        )
        /
        max(
            reference_area,
            1.0,
        )
    )

    # ============================================================
    # Rectangle accepted
    # ============================================================

    if (
        rect_iou_value >= rectangle_iou
        and rectangle_area_error <= 0.10
    ):

        box_global = box.copy()

        box_global[:, 0] += offset_x
        box_global[:, 1] += offset_y

        final_iou = _polygon_iou_against_mask(
            box,
            original_mask,
        )

        final_area_error = (
            _polygon_area_error_against_mask(
                box,
                original_mask,
            )
        )

        return {
            "points": box_global.astype(
                np.int32
            ),

            "mode": "rectangle",

            "original_points":
                original_points_count,

            "dp_points":
                4,

            "final_points":
                4,

            "iou":
                round(
                    final_iou,
                    4,
                ),

            "area_error":
                round(
                    final_area_error,
                    4,
                ),
        }

    # ============================================================
    # STEP 2 — Adaptive Douglas-Peucker
    # ============================================================

    perimeter = cv2.arcLength(
        clean_contour,
        True,
    )

    epsilon_ratios = [
        0.001,
        0.0015,
        0.002,
        0.003,
        0.004,
        0.005,
        0.0075,
        0.010,
        0.0125,
        0.015,
        0.020,
        0.025,
        0.030,
        0.035,
        0.040,
    ]

    best_polygon = clean_contour[
        :,
        0,
        :
    ].copy()

    best_iou = _polygon_iou_against_mask(
        best_polygon,
        cleaned_mask,
    )

    best_area_error = (
        _polygon_area_error_against_mask(
            best_polygon,
            cleaned_mask,
        )
    )

    # ============================================================
    # Find smallest acceptable Douglas-Peucker polygon
    # ============================================================

    for ratio in epsilon_ratios:

        epsilon = (
            perimeter
            * ratio
        )

        approx = cv2.approxPolyDP(
            clean_contour,
            epsilon,
            True,
        )

        if len(approx) < 3:
            continue

        candidate = approx[
            :,
            0,
            :
        ].copy()

        # --------------------------------------------------------
        # Remove near-collinear vertices
        # --------------------------------------------------------

        candidate = (
            _remove_near_collinear_points(
                candidate,
                tolerance_deg=(
                    collinear_tolerance_deg
                ),
            )
        )

        # --------------------------------------------------------
        # Remove very short edges
        # --------------------------------------------------------

        candidate = (
            _remove_short_edges(
                candidate,
                min_edge_px=min_edge_px,
            )
        )

        if len(candidate) < 3:
            continue

        candidate_iou = (
            _polygon_iou_against_mask(
                candidate,
                cleaned_mask,
            )
        )

        candidate_area_error = (
            _polygon_area_error_against_mask(
                candidate,
                cleaned_mask,
            )
        )

        if (
            candidate_iou >= target_iou
            and
            candidate_area_error
            <= max_area_error
        ):

            # نفضل دائماً أقل عدد نقاط
            if (
                len(candidate)
                < len(best_polygon)
            ):
                best_polygon = (
                    candidate.copy()
                )

                best_iou = (
                    candidate_iou
                )

                best_area_error = (
                    candidate_area_error
                )

            # إذا نفس عدد النقاط
            # نختار الأعلى IoU
            elif (
                len(candidate)
                == len(best_polygon)
                and
                candidate_iou > best_iou
            ):
                best_polygon = (
                    candidate.copy()
                )

                best_iou = (
                    candidate_iou
                )

                best_area_error = (
                    candidate_area_error
                )

    # عدد النقاط بعد Douglas فقط
    dp_points_count = len(
        best_polygon
    )

    # ============================================================
    # STEP 3 — Aggressive Greedy Vertex Pruning
    # ============================================================
    #
    # نجرب حذف نقطة واحدة كل مرة.
    #
    # إذا الشكل لا يزال يحقق:
    #
    #   IoU >= pruning_target_iou
    #   Area error <= pruning_max_area_error
    #
    # نستمر بالحذف.
    #
    # ============================================================

    best_polygon = (
        _aggressive_vertex_pruning(
            best_polygon,
            cleaned_mask,
            target_iou=(
                pruning_target_iou
            ),
            max_area_error=(
                pruning_max_area_error
            ),
            min_vertices=(
                min_vertices
            ),
        )
    )

    # ============================================================
    # Mode
    # ============================================================

    if len(best_polygon) < dp_points_count:

        mode = "adaptive_pruned"

    else:

        mode = "adaptive"

    # ============================================================
    # Convert local -> global coordinates
    # ============================================================

    best_polygon_global = (
        best_polygon.copy()
    )

    best_polygon_global[
        :,
        0
    ] += offset_x

    best_polygon_global[
        :,
        1
    ] += offset_y

    # ============================================================
    # Final quality vs ORIGINAL YOLO mask
    # ============================================================

    final_original_iou = (
        _polygon_iou_against_mask(
            best_polygon,
            original_mask,
        )
    )

    final_original_area_error = (
        _polygon_area_error_against_mask(
            best_polygon,
            original_mask,
        )
    )

    logger.debug(
        "Polygon regularization: "
        "%d -> DP %d -> final %d | "
        "mode=%s | IoU=%.4f | area_error=%.4f",
        original_points_count,
        dp_points_count,
        len(best_polygon_global),
        mode,
        final_original_iou,
        final_original_area_error,
    )

    return {
        "points":
            best_polygon_global.astype(
                np.int32
            ),

        "mode":
            mode,

        "original_points":
            original_points_count,

        "dp_points":
            dp_points_count,

        "final_points":
            len(
                best_polygon_global
            ),

        "iou":
            round(
                final_original_iou,
                4,
            ),

        "area_error":
            round(
                final_original_area_error,
                4,
            ),
    }


# ================================================================
# Mask IoU
# ================================================================

def _mask_iou(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> float:

    intersection = np.logical_and(
        mask_a > 0,
        mask_b > 0,
    ).sum()

    union = np.logical_or(
        mask_a > 0,
        mask_b > 0,
    ).sum()

    if union == 0:
        return 0.0

    return float(
        intersection
        /
        union
    )


# ================================================================
# Polygon IoU
# ================================================================

def _polygon_iou_against_mask(
    polygon: np.ndarray,
    reference_mask: np.ndarray,
) -> float:

    polygon = np.asarray(
        polygon,
        dtype=np.int32,
    )

    if len(polygon) < 3:
        return 0.0

    candidate_mask = np.zeros_like(
        reference_mask
    )

    cv2.fillPoly(
        candidate_mask,
        [
            polygon.reshape(
                -1,
                1,
                2,
            )
        ],
        1,
    )

    return _mask_iou(
        reference_mask,
        candidate_mask,
    )


# ================================================================
# Area error
# ================================================================

def _polygon_area_error_against_mask(
    polygon: np.ndarray,
    reference_mask: np.ndarray,
) -> float:

    polygon = np.asarray(
        polygon,
        dtype=np.int32,
    )

    if len(polygon) < 3:
        return 1.0

    candidate_mask = np.zeros_like(
        reference_mask
    )

    cv2.fillPoly(
        candidate_mask,
        [
            polygon.reshape(
                -1,
                1,
                2,
            )
        ],
        1,
    )

    reference_area = float(
        np.count_nonzero(
            reference_mask
        )
    )

    candidate_area = float(
        np.count_nonzero(
            candidate_mask
        )
    )

    return (
        abs(
            candidate_area
            - reference_area
        )
        /
        max(
            reference_area,
            1.0,
        )
    )


# ================================================================
# Remove near-collinear points
# ================================================================

def _remove_near_collinear_points(
    points: np.ndarray,
    tolerance_deg: float = 10.0,
) -> np.ndarray:

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if len(points) <= 3:

        return points.astype(
            np.int32
        )

    result = []

    n = len(points)

    for i in range(n):

        previous_point = points[
            (i - 1) % n
        ]

        current_point = points[
            i
        ]

        next_point = points[
            (i + 1) % n
        ]

        vector_1 = (
            previous_point
            - current_point
        )

        vector_2 = (
            next_point
            - current_point
        )

        norm_1 = np.linalg.norm(
            vector_1
        )

        norm_2 = np.linalg.norm(
            vector_2
        )

        if (
            norm_1 == 0
            or norm_2 == 0
        ):
            continue

        cosine = np.dot(
            vector_1,
            vector_2,
        ) / (
            norm_1
            *
            norm_2
        )

        cosine = np.clip(
            cosine,
            -1.0,
            1.0,
        )

        angle = np.degrees(
            np.arccos(
                cosine
            )
        )

        # 180° تقريباً يعني
        # أن النقطة على خط مستقيم
        if (
            abs(
                180.0
                - angle
            )
            <= tolerance_deg
        ):
            continue

        result.append(
            current_point
        )

    if len(result) < 3:

        return points.astype(
            np.int32
        )

    return np.asarray(
        result,
        dtype=np.int32,
    )


# ================================================================
# Remove short edges
# ================================================================

def _remove_short_edges(
    points: np.ndarray,
    min_edge_px: float = 3.0,
) -> np.ndarray:

    points = np.asarray(
        points,
        dtype=np.float64,
    )

    if len(points) <= 3:

        return points.astype(
            np.int32
        )

    changed = True

    while (
        changed
        and len(points) > 3
    ):

        changed = False

        new_points = []

        n = len(points)

        for i in range(n):

            previous_point = points[
                (i - 1) % n
            ]

            current_point = points[
                i
            ]

            distance = np.linalg.norm(
                current_point
                - previous_point
            )

            if (
                distance < min_edge_px
                and len(points) - 1 >= 3
            ):
                changed = True
                continue

            new_points.append(
                current_point
            )

        if len(new_points) < 3:
            break

        points = np.asarray(
            new_points,
            dtype=np.float64,
        )

    return points.astype(
        np.int32
    )


# ================================================================
# Aggressive Greedy Vertex Pruning
# ================================================================

def _aggressive_vertex_pruning(
    points: np.ndarray,
    reference_mask: np.ndarray,
    target_iou: float = 0.95,
    max_area_error: float = 0.06,
    min_vertices: int = 4,
) -> np.ndarray:
    """
    يحاول حذف أكبر عدد نقاط ممكن بدون تجاوز حدود الجودة.

    بكل دورة:
    1. نجرب حذف كل vertex.
    2. نحسب IoU.
    3. نحسب Area Error.
    4. نختار أفضل vertex للحذف.
    5. نكرر حتى لا يعود هناك حذف مقبول.
    """

    current = np.asarray(
        points,
        dtype=np.int32,
    ).copy()

    if len(current) <= min_vertices:
        return current

    while len(current) > min_vertices:

        best_candidate = None

        best_iou = -1.0

        best_area_error = float(
            "inf"
        )

        n = len(current)

        # --------------------------------------------------------
        # Try deleting every vertex once
        # --------------------------------------------------------

        for i in range(n):

            candidate = np.delete(
                current,
                i,
                axis=0,
            )

            if len(candidate) < min_vertices:
                continue

            candidate_iou = (
                _polygon_iou_against_mask(
                    candidate,
                    reference_mask,
                )
            )

            candidate_area_error = (
                _polygon_area_error_against_mask(
                    candidate,
                    reference_mask,
                )
            )

            # ----------------------------------------------------
            # Candidate must satisfy quality thresholds
            # ----------------------------------------------------

            if (
                candidate_iou
                < target_iou
            ):
                continue

            if (
                candidate_area_error
                > max_area_error
            ):
                continue

            # ----------------------------------------------------
            # Prefer highest IoU.
            #
            # If equal:
            # prefer smaller area error.
            # ----------------------------------------------------

            if (
                candidate_iou
                > best_iou
            ):

                best_candidate = (
                    candidate
                )

                best_iou = (
                    candidate_iou
                )

                best_area_error = (
                    candidate_area_error
                )

            elif (
                abs(
                    candidate_iou
                    - best_iou
                )
                < 1e-9
                and
                candidate_area_error
                < best_area_error
            ):

                best_candidate = (
                    candidate
                )

                best_area_error = (
                    candidate_area_error
                )

        # --------------------------------------------------------
        # Nothing else can be safely removed
        # --------------------------------------------------------

        if best_candidate is None:
            break

        current = (
            best_candidate
        )

    return current.astype(
        np.int32
    )