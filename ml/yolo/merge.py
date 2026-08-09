import logging
from collections import defaultdict
from typing import List

import cv2
import numpy as np

from shapely.geometry import (
    Polygon,
    MultiPolygon,
    GeometryCollection,
)

from shapely.ops import unary_union


logger = logging.getLogger(__name__)


MERGE_THRESHOLD = 0.15
TOUCH_DILATE_PX = 3


def merge_detections(
    detections: List[dict],
    img_shape: tuple,
    iou_threshold: float = MERGE_THRESHOLD,
    touch_dilate_px: int = TOUCH_DILATE_PX,
) -> List[dict]:
    """
    يطابق merge_overlapping_masks الموجودة في الـ Notebook.

    كل مجموعة detections تخص نفس المبنى تتحول إلى Building واحد فقط.

    إذا نتيجة الدمج كانت MultiPolygon:
    - لا ننشئ أكثر من Building
    - لا نحذف أي جزء
    - نحفظ جميع الأجزاء داخل mask_parts_px

    الدمج يحصل عندما:
    1. intersection / smaller_area > 0.15
    2. أو عند التقارب/التلامس حسب buffer=3
    """

    # فقط للحفاظ على نفس interface القديم
    del img_shape

    valid_items = []

    # ==========================================================
    # 1. تحويل detections إلى Shapely polygons
    # ==========================================================
    for detection in detections:

        try:
            pts = np.asarray(
                detection["mask_px"],
                dtype=np.float64,
            )

            if (
                pts.ndim != 2
                or pts.shape[1] != 2
                or pts.shape[0] < 3
            ):
                continue

            polygon = Polygon(pts)

            # إصلاح polygon غير صالح إن أمكن
            if not polygon.is_valid:
                polygon = polygon.buffer(0)

            if (
                polygon.is_valid
                and not polygon.is_empty
                and polygon.area > 0
            ):
                valid_items.append(
                    {
                        "polygon": polygon,
                        "detection": detection,
                    }
                )

        except Exception as exc:
            logger.warning(
                "Skipping invalid YOLO polygon: %s",
                exc,
            )

    n = len(valid_items)

    if n == 0:
        return []

    polygons = [
        item["polygon"]
        for item in valid_items
    ]

    # ==========================================================
    # 2. نفس touch_buffer الموجود في Notebook
    # ==========================================================
    buffered_polygons = [
        polygon.buffer(touch_dilate_px)
        for polygon in polygons
    ]

    # ==========================================================
    # 3. Union-Find
    # ==========================================================
    parent = list(range(n))

    def find(index: int) -> int:

        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]

        return index

    def union(index_a: int, index_b: int) -> None:

        root_a = find(index_a)
        root_b = find(index_b)

        if root_a != root_b:
            parent[root_b] = root_a

    # ==========================================================
    # 4. تحديد detections التي تخص نفس المبنى
    # ==========================================================
    for i in range(n):

        for j in range(i + 1, n):

            should_merge = False

            # ----------------------------------------------
            # حالة وجود overlap فعلي
            # ----------------------------------------------
            if polygons[i].intersects(polygons[j]):

                intersection_area = (
                    polygons[i]
                    .intersection(polygons[j])
                    .area
                )

                smaller_area = min(
                    polygons[i].area,
                    polygons[j].area,
                )

                if (
                    smaller_area > 0
                    and
                    intersection_area / smaller_area
                    > iou_threshold
                ):
                    should_merge = True

            # ----------------------------------------------
            # حالة التلامس / القرب
            # ----------------------------------------------
            if (
                not should_merge
                and buffered_polygons[i].intersects(
                    buffered_polygons[j]
                )
            ):
                should_merge = True

            if should_merge:
                union(i, j)

    # ==========================================================
    # 5. تجميع detections التابعة لنفس المبنى
    # ==========================================================
    groups = defaultdict(list)

    for index in range(n):
        groups[find(index)].append(index)

    merged_detections = []

    multipart_groups = 0
    extra_parts_preserved = 0

    # ==========================================================
    # 6. كل Group = Building واحد
    # ==========================================================
    for group_indices in groups.values():

        group_polygons = [
            polygons[index]
            for index in group_indices
        ]

        # ----------------------------------------------
        # Union حقيقي لكل detections التابعة للمبنى
        # ----------------------------------------------
        if len(group_polygons) == 1:

            merged_geometry = group_polygons[0]

        else:

            merged_geometry = unary_union(
                group_polygons
            )

        # ----------------------------------------------
        # أعلى confidence للمبنى
        # ----------------------------------------------
        best_confidence = max(
            float(
                valid_items[index]
                ["detection"]
                ["conf"]
            )
            for index in group_indices
        )

        # ----------------------------------------------
        # استخراج كل أجزاء Geometry
        # Polygon أو MultiPolygon
        # ----------------------------------------------
        polygon_parts = _get_polygon_parts(
            merged_geometry
        )

        if not polygon_parts:
            continue

        # ==================================================
        # نحفظ جميع أجزاء نفس المبنى
        # ولا نحذف أي جزء
        # ==================================================
        parts_px = []

        for polygon in polygon_parts:

            pts = np.asarray(
                polygon.exterior.coords,
                dtype=np.int32,
            )

            if (
                pts.ndim != 2
                or pts.shape[1] != 2
                or pts.shape[0] < 4
            ):
                continue

            parts_px.append(pts)

        if not parts_px:
            continue

        # ----------------------------------------------
        # فقط للمراقبة بالـ logs
        # ----------------------------------------------
        if len(parts_px) > 1:

            multipart_groups += 1

            extra_parts_preserved += (
                len(parts_px) - 1
            )

        # ==================================================
        # Bounding Box واحد لكامل المبنى
        # ==================================================
        all_points = np.vstack(
            parts_px
        ).astype(np.int32)

        x, y, width, height = cv2.boundingRect(
            all_points.reshape(-1, 1, 2)
        )

        # ==================================================
        # largest_part فقط للتوافق مع الكود القديم
        #
        # مهم:
        # لا يمثل كامل المبنى إذا كان MultiPolygon.
        # representation الكامل موجود في mask_parts_px.
        # ==================================================
        largest_part = max(
            parts_px,
            key=lambda pts: abs(
                cv2.contourArea(
                    pts.reshape(-1, 1, 2)
                )
            ),
        )

        # ==================================================
        # Detection واحد فقط لكل Building
        # ==================================================
        merged_detections.append(
            {
                # للتوافق مع الأكواد القديمة
                "mask_px": largest_part,

                # الماسك الكامل الحقيقي للمبنى
                "mask_parts_px": parts_px,

                # bbox واحد للمبنى كاملًا
                "bbox": [
                    int(x),
                    int(y),
                    int(width),
                    int(height),
                ],

                "conf": round(
                    best_confidence,
                    3,
                ),

                # كم detection خام دخل بهذا المبنى
                "n_merged": len(
                    group_indices
                ),

                # للمراقبة/debugging
                "n_parts": len(
                    parts_px
                ),
            }
        )

    # ==========================================================
    # 7. Log
    # ==========================================================
    logger.info(
        "merge_detections: %d detections -> %d groups/buildings "
        "(multipart_groups=%d, extra_parts_preserved=%d, "
        "threshold=%.2f, touch_buffer=%d)",
        len(detections),
        len(merged_detections),
        multipart_groups,
        extra_parts_preserved,
        iou_threshold,
        touch_dilate_px,
    )

    return merged_detections


def _get_polygon_parts(
    geometry,
) -> list:
    """
    يحوّل Shapely geometry إلى list من Polygons.

    Polygon:
        [polygon]

    MultiPolygon:
        [polygon1, polygon2, ...]

    GeometryCollection:
        نأخذ فقط الـ Polygon objects.
    """

    if (
        geometry is None
        or geometry.is_empty
    ):
        return []

    if isinstance(
        geometry,
        Polygon,
    ):
        return [geometry]

    if isinstance(
        geometry,
        MultiPolygon,
    ):
        return list(
            geometry.geoms
        )

    if isinstance(
        geometry,
        GeometryCollection,
    ):
        return [
            item
            for item in geometry.geoms
            if isinstance(
                item,
                Polygon,
            )
        ]

    return []