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

    يتم الدمج عندما:
    1. مساحة التقاطع / مساحة الـ polygon الأصغر أكبر من 0.15
    2. أو عندما يتلامس الـ polygonان بعد buffer مقداره 3 pixels

    أبقينا أسماء arguments نفسها حتى لا يتغير الاستدعاء في runner.py.
    """

    # موجود للحفاظ على نفس واجهة الدالة
    # Shapely لا يحتاج حجم الصورة
    del img_shape

    valid_items = []

    # ─────────────────────────────────────────────────────
    # تحويل detections إلى Shapely polygons
    # ─────────────────────────────────────────────────────
    for detection in detections:

        try:
            pts = np.asarray(
                detection["mask_px"],
                dtype=np.float64,
            )

            if pts.ndim != 2 or pts.shape[0] < 3:
                continue

            polygon = Polygon(pts)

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

    # نفس touch_buffer=3 في الـ Notebook
    buffered_polygons = [
        polygon.buffer(touch_dilate_px)
        for polygon in polygons
    ]

    # ─────────────────────────────────────────────────────
    # Union-Find
    # ─────────────────────────────────────────────────────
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

    # ─────────────────────────────────────────────────────
    # تحديد الـ polygons التي يجب دمجها
    # ─────────────────────────────────────────────────────
    for i in range(n):

        for j in range(i + 1, n):

            should_merge = False

            # تداخل فعلي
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

            # تلامس أو قرب بمقدار 3 pixels
            if (
                not should_merge
                and buffered_polygons[i].intersects(
                    buffered_polygons[j]
                )
            ):
                should_merge = True

            if should_merge:
                union(i, j)

    # ─────────────────────────────────────────────────────
    # تجميع الـ polygons
    # ─────────────────────────────────────────────────────
    groups = defaultdict(list)

    for index in range(n):
        groups[find(index)].append(index)

    merged_detections = []
    multipart_groups = 0
    discarded_parts = 0

    for group_indices in groups.values():

        group_polygons = [
            polygons[index]
            for index in group_indices
        ]

        if len(group_polygons) == 1:
            merged_geometry = group_polygons[0]
        else:
            merged_geometry = unary_union(
                group_polygons
            )

        best_confidence = max(
            float(
                valid_items[index]
                ["detection"]
                ["conf"]
            )
            for index in group_indices
        )

        polygon_parts = _get_polygon_parts(
            merged_geometry
        )

        if not polygon_parts:
            continue

        # مهم جداً للتطابق مع الـ Notebook:
        # الـ Notebook يعدّ كل Union-Find group كمبنى واحد حتى لو
        # أعاد unary_union كائن MultiPolygon. الكود السابق كان يفك
        # الـ MultiPolygon إلى عدة مبانٍ، لذلك ظهر 26 بدل 24.
        # بما أن باقي النظام يتوقع GeoJSON Polygon وليس MultiPolygon،
        # نحتفظ بأكبر shell من المجموعة ونرجع detection واحد فقط.
        polygon = max(polygon_parts, key=lambda item: item.area)

        if len(polygon_parts) > 1:
            multipart_groups += 1
            discarded_parts += len(polygon_parts) - 1

        pts = np.asarray(
            polygon.exterior.coords,
            dtype=np.int32,
        )

        if pts.ndim != 2 or pts.shape[0] < 4:
            continue

        contour = pts.reshape(-1, 1, 2)

        x, y, width, height = cv2.boundingRect(
            contour
        )

        merged_detections.append(
            {
                "mask_px": pts,

                # runner.py يتوقع:
                # x, y, width, height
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

                "n_merged": len(
                    group_indices
                ),
            }
        )

    logger.info(
        "merge_detections: %d detections -> %d groups/buildings "
        "(multipart_groups=%d, discarded_parts=%d, "
        "threshold=%.2f, touch_buffer=%d)",
        len(detections),
        len(merged_detections),
        multipart_groups,
        discarded_parts,
        iou_threshold,
        touch_dilate_px,
    )

    return merged_detections


def _get_polygon_parts(geometry) -> list:

    if geometry is None or geometry.is_empty:
        return []

    if isinstance(geometry, Polygon):
        return [geometry]

    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)

    if isinstance(geometry, GeometryCollection):
        return [
            item
            for item in geometry.geoms
            if isinstance(item, Polygon)
        ]

    return []