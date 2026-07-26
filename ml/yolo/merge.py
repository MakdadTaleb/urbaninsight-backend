import logging
import numpy as np
import cv2
from collections import defaultdict
from typing import List

logger = logging.getLogger(__name__)

MERGE_THRESHOLD = 0.05
TOUCH_DILATE_PX = 3   # جديد: بكسلات النفخ لمسك حالة "متلامسين بالضبط عند حد tile"


def merge_detections(
    detections: List[dict],
    img_shape:  tuple,
    iou_threshold: float = MERGE_THRESHOLD,
    touch_dilate_px: int = TOUCH_DILATE_PX,
) -> List[dict]:
    """
    يدمج الـ masks المتداخلة بدل حذفها.
    يستخدم Union-Find لتجميع المتداخلات.

    detections : list of {'mask_px': np.array, 'bbox': [...], 'conf': float}
    img_shape  : (height, width)

    touch_dilate_px (جديد): إحداثيات الـ tiling المتراكبة (overlap) ممكن
    تقسم نفس البناية لقطعتين ملتصقتين بالضبط عند حد الـ tile، بصفر تراكب
    مساحي بينهم (IoU=0) — عتبة IoU وحدها ما بتمسك هيدي الحالة. بننفخ كل
    mask بمقدار صغير قبل فحص التقاطع لمسك التلامس، بدون التأثير على
    عتبة IoU الأصلية للحالات المتراكبة فعلياً.
    """
    n = len(detections)
    if n == 0:
        return []

    h, w = img_shape

    # حوّل كل polygon → binary mask مرة واحدة
    masks = []
    for det in detections:
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [np.array(det["mask_px"], dtype=np.int32)], 1)
        masks.append(m)

    # نسخة منفوخة قليلاً من كل mask — لمسك حالة "متلامسين بالضبط" فقط
    kernel = np.ones((touch_dilate_px * 2 + 1, touch_dilate_px * 2 + 1), np.uint8)
    dilated_masks = [cv2.dilate(m, kernel) for m in masks]

    # Union-Find
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    # أي maskان يتداخلان أو يتلامسان (بعد النفخ) → ادمجهما
    for i in range(n):
        for j in range(i + 1, n):
            iou = _compute_iou(masks[i], masks[j])
            touching = bool(np.logical_and(dilated_masks[i], dilated_masks[j]).any())
            if iou > iou_threshold or touching:
                union(i, j)

    # اجمع كل masks في نفس المجموعة
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    merged = []
    for group_indices in groups.values():
        combined_mask = np.zeros((h, w), dtype=np.uint8)
        best_conf = 0.0

        for idx in group_indices:
            combined_mask = cv2.bitwise_or(combined_mask, masks[idx])
            best_conf = max(best_conf, detections[idx]["conf"])

        # استخرج الـ contour من الـ merged mask
        contours, _ = cv2.findContours(
            combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        merged.append({
            "mask_px":  contour.reshape(-1, 2),
            "bbox":     list(cv2.boundingRect(contour)),  # x, y, w, h
            "conf":     round(best_conf, 3),
            "n_merged": len(group_indices),
        })

    logger.info(
        f"merge_detections: {n} detections → {len(merged)} buildings "
        f"(threshold={iou_threshold}, touch_dilate_px={touch_dilate_px})"
    )
    return merged


# ── Private ──────────────────────────────────────────────────────

def _compute_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    intersection = np.logical_and(m1, m2).sum()
    union        = np.logical_or(m1, m2).sum()
    return intersection / (union + 1e-8)