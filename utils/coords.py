import io
import math
import xml.etree.ElementTree as ET
from typing import Optional
from datetime import datetime

import rasterio
from rasterio.crs import CRS

# ============================================================
# FR-5 — Coordinate conversion helpers
# (حسب Coordinate Normalization Pattern في الـ Spec)
# ============================================================

def yolo_bbox_to_orig(bbox_640: tuple, orig_w: int, orig_h: int) -> tuple:
    """
    يحوّل bbox من YOLO space (640×640) لـ pixel space الصورة الأصلية.
    bbox_640: (x, y, w, h) بالبكسل في space الـ 640
    """
    scale_x = orig_w / 640
    scale_y = orig_h / 640
    x, y, w, h = bbox_640
    return (x * scale_x, y * scale_y, w * scale_x, h * scale_y)


def unet_shadow_to_orig(
    rel_x: float, rel_y: float,
    bbox_x: float, bbox_y: float,
    bbox_w: float, bbox_h: float
) -> tuple:
    """
    يحوّل إحداثيات ظل U-Net (نسب مئوية على الـ crop)
    لـ pixel space الصورة الأصلية.
    """
    px = bbox_x + rel_x * bbox_w
    py = bbox_y + rel_y * bbox_h
    return (px, py)


def pixel_to_latlon(px: float, py: float, transform) -> tuple:
    """
    يحوّل بكسل لـ (lat, lng) باستخدام rasterio affine transform.
    """
    import rasterio.transform as rt
    lon, lat = rt.xy(transform, py, px)
    return float(lat), float(lon)


def compute_footprint_area_m2(mask_pixels: int, gsd: float) -> float:
    """
    يحسب مساحة بصمة المبنى بالمتر المربع.
    mask_pixels: عدد البكسل في الـ mask
    gsd: Ground Sample Distance بالمتر/بكسل
    """
    return mask_pixels * (gsd ** 2)