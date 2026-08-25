from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── ثوابت ──────────────────────────────────────────────────────
MIN_SUN_ELEVATION = 15.0   # أقل زاوية شمس مقبولة (درجة)
MIN_HEIGHT_M      = 1.0    # أقل ارتفاع منطقي (م)
MAX_HEIGHT_M      = 200.0  # أكبر ارتفاع منطقي (م)
FLOOR_HEIGHT_M    = 3.0    # ارتفاع الطابق الواحد (م)
N_RAYS            = 7      # عدد الشعاعات لكل مبنى
MIN_SHADOW_PX     = 1      # أقل طول ظل مقبول (بكسل)
MAX_RAY_LENGTH    = 2000   # أقصى عدد بكسلات للـ ray


# ─────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────

@dataclass
class RayResult:
    start:            Tuple[int, int]
    shadow_length_px: float
    entry_point:      Optional[Tuple[int, int]]
    exit_point:       Optional[Tuple[int, int]]


@dataclass
class BuildingHeightResult:
    building_id:       str
    shadow_status:     str           # found | not_found | ambiguous | implausible | skipped
    height_m:          Optional[float]
    shadow_length_m:   Optional[float]
    floors:            Optional[int]
    height_confidence: Optional[str]  # high | medium | low
    valid_rays:        int
    total_rays:        int
    ray_results:       List[RayResult] = field(default_factory=list)
    shadow_candidates: List[dict]      = field(default_factory=list)  # ← أضف

# ─────────────────────────────────────────────────────────────
# Core Ray Casting Functions (من النوتبوك — Cells 31-34)
# ─────────────────────────────────────────────────────────────

def get_shadow_facing_edge(
    building_mask:   np.ndarray,
    sun_azimuth_deg: float,
) -> np.ndarray:
    """
    يستخرج نقاط الحافة التي تواجه اتجاه الظل (عكس الشمس).
    building_mask: binary [H, W] — 1=مبنى
    يرجع: array (N, 2) من نقاط الحافة أو array فارغ
    """
    sun_rad   = math.radians(sun_azimuth_deg)
    shadow_dx = -math.sin(sun_rad)
    shadow_dy =  math.cos(sun_rad)

    contours, _ = cv2.findContours(
        building_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return np.array([])

    contour = max(contours, key=cv2.contourArea)
    pts     = contour.reshape(-1, 2)
    n       = len(pts)
    facing  = []

    for i in range(n):
        prev_pt  = pts[(i - 1) % n]
        next_pt  = pts[(i + 1) % n]
        tangent_x = int(next_pt[0]) - int(prev_pt[0])
        tangent_y = int(next_pt[1]) - int(prev_pt[1])

        # Normal خارجي (90° عكس عقارب الساعة)
        normal_x = -tangent_y
        normal_y =  tangent_x

        dot = normal_x * shadow_dx + normal_y * shadow_dy
        if dot > 0:
            facing.append(pts[i])

    return np.array(facing) if facing else np.array([])


def sample_edge_points(
    edge_points: np.ndarray,
    n_rays:      int = N_RAYS,
) -> np.ndarray:
    """
    يوزع n_rays نقطة بالتساوي على الحافة.
    يرجع array (n_rays, 2) أو array فارغ
    """
    if len(edge_points) == 0:
        return np.array([])
    if len(edge_points) <= n_rays:
        return edge_points

    indices = np.linspace(0, len(edge_points) - 1, n_rays, dtype=int)
    return edge_points[indices]


def cast_single_ray(
    start_x:         float,
    start_y:         float,
    shadow_mask:     np.ndarray,
    sun_azimuth_deg: float,
    max_length:      int = MAX_RAY_LENGTH,
) -> Optional[RayResult]:
    """
    يطلق ray واحد من نقطة على حافة المبنى باتجاه الظل.
    shadow_mask: binary [H, W] — 1=ظل
    يرجع RayResult أو None لو خرج الـ ray من حدود الصورة داخل ظل
    """
    h, w     = shadow_mask.shape
    sun_rad  = math.radians(sun_azimuth_deg)
    dx       = -math.sin(sun_rad)
    dy       =  math.cos(sun_rad)

    x, y             = float(start_x), float(start_y)
    entry_point      = None
    exit_point       = None
    shadow_length_px = 0

    for _ in range(max_length):
        xi, yi = int(round(x)), int(round(y))

        if not (0 <= xi < w and 0 <= yi < h):
            # خرج من حدود الصورة وهو داخل ظل → نتيجة غير موثوقة
            if entry_point is not None:
                return None
            break

        in_shadow = shadow_mask[yi, xi] > 0

        if in_shadow:
            if entry_point is None:
                entry_point = (xi, yi)
            exit_point        = (xi, yi)
            shadow_length_px += 1
        else:
            if entry_point is not None:
                break

        x += dx
        y += dy

    return RayResult(
        start            = (int(start_x), int(start_y)),
        shadow_length_px = float(shadow_length_px),
        entry_point      = entry_point,
        exit_point       = exit_point,
    )


def estimate_height_from_rays(
    start_points:      np.ndarray,
    shadow_mask:       np.ndarray,
    sun_azimuth_deg:   float,
    sun_elevation_deg: float,
    gsd:               float,
    min_shadow_px:     int = MIN_SHADOW_PX,
) -> Optional[dict]:
    """
    يجمع نتائج الـ rays ويحسب الارتفاع بالـ median.
    يرجع dict أو None لو ما فيه ظل واضح.
    """
    tan_elev      = math.tan(math.radians(sun_elevation_deg))
    ray_results   = []
    valid_lengths = []

    for pt in start_points:
        result = cast_single_ray(
            float(pt[0]), float(pt[1]),
            shadow_mask, sun_azimuth_deg
        )
        if result is None:
            continue

        ray_results.append(result)

        if result.shadow_length_px >= min_shadow_px:
            valid_lengths.append(result.shadow_length_px)


    if not valid_lengths:
        return None

    median_px       = float(np.median(valid_lengths))
    shadow_length_m = median_px * gsd
    height_m        = shadow_length_m * tan_elev

    return {
        "height_m":       round(height_m, 2),
        "shadow_length_m": round(shadow_length_m, 2),
        "valid_rays":     len(valid_lengths),
        "total_rays":     len(ray_results),
        "ray_results":    ray_results,
        "gsd":             gsd,

    }


# ─────────────────────────────────────────────────────────────
# HITL Status Determination
# ─────────────────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════
# دوال مساعدة داخلية لـ _extract_shadow_candidates
# ═══════════════════════════════════════════════════════════

def _filter_valid_lengths(ray_results: List[Any], gsd: float) -> List[float]:
    """
    يستخرج الأطوال الصالحة فقط (shadow_length_px > 0)
    ويرتبها تصاعدياً.
    """
    lengths_m = sorted([
        r.shadow_length_px * gsd
        for r in ray_results
        if r.shadow_length_px > 0
    ])
    return lengths_m


def _cluster_lengths(
    lengths_m: List[float],
    cluster_tolerance_m: float,
    min_cluster_size: int = 2,
) -> List[List[float]]:
    """
    يجمع الأطوال المتقاربة في clusters.
    يتجاهل clusters التي تحتوي على أقل من min_cluster_size عنصر
    لأن شعاعاً واحداً قد يكون ضوضاء.
    """
    if not lengths_m:
        return []

    clusters: List[List[float]] = [[lengths_m[0]]]

    for length in lengths_m[1:]:
        if length - clusters[-1][-1] > cluster_tolerance_m:
            clusters.append([length])
        else:
            clusters[-1].append(length)

    # تجاهل الضوضاء: cluster يحتاج شعاعين على الأقل
    return [c for c in clusters if len(c) >= min_cluster_size]


def _build_candidate(cluster: List[float], sun_elevation_deg: float) -> dict:
    """
    يبني dict candidate واحد من cluster.
    """
    avg_length = sum(cluster) / len(cluster)
    height_m   = avg_length * math.tan(math.radians(sun_elevation_deg))

    return {
        "shadow_length_m":    round(avg_length, 1),
        "estimated_height_m": round(height_m,   1),
        "ray_count":          len(cluster),
    }


# ═══════════════════════════════════════════════════════════
# الدالة الرئيسية: _extract_shadow_candidates
# ═══════════════════════════════════════════════════════════


def _extract_shadow_candidates(
    ray_results:       List[Any],
    gsd:               float,
    sun_elevation_deg: float,
    cluster_tolerance_m: float = 3.0,
    min_cluster_ratio:   float = 0.3,   # المجموعة الثانية لازم تكون 30% عالأقل من الأشعة الصالحة
) -> List[dict]:
    """
    يستخرج candidates حقيقيين بـ clustering بسيط.

    فرضيات:
    - الظلال المتقاربة (<cluster_tolerance_m) تأتي من نفس المصدر.
    - cluster يحتاج شعاعين على الأقل ليُعتبر موثوقاً (ليس ضوضاء).
    - cluster ثانوي يحتاج نسبة معقولة من إجمالي الأشعة ليُعتبر مصدراً حقيقياً،
      لا مجرد شعاع شاذ انضم لآخر بالصدفة.
    - نعرض أول مجموعتين فقط (قرار UX).
    """
    lengths_m = _filter_valid_lengths(ray_results, gsd)

    if len(lengths_m) < 2:
        return []

    clusters = _cluster_lengths(lengths_m, cluster_tolerance_m, min_cluster_size=2)

    # فلترة إضافية: احتفظ فقط بالـ clusters يلي حجمها معقول نسبياً
    total_valid = len(lengths_m)
    clusters = [
        c for c in clusters
        if len(c) / total_valid >= min_cluster_ratio
    ]

    # ambiguous حقيقي = مجموعتان أو أكثر موثوقتان وبحجم معقول
    if len(clusters) < 2:
        return []

    candidates = []
    for cluster in clusters[:2]:
        candidates.append(_build_candidate(cluster, sun_elevation_deg))

    return candidates

# ═══════════════════════════════════════════════════════════
# دوال مساعدة داخلية لـ determine_shadow_status
# ═══════════════════════════════════════════════════════════

def _should_check_ambiguous(valid: int, total: int) -> bool:
    """
    يحدد ما إذا كانت الحالة تستحق فحص ambiguous.

    نستخدم < (أقل من) بدلاً من <=:
    - إذا valid == total/2 بالضبط، قد يكون نصف الشعاعات صحيحة
      والنصف خطأ بسبب ضوضاء، وليس بالضرورة ظلين.
    """
    if total <= 0:
        return False
    return valid < total / 2


def _evaluate_confidence(valid: int, total: int) -> str:
    """
    يقيّم مستوى الثقة بناءً على نسبة الشعاعات الصالحة.
    """
    ratio = valid / total if total > 0 else 0
    if ratio >= 0.8:
        return "high"
    elif ratio >= 0.5:
        return "medium"
    else:
        return "low"


# ═══════════════════════════════════════════════════════════
# الدالة الرئيسية: determine_shadow_status
# ═══════════════════════════════════════════════════════════

def determine_shadow_status(
    height_result:     Optional[dict],
    sun_elevation_deg: float,
    skip_estimation:   bool,
) -> Tuple[str, Optional[str], List[dict]]:
    """
    يرجع (status, confidence, shadow_candidates).
    shadow_candidates فارغة في كل الحالات إلا ambiguous.
    """
    # ── شروط التخطي المبكرة ──
    if skip_estimation or sun_elevation_deg < MIN_SUN_ELEVATION:
        return "skipped", None, []

    if height_result is None:
        return "not_found", None, []

    # ── استخراج البيانات ──
    valid       = height_result["valid_rays"]
    total       = height_result["total_rays"]
    h           = height_result["height_m"]
    ray_results = height_result["ray_results"]
    gsd = height_result.get("gsd")
    if gsd is None:
        logger.warning("GSD missing from height_result — skipping ambiguous check")
        return "not_found", None, []
    # ── فحص ambiguous أولاً ──
    candidates = _extract_shadow_candidates(
        ray_results, gsd, sun_elevation_deg
     )   # 1. اعمل كلسترة دايماً، أول شي
    if candidates:
        return "ambiguous", "low", candidates       # 2. لقيت ظلين؟ خلص، ambiguous

    if _should_check_ambiguous(valid, total):       # 3. ما لقيت ظلين، بس فحص الفشل
        return "not_found", None, []

    # ── فحص منطقيّة الارتفاع ──
    if not (MIN_HEIGHT_M <= h <= MAX_HEIGHT_M):
        return "implausible", None, []

    # ── الحالة الطبيعية: ظل واحد موثوق ──
    confidence = _evaluate_confidence(valid, total)
    return "found", confidence, []


# ─────────────────────────────────────────────────────────────
# Main Entry Point — يُستدعى من runner.py
# ─────────────────────────────────────────────────────────────

def process_buildings_height(
    buildings:         list,
    shadow_mask:       np.ndarray,
    sun_azimuth_deg:   float,
    sun_elevation_deg: float,
    gsd:               float,
    skip_estimation:   bool = False,
    n_rays:            int  = N_RAYS,
) -> List[BuildingHeightResult]:
    """
    يشغّل Ray Casting على كل المباني ويرجع قائمة BuildingHeightResult.

    buildings: list of building dicts من Accumulator (يحتوي mask_px + building_id)
    shadow_mask: binary [H, W] — 1=ظل (من ShadowResult.binary_mask)
    """
    results = []

    # حالة skip كاملة لو الشمس منخفضة
    if skip_estimation or sun_elevation_deg < MIN_SUN_ELEVATION:
        logger.warning(
            f"Height estimation skipped — "
            f"sun_elevation={sun_elevation_deg}° | skip_flag={skip_estimation}"
        )
        for b in buildings:
            results.append(BuildingHeightResult(
                building_id       = b["building_id"],
                shadow_status     = "skipped",
                height_m          = None,
                shadow_length_m   = None,
                floors            = None,
                height_confidence = None,
                valid_rays        = 0,
                total_rays        = 0,
            ))
        return results

    img_h, img_w = shadow_mask.shape

    logger.info(f"shadow_mask shape={img_h}x{img_w} | dtype={shadow_mask.dtype} | max={shadow_mask.max()}")
    


    for b in buildings:
        bid = b["building_id"]
        try:
            building_mask = b.get("mask")
            
            if building_mask is None:
                logger.warning(f"Building {bid}: no binary mask found")
                results.append(_make_result(bid, "not_found"))
                continue

            if building_mask.sum() == 0:
                logger.warning(f"Building {bid}: empty binary mask")
                results.append(_make_result(bid, "not_found"))
                continue

            # 1. حافة المبنى المواجهة للظل
            edge_pts = get_shadow_facing_edge(building_mask, sun_azimuth_deg)
            if len(edge_pts) == 0:
                results.append(_make_result(bid, "not_found"))
                continue

            # 2. توزيع نقاط الإطلاق
            start_pts = sample_edge_points(edge_pts, n_rays=n_rays)
            if len(start_pts) == 0:
                results.append(_make_result(bid, "not_found"))
                continue

            # 3. تقدير الارتفاع
            height_result = estimate_height_from_rays(
                start_pts, shadow_mask,
                sun_azimuth_deg, sun_elevation_deg, gsd,
            )

            # 4. تحديد HITL status
            status, confidence, candidates = determine_shadow_status(
                height_result, sun_elevation_deg, skip_estimation
            )

            if status == "not_found":
                height_m = shadow_length_m = floors = None
                valid_rays = height_result["valid_rays"] if height_result else 0
                total_rays = height_result["total_rays"] if height_result else 0
                ray_results = height_result["ray_results"] if height_result else []
            else:
                height_m        = height_result["height_m"]
                shadow_length_m = height_result["shadow_length_m"]
                floors          = max(1, round(height_m / FLOOR_HEIGHT_M))
                valid_rays      = height_result["valid_rays"]
                total_rays      = height_result["total_rays"]
                ray_results     = height_result["ray_results"]


            results.append(BuildingHeightResult(
                building_id       = bid,
                shadow_status     = status,
                height_m          = height_m,
                shadow_length_m   = shadow_length_m,
                floors            = floors,
                height_confidence = confidence,
                shadow_candidates = candidates,
                valid_rays        = valid_rays,
                total_rays        = total_rays,
                ray_results       = ray_results,
            ))
        
        
            logger.debug(
                f"Building {bid}: status={status} | "
                f"height={height_m}m | floors={floors} | confidence={confidence}"
            )

        except Exception as e:
            logger.error(f"[{bid[:8]}] EXCEPTION: {e}", exc_info=True)
            results.append(_make_result(bid, "not_found"))
        
    found_count = sum(1 for r in results if r.shadow_status == "found")
    logger.info(
        f"process_buildings_height: {found_count}/{len(results)} buildings "
        f"with valid height"
    )

    return results


# ─────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────

def _polygon_to_mask(
    mask_px: np.ndarray,
    img_h:   int,
    img_w:   int,
) -> Optional[np.ndarray]:
    """يحوّل polygon بالبكسل → binary mask."""
    try:
        pts  = np.array(mask_px, dtype=np.int32)
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        return mask
    except Exception as e:
        logger.error(f"_polygon_to_mask error: {e}")
        return None


def _make_result(building_id: str, status: str) -> BuildingHeightResult:
    return BuildingHeightResult(
        building_id       = building_id,
        shadow_status     = status,
        height_m          = None,
        shadow_length_m   = None,
        floors            = None,
        height_confidence = None,
        valid_rays        = 0,
        total_rays        = 0,
    )
