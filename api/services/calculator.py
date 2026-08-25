"""
UrbanInsight — FR-8 Density Metrics Calculator
مسؤولية واحدة: حساب مؤشرات الكثافة العمرانية فقط.
لا يعرف شيئاً عن DB أو Storage أو HTTP.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ── ثوابت ──────────────────────────────────────────────────
M2_PER_PERSON   = 25.0   # مساحة لكل شخص بالمتر المربع
DEFAULT_FLOORS  = 1      # افتراضي لو floors=None


# ─────────────────────────────────────────────────────────────
# Data Class
# ─────────────────────────────────────────────────────────────

@dataclass
class DensityMetrics:
    total_buildings:       int
    avg_height_m:          Optional[float]
    avg_floors:            Optional[float]
    total_floor_area_m2:   float
    far:                   Optional[float]   # Floor Area Ratio
    population_estimate:   int
    function_distribution: Dict[str, int]    # يُكتمل بعد FR-6


# ─────────────────────────────────────────────────────────────
# Core Calculations — كل دالة مسؤولية واحدة
# ─────────────────────────────────────────────────────────────

def compute_total_floor_area(buildings: List[dict]) -> float:
    """
    Σ (footprint_area_m2 × floors) لكل مبنى.
    لو floors=None → يستخدم DEFAULT_FLOORS.
    """
    total = 0.0
    for b in buildings:
        footprint = b.get("footprint_area_m2") or 0.0
        floors    = b.get("floors") or DEFAULT_FLOORS
        total    += footprint * floors
    return round(total, 2)


def compute_far(
    total_floor_area_m2: float,
    built_area_m2:       Optional[float],
) -> Optional[float]:
    """
    FAR = total_floor_area / built_area.
    يرجع None لو built_area غير متوفر أو صفر.
    """
    if not built_area_m2 or built_area_m2 <= 0:
        return None
    return round(total_floor_area_m2 / built_area_m2, 3)


def compute_population_estimate(total_floor_area_m2: float) -> int:
    """population = total_floor_area / M2_PER_PERSON"""
    if total_floor_area_m2 <= 0:
        return 0
    return max(0, int(total_floor_area_m2 / M2_PER_PERSON))


def compute_avg_height(buildings: List[dict]) -> Optional[float]:
    """متوسط الارتفاع للمباني اللي عندها height_m فقط."""
    heights = [
        b["height_m"]
        for b in buildings
        if b.get("height_m") is not None
    ]
    if not heights:
        return None
    return round(sum(heights) / len(heights), 2)


def compute_avg_floors(buildings: List[dict]) -> Optional[float]:
    """متوسط الطوابق للمباني اللي عندها floors فقط."""
    floors = [
        b["floors"]
        for b in buildings
        if b.get("floors") is not None
    ]
    if not floors:
        return None
    return round(sum(floors) / len(floors), 2)


def compute_function_distribution(buildings: List[dict]) -> Dict[str, int]:
    """
    توزيع الوظائف — يُكتمل بعد FR-6.
    الآن يرجع dict فارغ أو نتائج جزئية لو function موجود.
    """
    dist: Dict[str, int] = {}
    for b in buildings:
        func = b.get("function")
        if func:
            dist[func] = dist.get(func, 0) + 1
    return dist


# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────

def compute_density_metrics(
    buildings:      List[dict],
    built_area_m2:  Optional[float] = None,
) -> DensityMetrics:
    """
    يحسب كل مؤشرات الكثافة من الـ accumulator.

    buildings     : list of building dicts من الـ accumulator
    built_area_m2 : من land_use_results (built_m2) — اختياري

    يرجع DensityMetrics جاهز للحفظ بـ DB.
    """
    total_buildings     = len(buildings)
    total_floor_area_m2 = compute_total_floor_area(buildings)
    avg_height_m        = compute_avg_height(buildings)
    avg_floors          = compute_avg_floors(buildings)
    far                 = compute_far(total_floor_area_m2, built_area_m2)
    population_estimate = compute_population_estimate(total_floor_area_m2)
    function_dist       = compute_function_distribution(buildings)

    metrics = DensityMetrics(
        total_buildings       = total_buildings,
        avg_height_m          = avg_height_m,
        avg_floors            = avg_floors,
        total_floor_area_m2   = total_floor_area_m2,
        far                   = far,
        population_estimate   = population_estimate,
        function_distribution = function_dist,
    )

    logger.info(
        f"compute_density_metrics: "
        f"buildings={total_buildings} | "
        f"avg_height={avg_height_m}m | "
        f"avg_floors={avg_floors} | "
        f"total_floor_area={total_floor_area_m2}m² | "
        f"FAR={far} | "
        f"population≈{population_estimate}"
    )

    return metrics

# المباني التي كثافتها السكانية = صفر منطقياً
ZERO_POPULATION_FUNCTIONS = {
    "transport",      # مصف سيارات، موقف، محطة وقود
    "infrastructure", # محطات كهرباء، خزانات مياه
}

M2_PER_PERSON_BY_FUNCTION = {
    # ── فئة 1: كثافة حقيقية ──────────────────────
    "residential":          25.0,
    "residential_assumed":  25.0,
    "unknown":              25.0,   # افتراضي سكني
    "commercial":           50.0,
    "governmental":         80.0,
    "educational":          10.0,
    "medical":              30.0,
    "religious":           150.0,
    "industrial":          200.0,
    "recreational":         80.0,   # مركز رياضي، نادي
    # ── فئة 2: صفر ───────────────────────────────
    "transport":             0.0,   # مصف، موقف، محطة
    "infrastructure":        0.0,
}


def compute_building_population(
    footprint_area_m2: float,
    floors:            int,
    function:          str = None,
) -> int:
    """
    يحسب الكثافة السكانية/الوظيفية لمبنى واحد.
    المباني من نوع transport وinfrastructure = صفر دائماً.
    """
    if not footprint_area_m2 or footprint_area_m2 <= 0:
        return 0

    # المباني التي لا يسكن أو يعمل فيها أشخاص بشكل دائم
    if function in ZERO_POPULATION_FUNCTIONS:
        return 0

    m2_per_person = M2_PER_PERSON_BY_FUNCTION.get(
        function,
        M2_PER_PERSON_BY_FUNCTION["unknown"],  # افتراضي 25م²
    )

    floor_area = footprint_area_m2 * (floors or DEFAULT_FLOORS)
    return max(0, int(floor_area / m2_per_person))