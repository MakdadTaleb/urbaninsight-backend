"""
UrbanInsight — DXF Export Generator
FR-10: تصدير نتائج التحليل بصيغة DXF لـ AutoCAD و GIS
"""

import io
import logging
import math
from typing import Optional

import ezdxf
from ezdxf import units
from ezdxf.enums import TextEntityAlignment
from pyproj import Transformer

logger = logging.getLogger(__name__)

# ── Layer Names ────────────────────────────────────────────
LAYER_BUILDINGS      = "URBANINSIGHT_BUILDINGS"
LAYER_LAND_USE_BUILT = "URBANINSIGHT_LANDUSE_BUILT"
LAYER_LAND_USE_GREEN = "URBANINSIGHT_LANDUSE_GREEN"
LAYER_LAND_USE_OPEN  = "URBANINSIGHT_LANDUSE_OPEN"
LAYER_LABELS         = "URBANINSIGHT_LABELS"
LAYER_HEIGHTS        = "URBANINSIGHT_HEIGHTS"

# ── Colors (ACI) ───────────────────────────────────────────
COLOR_BUILDINGS = 5   # أزرق
COLOR_BUILT     = 1   # أحمر
COLOR_GREEN     = 3   # أخضر
COLOR_OPEN      = 4   # سماوي
COLOR_LABELS    = 7   # أبيض/أسود


_transformer_cache: dict = {}

def _get_transformer(lat: float, lng: float) -> Transformer:
    zone = int((lng + 180) / 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    if epsg not in _transformer_cache:
        _transformer_cache[epsg] = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        )
    return _transformer_cache[epsg]

def _wgs84_to_utm(lat: float, lng: float) -> tuple[float, float]:
    transformer = _get_transformer(lat, lng)
    return transformer.transform(lng, lat)


def _geojson_coords_to_utm(coordinates: list) -> list:
    """يحوّل ring من WGS84 → UTM."""
    result = []
    for pt in coordinates:
        lng, lat = pt[0], pt[1]
        x, y = _wgs84_to_utm(lat, lng)
        result.append((x, y))
    return result


# ─────────────────────────────────────────────────────────
# Layer Setup
# ─────────────────────────────────────────────────────────

def _setup_layers(doc) -> None:
    """يعرّف كل الـ layers."""
    layers = [
        (LAYER_BUILDINGS,       COLOR_BUILDINGS),
        (LAYER_LAND_USE_BUILT,  COLOR_BUILT),
        (LAYER_LAND_USE_GREEN,  COLOR_GREEN),
        (LAYER_LAND_USE_OPEN,   COLOR_OPEN),
        (LAYER_LABELS,          COLOR_LABELS),
        (LAYER_HEIGHTS,         COLOR_LABELS),
    ]
    for name, color in layers:
        if name not in doc.layers:
            doc.layers.add(name=name, color=color)


# ─────────────────────────────────────────────────────────
# Buildings Layer
# ─────────────────────────────────────────────────────────

def _add_buildings(msp, buildings: list, buildings_geojson: Optional[dict]) -> None:
    """
    يضيف polygons المباني + labels الارتفاع والوظيفة.
    يستخدم الـ GeoJSON للحدود الدقيقة لو متوفر،
    وإلا يستخدم centroid فقط.
    """
    # بناء map من building_id → geojson feature
    geojson_map = {}
    if buildings_geojson:
        for feature in buildings_geojson.get("features", []):
            bid = feature.get("properties", {}).get("building_id")
            if bid:
                geojson_map[bid] = feature

    for b in buildings:
        bid        = b.get("building_id")
        lat        = b.get("centroid_lat")
        lng        = b.get("centroid_lng")
        height_m   = b.get("height_m")
        floors     = b.get("floors")
        function   = b.get("function") or "unknown"

        if not lat or not lng:
            continue

        cx, cy = _wgs84_to_utm(lat, lng)

        # ── Polygon من GeoJSON ──
        feature = geojson_map.get(bid)
        if feature:
            try:
                coords = feature["geometry"]["coordinates"][0]
                pts    = _geojson_coords_to_utm(coords)
                if len(pts) >= 3:
                    msp.add_lwpolyline(
                        pts,
                        dxfattribs={"layer": LAYER_BUILDINGS, "closed": True}
                    )
            except Exception as e:
                logger.warning(f"Building {bid} polygon error: {e}")

        # ── Label الارتفاع ──
        if height_m:
            label = f"H:{height_m:.1f}m"
            if floors:
                label += f" F:{floors}"
            msp.add_text(
                label,
                dxfattribs={
                    "layer":   LAYER_HEIGHTS,
                    "height":  2.0,
                    "insert":  (cx, cy + 3),
                }
            ).set_placement((cx, cy + 3), align=TextEntityAlignment.CENTER)

        # ── Label الوظيفة ──
        msp.add_text(
            function.capitalize(),
            dxfattribs={
                "layer":  LAYER_LABELS,
                "height": 1.5,
                "insert": (cx, cy),
            }
        ).set_placement((cx, cy), align=TextEntityAlignment.CENTER)


# ─────────────────────────────────────────────────────────
# Land Use Layer
# ─────────────────────────────────────────────────────────

def _add_land_use(msp, landuse_geojson: Optional[dict]) -> None:
    """يضيف polygons استخدامات الأرض كـ layers ملونة."""
    if not landuse_geojson:
        return

    layer_map = {
        "built": LAYER_LAND_USE_BUILT,
        "green": LAYER_LAND_USE_GREEN,
        "open":  LAYER_LAND_USE_OPEN,
    }

    for feature in landuse_geojson.get("features", []):
        try:
            class_name = feature.get("properties", {}).get("class_name", "open")
            layer      = layer_map.get(class_name, LAYER_LAND_USE_OPEN)
            coords     = feature["geometry"]["coordinates"][0]
            pts        = _geojson_coords_to_utm(coords)

            if len(pts) >= 3:
                msp.add_lwpolyline(
                    pts,
                    dxfattribs={"layer": layer, "closed": True}
                )
        except Exception as e:
            logger.warning(f"Land use feature error: {e}")


# ─────────────────────────────────────────────────────────
# Summary Block
# ─────────────────────────────────────────────────────────

def _add_summary_block(msp, data: dict, origin: tuple) -> None:
    """
    يضيف block نصي بالإحصائيات في ركن الخريطة.
    origin: نقطة البداية بالـ UTM
    """
    ox, oy   = origin
    density  = data.get("density") or {}
    land_use = data.get("land_use") or {}

    lines = [
        "=== UrbanInsight Report ===",
        f"Total Buildings : {data.get('total_buildings', 0)}",
        f"Avg Height      : {density.get('avg_height_m') or 'N/A'} m",
        f"Avg Floors      : {density.get('avg_floors') or 'N/A'}",
        f"FAR             : {density.get('far') or 'N/A'}",
        f"Population Est. : {density.get('population_estimate') or 'N/A'}",
        "--- Land Use ---",
        f"Built           : {land_use.get('built_percentage') or 0:.1f}%",
        f"Green           : {land_use.get('green_percentage') or 0:.1f}%",
        f"Open            : {land_use.get('open_percentage') or 0:.1f}%",
    ]

    for i, line in enumerate(lines):
        msp.add_text(
            line,
            dxfattribs={
                "layer":  LAYER_LABELS,
                "height": 2.5 if i == 0 else 2.0,
                "insert": (ox, oy - i * 6),
            }
        )


# ─────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────

def generate_dxf(
    data:              dict,
    buildings_geojson: Optional[dict] = None,
    landuse_geojson:   Optional[dict] = None,
) -> bytes:
    """
    يولّد DXF ويرجعه كـ bytes.

    data              : dict من get_image_results()
    buildings_geojson : FeatureCollection المباني (اختياري)
    landuse_geojson   : FeatureCollection استخدامات الأرض (اختياري)
    """
    doc = ezdxf.new(dxfversion="R2010")
    doc.units = units.M   # وحدة المتر

    _setup_layers(doc)
    msp = doc.modelspace()

    buildings = data.get("buildings", [])

    # 1. Land Use (أول layer — تحت المباني)
    _add_land_use(msp, landuse_geojson)

    # 2. Buildings + Labels
    _add_buildings(msp, buildings, buildings_geojson)

    # 3. Summary Block — في ركن الخريطة
    if buildings:
        # نحسب origin من أول مبنى
        first = buildings[0]
        if first.get("centroid_lat") and first.get("centroid_lng"):
            ox, oy = _wgs84_to_utm(
                first["centroid_lat"],
                first["centroid_lng"]
            )
            _add_summary_block(msp, data, (ox + 200, oy + 200))

    # حفظ في buffer
    buf = io.StringIO()
    doc.write(buf)
    dxf_str = buf.getvalue()

    size_kb = len(dxf_str) / 1024
    logger.info(f"DXF generated: {size_kb:.1f}KB | buildings={len(buildings)}")

    return dxf_str.encode("utf-8")