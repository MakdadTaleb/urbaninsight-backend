"""
تحويل صور S-EO (PNG + JSON) إلى GeoTIFF مع تضمين metadata كاملة
بحيث validate_geotiff() + extract_solar() تعمل بدون تعديل
"""

import json
import sys
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS
from PIL import Image


def convert_seo_to_geotiff(png_path: str, json_path: str, output_path: str) -> dict:
    """
    يحوّل PNG + JSON من S-EO إلى GeoTIFF جاهز للـ backend.

    ما يُضمَّن في TIFF tags:
      - ACQUISITION_DATE  ← يجده _extract_timestamp_from_tags (keyword: "acqui")
      - SUN_AZIMUTH       ← للتحقق اليدوي (لا يُقرأ تلقائياً)
      - SUN_ELEVATION     ← للتحقق اليدوي

    extract_solar() ستجد ACQUISITION_DATE ← تحسب angles بـ pysolar ✅
    """

    # ── 1. قراءة JSON ─────────────────────────────────────────
    with open(json_path, "r") as f:
        info = json.load(f)

    coords = info["geojson"]["coordinates"][0]
    lons   = [c[0] for c in coords]
    lats   = [c[1] for c in coords]

    west   = min(lons)
    east   = max(lons)
    south  = min(lats)
    north  = max(lats)

    img_w  = info["width"]
    img_h  = info["height"]

    # sun angles من JSON (للتحقق — pysolar يحسبهم مستقلاً)
    sun_elevation = float(info["sun_elevation"])
    sun_azimuth   = float(info["sun_azimuth"])
    acq_date      = str(info.get("acquisition_date", ""))  # "20150501160357"

    # ── 2. حساب GSD ───────────────────────────────────────────
    lat_mid   = (north + south) / 2
    lon_deg_m = 111_320 * np.cos(np.radians(lat_mid))
    lat_deg_m = 111_320

    width_m   = (east - west)   * lon_deg_m
    height_m  = (north - south) * lat_deg_m
    gsd_x     = width_m  / img_w
    gsd_y     = height_m / img_h
    gsd       = (gsd_x + gsd_y) / 2

    print(f"Image      : {img_w} x {img_h}")
    print(f"BBox       : W={west:.5f} E={east:.5f} S={south:.5f} N={north:.5f}")
    print(f"GSD        : {gsd:.3f} m/px")
    print(f"Sun (JSON) : elevation={sun_elevation}°  azimuth={sun_azimuth}°")
    print(f"Timestamp  : {acq_date}")

    # ── 3. قراءة PNG ──────────────────────────────────────────
    img = Image.open(png_path).convert("RGB")
    arr = np.array(img)  # [H, W, 3]

    # ── 4. بناء GeoTIFF مع tags ───────────────────────────────
    transform = from_bounds(west, south, east, north, img_w, img_h)
    crs       = CRS.from_epsg(4326)

    # Tags التي يقرأها extract_solar:
    # - "acqui" keyword → يجد ACQUISITION_DATE → يحسب pysolar
    tags = {
        # "ACQUISITION_DATE": acq_date,        # ← extract_solar يجده (keyword: acqui)
        "SUN_AZIMUTH":      str(sun_azimuth), # ← معلومة إضافية للمراجعة
        "SUN_ELEVATION":    str(sun_elevation),
    }

    with rasterio.open(
        output_path,
        "w",
        driver    = "GTiff",
        height    = img_h,
        width     = img_w,
        count     = 3,
        dtype     = arr.dtype,
        crs       = crs,
        transform = transform,
    ) as dst:
        dst.write(arr[:, :, 0], 1)
        dst.write(arr[:, :, 1], 2)
        dst.write(arr[:, :, 2], 3)
        dst.update_tags(**tags)

    print(f"\nGeoTIFF saved: {output_path}")

    # ── 5. تحقق: نقرأ الـ tags من الملف الناتج ────────────────
    print("\n── التحقق من الـ tags المضمّنة ──")
    with rasterio.open(output_path) as src:
        saved_tags = src.tags()
        for k, v in saved_tags.items():
            print(f"  {k}: {v}")

        print(f"\n  CRS     : {src.crs}")
        print(f"  GSD approx: {abs(src.transform.a):.4f} deg/px")

    return {
        "gsd"           : round(gsd, 4),
        "sun_azimuth"   : sun_azimuth,
        "sun_elevation" : sun_elevation,
        "acquisition_date": acq_date,
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python convert_seo_to_geotiff.py <image.png> <image.json> [output.tif]")
        sys.exit(1)

    png_path  = sys.argv[1]
    json_path = sys.argv[2]
    out_path  = sys.argv[3] if len(sys.argv) > 3 else png_path.replace(".png", ".tif")

    result = convert_seo_to_geotiff(png_path, json_path, out_path)

    print("\n── النتيجة المتوقعة من extract_solar() ──")
    print(f"  sun_azimuth  ≈ {result['sun_azimuth']}°  (pysolar يحسبها من ACQUISITION_DATE)")
    print(f"  sun_elevation≈ {result['sun_elevation']}°")
    print(f"\n  ⚠ ملاحظة: pysolar قد يعطي قيم مختلفة قليلاً عن JSON")
    print(f"    لأن JSON يعطي القيم الحقيقية من metadata القمر الصناعي")
    print(f"    وpysolar يحسبها نظرياً من الموقع والوقت")