"""
تحويل مجموعة صور S-EO (PNG + JSON) إلى GeoTIFF مع تضمين metadata كاملة
بحيث validate_geotiff() + extract_solar() تعمل بدون تعديل
"""

import json
import os
import sys
import glob
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.crs import CRS
from PIL import Image
from pathlib import Path


def convert_single_pair(png_path: str, json_path: str, output_path: str) -> dict:
    """
    يحوّل زوج واحد PNG + JSON إلى GeoTIFF.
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

    sun_elevation = float(info["sun_elevation"])
    sun_azimuth   = float(info["sun_azimuth"])
    acq_date      = str(info.get("acquisition_date", ""))

    # ── 2. حساب GSD ───────────────────────────────────────────
    lat_mid   = (north + south) / 2
    lon_deg_m = 111_320 * np.cos(np.radians(lat_mid))
    lat_deg_m = 111_320

    width_m   = (east - west)   * lon_deg_m
    height_m  = (north - south) * lat_deg_m
    gsd_x     = width_m  / img_w
    gsd_y     = height_m / img_h
    gsd       = (gsd_x + gsd_y) / 2

    # ── 3. قراءة PNG ──────────────────────────────────────────
    img = Image.open(png_path).convert("RGB")
    arr = np.array(img)

    # ── 4. بناء GeoTIFF مع tags ───────────────────────────────
    transform = from_bounds(west, south, east, north, img_w, img_h)
    crs       = CRS.from_epsg(4326)

    tags = {
        "ACQUISITION_DATE": acq_date,
        "SUN_AZIMUTH":      str(sun_azimuth),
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

    return {
        "png": png_path,
        "json": json_path,
        "output": output_path,
        "gsd": round(gsd, 4),
        "sun_azimuth": sun_azimuth,
        "sun_elevation": sun_elevation,
        "acquisition_date": acq_date,
    }


def find_pairs(input_dir: str) -> list[tuple[str, str]]:
    """
    يبحث في المجلد عن أزواج PNG + JSON متطابقة بالاسم.
    يُرجع قائمة من (png_path, json_path).
    """
    input_path = Path(input_dir)
    pairs = []

    # جمع كل ملفات PNG
    png_files = sorted(input_path.glob("*.png"))

    for png_file in png_files:
        # البحث عن ملف JSON بنفس الاسم الأساسي
        json_file = png_file.with_suffix(".json")
        if json_file.exists():
            pairs.append((str(png_file), str(json_file)))
        else:
            print(f"️  تحذير: لا يوجد ملف JSON مطابق لـ {png_file.name}")

    return pairs


def convert_batch(input_dir: str, output_dir: str) -> list[dict]:
    """
    يحوّل جميع أزواج PNG+JSON في مجلد الإدخال إلى مجلد الإخراج.
    """
    # إنشاء مجلد الإخراج إذا لم يكن موجوداً
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # إيجاد الأزواج
    pairs = find_pairs(input_dir)

    if not pairs:
        print("❌ لم يتم العثور على أي أزواج PNG+JSON في المجلد المحدد.")
        return []

    print(f" تم العثور على {len(pairs)} زوج(s) للمعالجة\n")
    print("=" * 60)

    results = []
    for idx, (png_path, json_path) in enumerate(pairs, 1):
        png_name = Path(png_path).stem
        output_path = os.path.join(output_dir, f"{png_name}.tif")

        print(f"\n[{idx}/{len(pairs)}] معالجة: {png_name}")
        print("-" * 60)

        try:
            result = convert_single_pair(png_path, json_path, output_path)
            results.append(result)
            print(f"✅ تم الحفظ: {output_path}")
        except Exception as e:
            print(f"❌ خطأ في معالجة {png_name}: {e}")
            results.append({
                "png": png_path,
                "json": json_path,
                "error": str(e)
            })

    # ── ملخص النتائج ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊 ملخص المعالجة:")
    print("=" * 60)
    successful = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    print(f"✅ نجحت: {len(successful)}")
    print(f"❌ فشلت: {len(failed)}")

    if failed:
        print("\nالملفات التي فشلت:")
        for r in failed:
            print(f"  - {Path(r['png']).name}: {r['error']}")

    return results


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python convert_seo_batch.py <input_dir> <output_dir>")
        print("\nمثال:")
        print("  python convert_seo_batch.py ./images ./geotiffs")
        print("\nالمتطلبات:")
        print("  - مجلد الإدخال يحتوي على ملفات PNG و JSON بنفس الاسم")
        print("    مثال: image1.png + image1.json")
        sys.exit(1)

    input_dir  = sys.argv[1]
    output_dir = sys.argv[2]

    if not os.path.isdir(input_dir):
        print(f"❌ مجلد الإدخال غير موجود: {input_dir}")
        sys.exit(1)

    results = convert_batch(input_dir, output_dir)

    # طباعة تفاصيل النتائج الناجحة
    successful = [r for r in results if "error" not in r]
    if successful:
        print("\n── تفاصيل النتائج ──")
        for r in successful:
            print(f"\n  📄 {Path(r['png']).stem}.tif")
            print(f"     GSD: {r['gsd']} m/px")
            print(f"     Sun Azimuth: {r['sun_azimuth']}°")
            print(f"     Sun Elevation: {r['sun_elevation']}°")
            print(f"     Acquisition Date: {r['acquisition_date']}")