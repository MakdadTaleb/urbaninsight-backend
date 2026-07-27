# test_llm.py
import asyncio
import json
import os
from dotenv import load_dotenv

load_dotenv()

IMAGE_ID = "b13ef0f3-b20f-4dbd-a474-f84f28071ec2"  # ← غيّره لأي image_id عندك


async def main():
    from utils.supabase_client import supabase
    from ml.llm.analyzer import UrbanAnalysisInput, analyze_urban_area

    # ── 1. جلب البيانات من DB ─────────────────────────────
    print("جاري جلب البيانات...")

    # Buildings
    buildings_resp = (
        supabase.table("buildings")
        .select(
            "id, footprint_area, "
            "building_heights(height, floors), "
            "building_functions(function)"
        )
        .eq("image_id", IMAGE_ID)
        .execute()
    )
    buildings_raw = buildings_resp.data or []

    buildings = []
    for b in buildings_raw:
        # Supabase foreign key join ممكن يرجع dict أو list حسب العلاقة
        h_raw = b.get("building_heights")
        f_raw = b.get("building_functions")

        h = (h_raw[0] if isinstance(h_raw, list) and h_raw else h_raw) or {}
        f = (f_raw[0] if isinstance(f_raw, list) and f_raw else f_raw) or {}

        buildings.append({
            "building_id":       b["id"],
            "footprint_area_m2": b.get("footprint_area"),
            "height_m":          h.get("height"),
            "floors":            h.get("floors"),
            "function":          f.get("function"),
        })

    # Land Use
    lu_resp = (
        supabase.table("land_use_results")
        .select("*")
        .eq("image_id", IMAGE_ID)
        .maybe_single()
        .execute()
    )
    land_use = lu_resp.data

    # Density Metrics
    metrics_resp = (
        supabase.table("analysis_metrics")
        .select("*")
        .eq("image_id", IMAGE_ID)
        .maybe_single()
        .execute()
    )
    metrics = metrics_resp.data

    print(f"✅ buildings={len(buildings)} | land_use={bool(land_use)} | metrics={bool(metrics)}")

    # ── 2. بناء المدخلات ──────────────────────────────────
    def safe_avg(lst, field):
        vals = [b.get(field) for b in lst if b.get(field) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    input_data = UrbanAnalysisInput(
        total_buildings       = len(buildings),
        avg_footprint_m2      = safe_avg(buildings, "footprint_area_m2"),
        built_percentage      = land_use.get("built_percentage")  if land_use  else None,
        green_percentage      = land_use.get("green_percentage")  if land_use  else None,
        open_percentage       = land_use.get("open_percentage")   if land_use  else None,
        built_m2              = land_use.get("built_m2")          if land_use  else None,
        green_m2              = land_use.get("green_m2")          if land_use  else None,
        avg_height_m          = metrics.get("avg_height")         if metrics   else None,
        avg_floors            = metrics.get("avg_floors")         if metrics   else None,
        far                   = metrics.get("FAR")                if metrics   else None,
        total_floor_area_m2   = metrics.get("total_floor_area")   if metrics   else None,
        population_estimate   = metrics.get("population_estimate") if metrics  else None,
        function_distribution = metrics.get("function_distribution", {}) if metrics else {},
    )

    print("\nالمدخلات للـ LLM:")
    print(f"  buildings={input_data.total_buildings} | avg_height={input_data.avg_height_m}م")
    print(f"  built={input_data.built_percentage}% | green={input_data.green_percentage}%")
    print(f"  FAR={input_data.far} | population≈{input_data.population_estimate}")

    # ── 3. استدعاء LLM ────────────────────────────────────
    print("\nجاري استدعاء Groq API...")
    result = await analyze_urban_area(input_data)

    # ── 4. عرض النتائج ───────────────────────────────────
    print("\n" + "="*60)
    print("📋 الملخص التنفيذي:")
    print(result.executive_summary)
    print("\n📊 تحليل الكثافة:")
    print(result.density_analysis)
    print("\n🌿 تحليل استخدام الأرض:")
    print(result.land_use_analysis)
    print("\n⚠️ المخاطر:")
    print(result.risks_observations)
    print("\n✅ التوصيات:")
    print(result.recommendations)
    print("="*60)

    # ── 5. حفظ النتيجة بالـ DB (اختياري) ─────────────────
    save = input("\nهل تريد حفظ هذه النتيجة بالـ DB؟ (y/n): ")
    if save.lower() == "y":
        from repositories.analysis_metrics_repository import save_textual_analysis
        await save_textual_analysis(IMAGE_ID, result)
        print("✅ تم الحفظ")

if __name__ == "__main__":
    asyncio.run(main())