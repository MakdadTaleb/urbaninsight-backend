import io
import ezdxf
from ezdxf.enums import TextEntityAlignment
from pyproj import Transformer
from utils.supabase_client import supabase


async def generate_dxf(image_id: str) -> io.BytesIO:
    try:
        # جلب المباني
        buildings = supabase.table("buildings").select(
            "*, building_heights(*), building_functions(*)"
        ).eq("image_id", image_id).execute()

        land_use = supabase.table("land_use_results").select("*").eq(
            "image_id", image_id
        ).single().execute()

        b_data = buildings.data if buildings.data else []

        # إنشاء DXF
        doc = ezdxf.new(dxfversion="R2010")
        msp = doc.modelspace()

        # إنشاء الـ Layers — حسب SRS
        layers = [
            "BUILDINGS",
            "RESIDENTIAL",
            "COMMERCIAL",
            "EDUCATIONAL",
            "INDUSTRIAL",
            "LAND_USE",
            "LABELS"
        ]
        for layer in layers:
            doc.layers.add(layer)

        # Transformer من WGS84 إلى UTM — حسب SRS ADR-12
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:32637", always_xy=True)

        for b in b_data:
            # تحويل الإحداثيات
            lat = b.get("centroid_lat", 0)
            lng = b.get("centroid_lng", 0)
            x, y = transformer.transform(lng, lat)

            # تحديد الـ layer حسب الوظيفة
            function = "residential"
            if b.get("building_functions"):
                function = b["building_functions"][0].get("function", "residential")

            layer_map = {
                "residential": "RESIDENTIAL",
                "commercial": "COMMERCIAL",
                "educational": "EDUCATIONAL",
                "industrial": "INDUSTRIAL"
            }
            fn_layer = layer_map.get(function, "BUILDINGS")

            # رسم المبنى كـ circle (centroid)
            msp.add_circle(
                center=(x, y, 0),
                radius=5,
                dxfattribs={"layer": fn_layer}
            )

            # إضافة الـ Label — ارتفاع + وظيفة
            height = 0
            floors = 0
            if b.get("building_heights"):
                height = b["building_heights"][0].get("height", 0)
                floors = b["building_heights"][0].get("floors", 0)

            label = f"{function[:3].upper()} | {height:.1f}m | {floors}F"
            msp.add_text(
                label,
                dxfattribs={
                    "layer": "LABELS",
                    "height": 2,
                    "insert": (x + 6, y + 6)
                }
            )

        # Land Use layer
        if land_use.data:
            lu = land_use.data
            msp.add_text(
                f"Built: {lu.get('built_percentage', 0):.1f}% | "
                f"Green: {lu.get('green_percentage', 0):.1f}% | "
                f"Open: {lu.get('open_percentage', 0):.1f}%",
                dxfattribs={
                    "layer": "LAND_USE",
                    "height": 3,
                    "insert": (0, -20)
                }
            )

        # حفظ كـ stream
        buffer = io.BytesIO()
        doc.write(buffer)
        buffer.seek(0)
        return buffer

    except Exception as e:
        print(f"⚠️ generate_dxf error: {str(e)}")
        raise