import io
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from utils.supabase_client import supabase
from utils.storage import upload_pdf
from repositories.reports_repository import update_report_status


async def generate_pdf(report_id: str, image_id: str):
    try:
        # جلب البيانات
        metrics = supabase.table("analysis_metrics").select("*").eq(
            "image_id", image_id
        ).single().execute()

        buildings = supabase.table("buildings").select(
            "*, building_heights(*), building_functions(*)"
        ).eq("image_id", image_id).execute()

        land_use = supabase.table("land_use_results").select("*").eq(
            "image_id", image_id
        ).single().execute()

        m = metrics.data if metrics.data else {}
        b_data = buildings.data if buildings.data else []
        lu = land_use.data if land_use.data else {}

        # بناء الـ PDF
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "title",
            parent=styles["Title"],
            fontSize=20,
            textColor=colors.HexColor("#1a1a2e"),
            spaceAfter=12
        )
        heading_style = ParagraphStyle(
            "heading",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=colors.HexColor("#16213e"),
            spaceAfter=8
        )
        body_style = styles["BodyText"]

        story = []

        # العنوان
        story.append(Paragraph("UrbanInsight — Urban Analysis Report", title_style))
        story.append(Spacer(1, 0.5*cm))

        # ملخص تنفيذي
        story.append(Paragraph("Executive Summary", heading_style))
        story.append(Paragraph(
            m.get("textual_analysis", "No analysis available."),
            body_style
        ))
        story.append(Spacer(1, 0.5*cm))

        # المؤشرات الرقمية
        story.append(Paragraph("Urban Metrics", heading_style))
        metrics_data = [
            ["Metric", "Value"],
            ["Total Buildings", str(m.get("total_buildings", 0))],
            ["Average Height", f"{m.get('avg_height', 0):.1f} m"],
            ["Average Floors", f"{m.get('avg_floors', 0):.1f}"],
            ["FAR", f"{m.get('FAR', 0):.2f}"],
            ["Population Estimate", str(m.get("population_estimate", 0))],
            ["Built Area", f"{lu.get('built_percentage', 0):.1f}%"],
            ["Green Area", f"{lu.get('green_percentage', 0):.1f}%"],
            ["Open Area", f"{lu.get('open_percentage', 0):.1f}%"],
        ]

        table = Table(metrics_data, colWidths=[8*cm, 8*cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16213e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 11),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f0f0")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(table)
        story.append(Spacer(1, 0.5*cm))

        # توزيع الوظائف
        story.append(Paragraph("Function Distribution", heading_style))
        fn_dist = m.get("function_distribution", {})
        if fn_dist:
            fn_data = [["Function", "Count"]] + [
                [k.capitalize(), str(v)] for k, v in fn_dist.items()
            ]
            fn_table = Table(fn_data, colWidths=[8*cm, 8*cm])
            fn_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f3460")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f0f0")]),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(fn_table)

        story.append(Spacer(1, 0.5*cm))

        # هامش الخطأ والافتراضات
        story.append(Paragraph("Assumptions & Error Margins", heading_style))
        story.append(Paragraph(
            "• Population estimate based on 25m² per person assumption.<br/>"
            "• Floor height assumed at 3m per floor.<br/>"
            "• FAR calculated relative to built area percentage.<br/>"
            "• Height estimation accuracy depends on shadow quality (FR-5).",
            body_style
        ))

        # بناء الـ PDF
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()

        # رفع على Supabase Storage
        pdf_path = await upload_pdf(pdf_bytes, report_id)

        # تحديث status
        await update_report_status(report_id, "completed", pdf_path)

    except Exception as e:
        print(f"⚠️ generate_pdf error: {str(e)}")
        await update_report_status(report_id, "failed")