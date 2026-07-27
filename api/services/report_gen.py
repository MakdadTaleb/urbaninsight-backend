from __future__ import annotations

import io
import json
import logging
import os
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

# ── Fonts ──────────────────────────────────────────────────
FONTS_DIR   = Path("fonts")
ARABIC_FONT = FONTS_DIR / "Amiri-Regular.ttf"
BOLD_FONT   = FONTS_DIR / "Amiri-Bold.ttf"

AMIRI_URL      = "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Regular.ttf"
AMIRI_BOLD_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf"

# ── Colors ─────────────────────────────────────────────────
PRIMARY   = colors.HexColor("#1B4F72")
SECONDARY = colors.HexColor("#2E86C1")
ACCENT    = colors.HexColor("#28B463")
WARNING   = colors.HexColor("#E74C3C")
BG_LIGHT  = colors.HexColor("#EBF5FB")
BG_GRAY   = colors.HexColor("#F2F3F4")
TEXT_DARK = colors.HexColor("#1C2833")
TEXT_GRAY = colors.HexColor("#5D6D7E")

# ── Page Setup ─────────────────────────────────────────────
PAGE_W, PAGE_H = A4
MARGIN         = 2 * cm


_fonts_loaded = False
_has_arabic_font = False

def _ensure_fonts() -> bool:
    global _fonts_loaded, _has_arabic_font
    
    # لو سبق تحميلها — ارجع مباشرة
    if _fonts_loaded:
        return _has_arabic_font

    FONTS_DIR.mkdir(exist_ok=True)
    try:
        if not ARABIC_FONT.exists():
            logger.info("Downloading Amiri-Regular.ttf...")
            urllib.request.urlretrieve(AMIRI_URL, ARABIC_FONT)
        if not BOLD_FONT.exists():
            logger.info("Downloading Amiri-Bold.ttf...")
            urllib.request.urlretrieve(AMIRI_BOLD_URL, BOLD_FONT)

        pdfmetrics.registerFont(TTFont("Amiri", str(ARABIC_FONT)))
        pdfmetrics.registerFont(TTFont("Amiri-Bold", str(BOLD_FONT)))
        
        _fonts_loaded   = True
        _has_arabic_font = True
        return True

    except Exception as e:
        logger.warning(f"Font download failed: {e} — falling back to Helvetica")
        _fonts_loaded   = True
        _has_arabic_font = False
        return False


# ─────────────────────────────────────────────────────────
# Style Factory
# ─────────────────────────────────────────────────────────

def _make_styles(has_arabic_font: bool) -> dict:
    ar_font = "Amiri"      if has_arabic_font else "Helvetica"
    ar_bold = "Amiri-Bold" if has_arabic_font else "Helvetica-Bold"

    return {
        "cover_title_en": ParagraphStyle(
            "cover_title_en",
            fontName="Helvetica-Bold", fontSize=26,
            textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=8,
        ),
        "cover_title_ar": ParagraphStyle(
            "cover_title_ar",
            fontName=ar_bold, fontSize=24,
            textColor=PRIMARY, alignment=TA_CENTER, spaceAfter=6,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub",
            fontName="Helvetica", fontSize=12,
            textColor=TEXT_GRAY, alignment=TA_CENTER, spaceAfter=4,
        ),
        "section_title_en": ParagraphStyle(
            "section_title_en",
            fontName="Helvetica-Bold", fontSize=14,
            textColor=PRIMARY, spaceBefore=14, spaceAfter=6,
        ),
        "section_title_ar": ParagraphStyle(
            "section_title_ar",
            fontName=ar_bold, fontSize=14,
            textColor=PRIMARY, alignment=TA_RIGHT,
            spaceBefore=8, spaceAfter=4,
        ),
        "body_en": ParagraphStyle(
            "body_en",
            fontName="Helvetica", fontSize=10,
            textColor=TEXT_DARK, leading=16, spaceAfter=8,
        ),
        "body_ar": ParagraphStyle(
            "body_ar",
            fontName=ar_font, fontSize=11,
            textColor=TEXT_DARK, alignment=TA_RIGHT,
            leading=18, spaceAfter=8,
        ),
        "stat_value": ParagraphStyle(
            "stat_value",
            fontName="Helvetica-Bold", fontSize=20,
            textColor=PRIMARY, alignment=TA_CENTER,
        ),
        "stat_label_en": ParagraphStyle(
            "stat_label_en",
            fontName="Helvetica", fontSize=8,
            textColor=TEXT_GRAY, alignment=TA_CENTER,
        ),
        "stat_label_ar": ParagraphStyle(
            "stat_label_ar",
            fontName=ar_font, fontSize=9,
            textColor=TEXT_GRAY, alignment=TA_CENTER,
        ),
        "table_header": ParagraphStyle(
            "table_header",
            fontName="Helvetica-Bold", fontSize=9,
            textColor=colors.white, alignment=TA_CENTER,
        ),
        "table_cell": ParagraphStyle(
            "table_cell",
            fontName="Helvetica", fontSize=9,
            textColor=TEXT_DARK, alignment=TA_CENTER,
        ),
        "footer": ParagraphStyle(
            "footer",
            fontName="Helvetica", fontSize=8,
            textColor=TEXT_GRAY, alignment=TA_CENTER,
        ),
    }


# ─────────────────────────────────────────────────────────
# Page Builders — كل صفحة دالة مستقلة
# ─────────────────────────────────────────────────────────

def _build_cover(data: dict, styles: dict, thumbnail_bytes: Optional[bytes]) -> list:
    story = []
    story.append(Spacer(1, 1.5 * cm))

    # العنوان
    story.append(Paragraph("UrbanInsight", styles["cover_title_en"]))
    story.append(Paragraph("نظام تحليل المناطق الحضرية", styles["cover_title_ar"]))
    story.append(HRFlowable(width="80%", thickness=2, color=PRIMARY, spaceAfter=16))
    story.append(Paragraph("Urban Area Analysis Report", styles["cover_sub"]))
    story.append(Paragraph("تقرير تحليل المنطقة الحضرية", styles["cover_sub"]))
    story.append(Spacer(1, 0.8 * cm))

    # thumbnail
    if thumbnail_bytes:
        try:
            img_buf = io.BytesIO(thumbnail_bytes)
            img = Image(img_buf, width=10 * cm, height=10 * cm)
            img.hAlign = "CENTER"
            story.append(img)
        except Exception as e:
            logger.warning(f"Thumbnail embed failed: {e}")
    story.append(Spacer(1, 0.8 * cm))

    # حساب الإحداثيات من أول مبنى
    buildings = data.get("buildings", [])
    lat, lng  = "N/A", "N/A"
    if buildings:
        first = buildings[0]
        if first.get("centroid_lat") and first.get("centroid_lng"):
            lat = f"{first['centroid_lat']:.4f}"
            lng = f"{first['centroid_lng']:.4f}"

    density = data.get("density") or {}

    info_data = [
        ["Date / التاريخ",  datetime.now().strftime("%Y-%m-%d")],
        ["Coordinates",     f"{lat}, {lng}"],
        ["Total Buildings", str(data.get("total_buildings", 0))],
        ["Avg Height",      f"{density.get('avg_height_m') or 'N/A'} m"],
        ["Report ID",       data.get("image_id", "")[:8].upper()],
    ]

    info_table = Table(info_data, colWidths=[5 * cm, 9 * cm])
    info_table.setStyle(TableStyle([
        ("BACKGROUND",     (0, 0), (0, -1), BG_LIGHT),
        ("FONTNAME",       (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",       (0, 0), (-1, -1), 10),
        ("TEXTCOLOR",      (0, 0), (0, -1), PRIMARY),
        ("FONTNAME",       (0, 0), (0, -1), "Helvetica-Bold"),
        ("ALIGN",          (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, BG_GRAY]),
        ("GRID",           (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
    ]))
    story.append(info_table)
    story.append(PageBreak())
    return story


def _build_summary_page(data: dict, styles: dict) -> list:
    """صفحة الملخص التنفيذي + Stats Cards."""
    story  = []
    ta     = data.get("textual_analysis", {}) or {}
    density = data.get("density", {}) or {}

    # العنوان
    story.append(Paragraph("Executive Summary", styles["section_title_en"]))
    story.append(Paragraph("الملخص التنفيذي", styles["section_title_ar"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=10))

    # النص
    summary_en = ta.get("executive_summary", "")
    story.append(Paragraph(summary_en, styles["body_en"]))
    story.append(Spacer(1, 0.5 * cm))

    # Stats Cards (4 في صف)
    def stat_cell(value, label_en, label_ar):
        return [
            Paragraph(str(value), styles["stat_value"]),
            Paragraph(label_en,   styles["stat_label_en"]),
            Paragraph(label_ar,   styles["stat_label_ar"]),
        ]

    far_val  = density.get("far")
    pop_val  = density.get("population_estimate")
    h_val    = density.get("avg_height_m")
    b_count  = data.get("total_buildings", 0)

    cards_data = [[
        stat_cell(b_count,                    "Buildings",   "مبنى"),
        stat_cell(f"{h_val or 0:.1f}m",      "Avg Height",  "متوسط الارتفاع"),
        stat_cell(f"{far_val or 0:.3f}",      "FAR",         "نسبة الطوابق"),
        stat_cell(f"{pop_val or 0:,}",        "Est. Pop.",   "السكان المقدّر"),
    ]]

    def _nested(cells):
        t = Table([[c] for c in cells], colWidths=[3.8 * cm])
        t.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    cards_table = Table(
        [[_nested(cards_data[0][i]) for i in range(4)]],
        colWidths=[4.2 * cm] * 4,
    )
    cards_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), BG_LIGHT),
        ("BOX",           (0, 0), (-1, -1), 1, SECONDARY),
        ("INNERGRID",     (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(cards_table)
    story.append(PageBreak())
    return story


def _build_buildings_page(data: dict, styles: dict) -> list:
    """صفحة تحليل المباني."""
    story    = []
    buildings = data.get("buildings", [])
    density  = data.get("density", {}) or {}

    story.append(Paragraph("Building Analysis", styles["section_title_en"]))
    story.append(Paragraph("تحليل المباني", styles["section_title_ar"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=10))

    # إحصائيات سريعة
    stats_data = [
        ["Metric", "Value", "المؤشر"],
        ["Total Buildings",    str(data.get("total_buildings", 0)),        "إجمالي المباني"],
        ["Avg. Floors",        f"{density.get('avg_floors') or 0:.1f}",    "متوسط الطوابق"],
        ["Avg. Height",        f"{density.get('avg_height_m') or 0:.1f}m", "متوسط الارتفاع"],
        ["Total Floor Area",   f"{density.get('total_floor_area_m2') or 0:,.0f} m²", "مساحة الطوابق الكلية"],
    ]
    stats_table = Table(stats_data, colWidths=[5 * cm, 4 * cm, 5 * cm])
    stats_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, BG_GRAY]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(stats_table)
    story.append(Spacer(1, 0.6 * cm))

    # Function Distribution
    func_dist = density.get("function_distribution") or {}
    if func_dist:
        story.append(Paragraph("Function Distribution / توزيع الوظائف", styles["section_title_en"]))
        func_data = [["Function", "Count", "Percentage"]]
        total_f   = sum(func_dist.values()) or 1
        for fn, count in sorted(func_dist.items(), key=lambda x: -x[1]):
            pct = round(count / total_f * 100, 1)
            func_data.append([fn.capitalize(), str(count), f"{pct}%"])

        func_table = Table(func_data, colWidths=[6 * cm, 3 * cm, 5 * cm])
        func_table.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), SECONDARY),
            ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 9),
            ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, BG_GRAY]),
            ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(func_table)

    # أبرز 10 مباني
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph("Top Buildings by Area / أبرز المباني", styles["section_title_en"]))

    sorted_b = sorted(
        [b for b in buildings if b.get("footprint_area_m2")],
        key=lambda x: x["footprint_area_m2"], reverse=True
    )[:10]

    if sorted_b:
        b_data = [["#", "Area (m²)", "Height (m)", "Floors", "Function"]]
        for i, b in enumerate(sorted_b, 1):
            b_data.append([
                str(i),
                f"{b.get('footprint_area_m2') or 0:.0f}",
                f"{b.get('height_m') or '-'}",
                str(b.get("floors") or "-"),
                (b.get("function") or "Unknown").capitalize(),
            ])
        b_table = Table(b_data, colWidths=[1*cm, 3.5*cm, 3.5*cm, 2.5*cm, 4*cm])
        b_table.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, BG_GRAY]),
            ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(b_table)

    story.append(PageBreak())
    return story


def _build_landuse_density_page(data: dict, styles: dict) -> list:
    """صفحة استخدام الأرض والكثافة."""
    story   = []
    lu      = data.get("land_use", {})  or {}
    density = data.get("density", {})   or {}
    ta      = data.get("textual_analysis", {}) or {}

    story.append(Paragraph("Land Use & Density Analysis", styles["section_title_en"]))
    story.append(Paragraph("تحليل استخدام الأرض والكثافة", styles["section_title_ar"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=10))

    # Land Use bars
    lu_data = [
        ("Built-up / المباني",    lu.get("built_percentage", 0), lu.get("built_m2", 0),  PRIMARY),
        ("Green / الخضراء",      lu.get("green_percentage",  0), lu.get("green_m2",  0),  ACCENT),
        ("Open / المفتوحة",      lu.get("open_percentage",   0), lu.get("open_m2",   0),  SECONDARY),
    ]

    bar_rows = [["Land Use", "%", "Area (m²)", "استخدام الأرض"]]
    for label, pct, area_m2, _ in lu_data:
        bar_rows.append([label, f"{pct:.1f}%", f"{area_m2:,.0f}", ""])

    bar_table = Table(bar_rows, colWidths=[5*cm, 2.5*cm, 4*cm, 3*cm])
    bar_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("BACKGROUND",    (0, 1), (-1, 1), colors.HexColor("#D6EAF8")),
        ("BACKGROUND",    (0, 2), (-1, 2), colors.HexColor("#D5F5E3")),
        ("BACKGROUND",    (0, 3), (-1, 3), colors.HexColor("#EBF5FB")),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(bar_table)
    story.append(Spacer(1, 0.6 * cm))

    # Density
    story.append(Paragraph("Density Metrics / مؤشرات الكثافة", styles["section_title_en"]))
    d_data = [
        ["FAR (Floor Area Ratio)",     f"{density.get('far') or 0:.3f}"],
        ["Total Floor Area",           f"{density.get('total_floor_area_m2') or 0:,.0f} m²"],
        ["Population Estimate",        f"{density.get('population_estimate') or 0:,}"],
        ["Avg. Height",                f"{density.get('avg_height_m') or 0:.1f} m"],
        ["Avg. Floors",                f"{density.get('avg_floors') or 0:.1f}"],
    ]
    d_table = Table(d_data, colWidths=[8 * cm, 6 * cm])
    d_table.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("TEXTCOLOR",     (0, 0), (0, -1), PRIMARY),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS",(0, 0), (-1, -1), [colors.white, BG_GRAY]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#D5D8DC")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(d_table)
    story.append(Spacer(1, 0.5 * cm))

    # تحليل الأرض النصي
    lu_text = ta.get("land_use_analysis", "")
    if lu_text:
        story.append(Paragraph("Analysis:", styles["section_title_en"]))
        story.append(Paragraph(lu_text, styles["body_en"]))

    story.append(PageBreak())
    return story


def _build_analysis_page(data: dict, styles: dict) -> list:
    """صفحة التحليل والتوصيات."""
    story = []
    ta    = data.get("textual_analysis", {}) or {}

    story.append(Paragraph("Analysis & Recommendations", styles["section_title_en"]))
    story.append(Paragraph("التحليل والتوصيات", styles["section_title_ar"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=10))

    sections = [
        ("Density Analysis",    "تحليل الكثافة",          ta.get("density_analysis",    "")),
        ("Risks & Observations","المخاطر والملاحظات",     ta.get("risks_observations",  "")),
        ("Recommendations",     "التوصيات",               ta.get("recommendations",     "")),
    ]

    for title_en, title_ar, text in sections:
        if not text:
            continue
        story.append(Paragraph(title_en, styles["section_title_en"]))
        story.append(Paragraph(title_ar, styles["section_title_ar"]))
        story.append(Paragraph(text, styles["body_en"]))
        story.append(Spacer(1, 0.4 * cm))

    # Footer
    story.append(Spacer(1, 1 * cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=TEXT_GRAY))
    story.append(Paragraph(
        f"Generated by UrbanInsight | {datetime.now().strftime('%Y-%m-%d %H:%M')} | Report ID: {data.get('image_id', '')[:8].upper()}",
        styles["footer"]
    ))
    return story


# ─────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────

def generate_pdf(data: dict, thumbnail_bytes: Optional[bytes] = None) -> bytes:
    """
    يولّد PDF ويرجعه كـ bytes.

    data: dict من get_image_results() — يحتوي buildings, land_use, density, textual_analysis
    thumbnail_bytes: bytes الصورة المصغّرة (اختياري)
    """
    has_font = _ensure_fonts()
    styles   = _make_styles(has_font)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize      = A4,
        leftMargin    = MARGIN,
        rightMargin   = MARGIN,
        topMargin     = MARGIN,
        bottomMargin  = MARGIN,
        title         = "UrbanInsight Report",
        author        = "UrbanInsight System",
    )

    story = []
    story += _build_cover(data, styles, thumbnail_bytes)
    story += _build_summary_page(data, styles)
    story += _build_buildings_page(data, styles)
    story += _build_landuse_density_page(data, styles)
    story += _build_analysis_page(data, styles)

    doc.build(story)
    return buf.getvalue()
