# api/services/report_html.py
"""
مولد HTML للتقارير البلدية — يُحوّل بيانات التحليل إلى HTML احترافي
"""

import base64
from datetime import datetime
from typing import Optional


# ── ألوان البلدية الرسمية ──
PRIMARY   = "#1a365d"   # كحلي غامق
SECONDARY = "#2c5282"   # أزرق بلدي
ACCENT    = "#c05621"   # برتقالي ترابي (تأكيد)
SUCCESS   = "#276749"   # أخضر
BG_LIGHT  = "#f7fafc"
BORDER    = "#e2e8f0"
TEXT_DARK = "#1a202c"
TEXT_GRAY = "#718096"


def _b64_image(img_bytes: Optional[bytes]) -> Optional[str]:
    if not img_bytes:
        return None
    return f"data:image/jpeg;base64,{base64.b64encode(img_bytes).decode()}"


def _safe(val, fmt="{}"):
    if val is None:
        return "-"
    return fmt.format(val)


def _pct_bar(pct: float, color: str) -> str:
    return f'''
    <div style="background:{BORDER};border-radius:4px;height:16px;width:100%;overflow:hidden;">
      <div style="background:{color};width:{pct}%;height:100%;border-radius:4px;"></div>
    </div>
    '''


def _stat_card(value: str, label_en: str, label_ar: str, color: str = PRIMARY) -> str:
    return f'''
    <div class="stat-card">
      <div class="stat-value" style="color:{color};">{value}</div>
      <div class="stat-label-en">{label_en}</div>
      <div class="stat-label-ar">{label_ar}</div>
    </div>
    '''


def _page_footer(report_id: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d")
    return f'''
    <div class="page-footer">
      <span>UrbanInsight — نظام تحليل المناطق الحضرية</span>
      <span>Report ID: {report_id} | {now}</span>
    </div>
    '''


# ═══════════════════════════════════════════════════════════
# Page Builders
# ═══════════════════════════════════════════════════════════

def _build_cover(data: dict, thumbnail_b64: Optional[str]) -> str:
    image_id = data.get("image_id", "")[:8].upper()
    buildings = data.get("buildings", [])
    density = data.get("density") or {}

    lat, lng = "-", "-"
    if buildings:
        first = buildings[0]
        if first.get("centroid_lat") and first.get("centroid_lng"):
            lat = f"{first['centroid_lat']:.4f}"
            lng = f"{first['centroid_lng']:.4f}"

    thumb_html = ""
    if thumbnail_b64:
        thumb_html = f'<img src="{thumbnail_b64}" class="cover-thumb" alt="Area thumbnail">'

    return f'''
    <div class="page cover-page">
      <div class="cover-header">
        <div class="logo">UrbanInsight</div>
        <div class="logo-ar">نظام تحليل المناطق الحضرية</div>
        <div class="divider"></div>
        <h1 class="cover-title">Urban Area Analysis Report</h1>
        <h2 class="cover-title-ar">تقرير تحليل المنطقة الحضرية</h2>
      </div>

      {thumb_html}

      <table class="info-table">
        <tr><th>Date / التاريخ</th><td>{datetime.now().strftime("%Y-%m-%d")}</td></tr>
        <tr><th>Coordinates / الإحداثيات</th><td>{lat}, {lng}</td></tr>
        <tr><th>Total Buildings / إجمالي المباني</th><td>{data.get("total_buildings", 0)}</td></tr>
        <tr><th>Avg Height / متوسط الارتفاع</th><td>{_safe(density.get("avg_height_m"), "{:.1f} m")}</td></tr>
        <tr><th>Report ID / رقم التقرير</th><td>{image_id}</td></tr>
      </table>

      <div class="watermark">رسمي — Official</div>
      {_page_footer(image_id)}
    </div>
    '''


def _build_summary(data: dict) -> str:
    ta = data.get("textual_analysis") or {}
    density = data.get("density") or {}

    far = density.get("far") or 0
    pop = density.get("population_estimate") or 0
    h = density.get("avg_height_m") or 0
    b_count = data.get("total_buildings", 0)

    summary = ta.get("executive_summary", "")
    if not summary:
        summary = (
            f"This urban area contains <strong>{b_count}</strong> buildings with an average height of "
            f"<strong>{h:.1f} m</strong> and an estimated population of <strong>{pop:,.0f}</strong>. "
            f"The Floor Area Ratio (FAR) is <strong>{far:.3f}</strong>, indicating moderate density."
        )

    return f'''
    <div class="page">
      <div class="section-header">
        <h2>Executive Summary</h2>
        <h3 class="ar">الملخص التنفيذي</h3>
        <div class="line"></div>
      </div>

      <p class="summary-text">{summary}</p>

      <div class="stats-grid">
        {_stat_card(f"{b_count:,}", "Buildings", "مبنى", PRIMARY)}
        {_stat_card(f"{h:.1f} m", "Avg Height", "متوسط الارتفاع", SECONDARY)}
        {_stat_card(f"{far:.3f}", "FAR", "نسبة الطوابق", ACCENT)}
        {_stat_card(f"{pop:,.0f}", "Est. Population", "السكان المقدّر", SUCCESS)}
      </div>

      {_page_footer(data.get("image_id", "")[:8].upper())}
    </div>
    '''


def _build_buildings(data: dict) -> str:
    buildings = data.get("buildings", [])
    density = data.get("density") or {}

    # Stats
    stats_rows = f'''
      <tr><td>Total Buildings / إجمالي المباني</td><td><strong>{data.get("total_buildings", 0)}</strong></td></tr>
      <tr><td>Avg. Floors / متوسط الطوابق</td><td><strong>{_safe(density.get("avg_floors"), "{:.1f}")}</strong></td></tr>
      <tr><td>Avg. Height / متوسط الارتفاع</td><td><strong>{_safe(density.get("avg_height_m"), "{:.1f} m")}</strong></td></tr>
      <tr><td>Total Floor Area / مساحة الطوابق</td><td><strong>{_safe(density.get("total_floor_area_m2"), "{:,.0f} m²")}</strong></td></tr>
    '''

    # Function distribution
    func_html = ""
    func_dist = density.get("function_distribution") or {}
    if func_dist:
        func_rows = ""
        total_f = sum(func_dist.values()) or 1
        for fn, count in sorted(func_dist.items(), key=lambda x: -x[1]):
            pct = count / total_f * 100
            func_rows += f'''
              <tr>
                <td>{fn.replace("_", " ").title()}</td>
                <td>{count}</td>
                <td>{pct:.1f}%</td>
                <td style="width:40%;">{_pct_bar(pct, SECONDARY)}</td>
              </tr>
            '''
        func_html = f'''
        <h4 style="margin-top:24px;">Function Distribution / توزيع الوظائف</h4>
        <table class="data-table">
          <thead>
            <tr><th>Function / الوظيفة</th><th>Count / العدد</th><th>%</th><th></th></tr>
          </thead>
          <tbody>{func_rows}</tbody>
        </table>
        '''

    # Top 10 buildings
    top_html = ""
    sorted_b = sorted(
        [b for b in buildings if b.get("footprint_area_m2")],
        key=lambda x: x["footprint_area_m2"], reverse=True
    )[:10]

    if sorted_b:
        rows = ""
        for i, b in enumerate(sorted_b, 1):
            rows += f'''
              <tr>
                <td>{i}</td>
                <td>{b.get("footprint_area_m2", 0):.0f}</td>
                <td>{_safe(b.get("height_m"), "{:.1f}")}</td>
                <td>{b.get("floors") or "-"}</td>
                <td>{(b.get("function") or "Unknown").replace("_", " ").title()}</td>
              </tr>
            '''
        top_html = f'''
        <h4 style="margin-top:24px;">Top Buildings by Area / أبرز المباني</h4>
        <table class="data-table compact">
          <thead>
            <tr>
              <th>#</th>
              <th>Area (m²) / المساحة</th>
              <th>Height (m) / الارتفاع</th>
              <th>Floors / الطوابق</th>
              <th>Function / الوظيفة</th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
        '''

    return f'''
    <div class="page">
      <div class="section-header">
        <h2>Building Analysis</h2>
        <h3 class="ar">تحليل المباني</h3>
        <div class="line"></div>
      </div>

      <table class="data-table" style="max-width:500px;">
        <tbody>{stats_rows}</tbody>
      </table>

      {func_html}
      {top_html}

      {_page_footer(data.get("image_id", "")[:8].upper())}
    </div>
    '''


def _build_landuse(data: dict) -> str:
    lu = data.get("land_use") or {}
    density = data.get("density") or {}
    ta = data.get("textual_analysis") or {}

    built = lu.get("built_percentage") or 0
    green = lu.get("green_percentage") or 0
    open_ = lu.get("open_percentage") or 0

    lu_rows = f'''
      <tr>
        <td><span class="dot" style="background:{PRIMARY};"></span> Built-up / المباني</td>
        <td><strong>{built:.1f}%</strong></td>
        <td>{_safe(lu.get("built_m2"), "{:,.0f} m²")}</td>
        <td>{_pct_bar(built, PRIMARY)}</td>
      </tr>
      <tr>
        <td><span class="dot" style="background:{SUCCESS};"></span> Green / الخضراء</td>
        <td><strong>{green:.1f}%</strong></td>
        <td>{_safe(lu.get("green_m2"), "{:,.0f} m²")}</td>
        <td>{_pct_bar(green, SUCCESS)}</td>
      </tr>
      <tr>
        <td><span class="dot" style="background:{SECONDARY};"></span> Open / المفتوحة</td>
        <td><strong>{open_:.1f}%</strong></td>
        <td>{_safe(lu.get("open_m2"), "{:,.0f} m²")}</td>
        <td>{_pct_bar(open_, SECONDARY)}</td>
      </tr>
    '''

    density_rows = f'''
      <tr><td>FAR (Floor Area Ratio)</td><td><strong>{_safe(density.get("far"), "{:.3f}")}</strong></td></tr>
      <tr><td>Total Floor Area</td><td><strong>{_safe(density.get("total_floor_area_m2"), "{:,.0f} m²")}</strong></td></tr>
      <tr><td>Population Estimate</td><td><strong>{_safe(density.get("population_estimate"), "{:,.0f}")}</strong></td></tr>
      <tr><td>Avg. Height</td><td><strong>{_safe(density.get("avg_height_m"), "{:.1f} m")}</strong></td></tr>
      <tr><td>Avg. Floors</td><td><strong>{_safe(density.get("avg_floors"), "{:.1f}")}</strong></td></tr>
    '''

    analysis_text = ta.get("land_use_analysis", "")
    analysis_html = f'''
    <div class="analysis-box">
      <h4>Analysis / التحليل</h4>
      <p>{analysis_text}</p>
    </div>
    ''' if analysis_text else ""

    return f'''
    <div class="page">
      <div class="section-header">
        <h2>Land Use & Density Analysis</h2>
        <h3 class="ar">تحليل استخدام الأرض والكثافة</h3>
        <div class="line"></div>
      </div>

      <h4>Land Use Distribution / توزيع استخدام الأرض</h4>
      <table class="data-table">
        <thead>
          <tr><th>Category / الفئة</th><th>%</th><th>Area / المساحة</th><th style="width:35%;"></th></tr>
        </thead>
        <tbody>{lu_rows}</tbody>
      </table>

      <h4 style="margin-top:24px;">Density Metrics / مؤشرات الكثافة</h4>
      <table class="data-table" style="max-width:500px;">
        <tbody>{density_rows}</tbody>
      </table>

      {analysis_html}

      {_page_footer(data.get("image_id", "")[:8].upper())}
    </div>
    '''


def _build_analysis(data: dict) -> str:
    ta = data.get("textual_analysis") or {}

    sections = []
    for title_en, title_ar, key in [
        ("Density Analysis", "تحليل الكثافة", "density_analysis"),
        ("Risks & Observations", "المخاطر والملاحظات", "risks_observations"),
        ("Recommendations", "التوصيات", "recommendations"),
    ]:
        text = ta.get(key, "")
        if text:
            sections.append(f'''
              <div class="analysis-section">
                <h4>{title_en}</h4>
                <h5 class="ar">{title_ar}</h5>
                <p>{text}</p>
              </div>
            ''')

    sections_html = "\n".join(sections) if sections else "<p>No additional analysis available.</p>"

    return f'''
    <div class="page">
      <div class="section-header">
        <h2>Analysis & Recommendations</h2>
        <h3 class="ar">التحليل والتوصيات</h3>
        <div class="line"></div>
      </div>

      {sections_html}

      {_page_footer(data.get("image_id", "")[:8].upper())}
    </div>
    '''


# ═══════════════════════════════════════════════════════════
# Main Entry
# ═══════════════════════════════════════════════════════════

def build_html(data: dict, thumbnail_bytes: Optional[bytes] = None) -> str:
    """
    يبني HTML كامل للتقرير.
    """
    thumbnail_b64 = _b64_image(thumbnail_bytes)

    pages = [
        _build_cover(data, thumbnail_b64),
        _build_summary(data),
        _build_buildings(data),
        _build_landuse(data),
        _build_analysis(data),
    ]

    body = "\n".join(pages)

    return f'''<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8">
  <title>UrbanInsight Report</title>
  <link href="https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
  <style>
    /* ── Base ── */
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
      font-family: 'Inter', 'Amiri', 'Segoe UI', sans-serif;
      color: {TEXT_DARK};
      line-height: 1.6;
      background: #fff;
    }}
    .ar {{ font-family: 'Amiri', serif; direction: rtl; }}

    /* ── Page Setup ── */
    @page {{
      size: A4;
      margin: 2cm 1.8cm;
    }}
    .page {{
      page-break-after: always;
      position: relative;
      min-height: 100vh;
      padding-bottom: 40px;
    }}
    .page:last-child {{ page-break-after: auto; }}

    /* ── Cover ── */
    .cover-page {{
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding-top: 2cm;
    }}
    .logo {{
      font-size: 36px;
      font-weight: 700;
      color: {PRIMARY};
      letter-spacing: -1px;
    }}
    .logo-ar {{
      font-family: 'Amiri', serif;
      font-size: 22px;
      color: {PRIMARY};
      margin-top: 4px;
    }}
    .divider {{
      width: 80px;
      height: 3px;
      background: {ACCENT};
      margin: 16px auto;
      border-radius: 2px;
    }}
    .cover-title {{
      font-size: 18px;
      font-weight: 600;
      color: {SECONDARY};
      margin-top: 8px;
    }}
    .cover-title-ar {{
      font-family: 'Amiri', serif;
      font-size: 20px;
      color: {SECONDARY};
      margin-top: 4px;
    }}
    .cover-thumb {{
      max-width: 320px;
      max-height: 320px;
      object-fit: cover;
      border-radius: 8px;
      box-shadow: 0 4px 20px rgba(0,0,0,0.12);
      margin: 24px 0;
      border: 1px solid {BORDER};
    }}
    .info-table {{
      width: 100%;
      max-width: 480px;
      border-collapse: collapse;
      margin-top: 16px;
      font-size: 13px;
    }}
    .info-table th {{
      background: {BG_LIGHT};
      color: {PRIMARY};
      font-weight: 600;
      text-align: left;
      padding: 10px 14px;
      border: 1px solid {BORDER};
      width: 55%;
    }}
    .info-table td {{
      padding: 10px 14px;
      border: 1px solid {BORDER};
      text-align: center;
      font-weight: 600;
    }}
    .info-table tr:nth-child(even) {{ background: #fafafa; }}

    .watermark {{
      position: absolute;
      bottom: 60px;
      right: 0;
      left: 0;
      text-align: center;
      font-size: 11px;
      color: {TEXT_GRAY};
      letter-spacing: 2px;
      text-transform: uppercase;
      opacity: 0.6;
      border-top: 1px solid {BORDER};
      padding-top: 8px;
    }}

    /* ── Section Header ── */
    .section-header {{
      margin-bottom: 20px;
      border-bottom: 2px solid {PRIMARY};
      padding-bottom: 8px;
    }}
    .section-header h2 {{
      font-size: 20px;
      font-weight: 700;
      color: {PRIMARY};
    }}
    .section-header h3 {{
      font-size: 16px;
      color: {SECONDARY};
      margin-top: 2px;
    }}
    .line {{
      width: 40px;
      height: 3px;
      background: {ACCENT};
      margin-top: 8px;
      border-radius: 2px;
    }}

    /* ── Summary ── */
    .summary-text {{
      font-size: 14px;
      line-height: 1.8;
      color: {TEXT_DARK};
      margin-bottom: 24px;
      text-align: justify;
    }}

    /* ── Stats Grid ── */
    .stats-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
      margin-top: 20px;
    }}
    .stat-card {{
      background: {BG_LIGHT};
      border: 1px solid {BORDER};
      border-radius: 8px;
      padding: 16px 8px;
      text-align: center;
    }}
    .stat-value {{
      font-size: 26px;
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .stat-label-en {{
      font-size: 11px;
      color: {TEXT_GRAY};
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    .stat-label-ar {{
      font-family: 'Amiri', serif;
      font-size: 12px;
      color: {TEXT_GRAY};
      margin-top: 2px;
    }}

    /* ── Tables ── */
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      margin-top: 8px;
    }}
    .data-table th {{
      background: {PRIMARY};
      color: #fff;
      font-weight: 600;
      padding: 10px 12px;
      text-align: left;
    }}
    .data-table td {{
      padding: 10px 12px;
      border-bottom: 1px solid {BORDER};
    }}
    .data-table tr:nth-child(even) {{ background: {BG_LIGHT}; }}
    .data-table.compact td {{ padding: 7px 10px; font-size: 11px; }}
    .data-table.compact th {{ padding: 8px 10px; font-size: 11px; }}

    .dot {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-left: 8px;
    }}

    /* ── Analysis Box ── */
    .analysis-box {{
      background: {BG_LIGHT};
      border-right: 4px solid {ACCENT};
      padding: 16px 20px;
      margin-top: 20px;
      border-radius: 0 6px 6px 0;
    }}
    .analysis-box h4 {{
      color: {PRIMARY};
      margin-bottom: 8px;
      font-size: 14px;
    }}
    .analysis-section {{
      margin-bottom: 20px;
    }}
    .analysis-section h4 {{
      color: {PRIMARY};
      font-size: 15px;
      margin-bottom: 2px;
    }}
    .analysis-section h5 {{
      color: {SECONDARY};
      font-size: 13px;
      margin-bottom: 8px;
    }}
    .analysis-section p {{
      font-size: 13px;
      line-height: 1.7;
      color: #2d3748;
      text-align: justify;
    }}

    /* ── Footer ── */
    .page-footer {{
      position: absolute;
      bottom: 0;
      left: 0;
      right: 0;
      display: flex;
      justify-content: space-between;
      font-size: 9px;
      color: {TEXT_GRAY};
      border-top: 1px solid {BORDER};
      padding-top: 8px;
    }}

    /* ── Print tweaks ── */
    @media print {{
      body {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    }}
  </style>
</head>
<body>
{body}
</body>
</html>'''