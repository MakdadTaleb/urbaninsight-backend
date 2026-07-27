# api/services/report_pdf.py
"""
يحول HTML إلى PDF باستخدام Playwright
"""

import asyncio
import logging
from typing import Optional

from playwright.async_api import async_playwright
from report.report_html import build_html


logger = logging.getLogger(__name__)


async def generate_pdf(data: dict, thumbnail_bytes: Optional[bytes] = None) -> bytes:
    """
    يولّد PDF من بيانات التحليل.
    يرجع bytes.
    """
    html = build_html(data, thumbnail_bytes)

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()

        await page.set_content(html, wait_until="networkidle")

        pdf_bytes = await page.pdf(
            format="A4",
            margin={
                "top":    "2cm",
                "bottom": "2.2cm",
                "left":   "1.8cm",
                "right":  "1.8cm",
            },
            print_background=True,
            display_header_footer=False,  # نستخدم footer مخصص في HTML
        )

        await browser.close()

    logger.info(f"PDF generated via Playwright: {len(pdf_bytes)/1024:.1f}KB")
    return pdf_bytes