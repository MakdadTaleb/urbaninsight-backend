# api/services/report_pdf.py
"""
يحول HTML إلى PDF باستخدام Playwright (sync mode للتوافق مع Windows)
"""

import asyncio
import logging
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

from playwright.sync_api import sync_playwright
from report.report_html import build_html


logger = logging.getLogger(__name__)

# ThreadPool عشان نشتغل sync_playwright داخل async function بدون ما نعلق الـ event loop
_pdf_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pdfgen")


async def generate_pdf(data: dict, thumbnail_bytes: Optional[bytes] = None) -> bytes:
    """
    يولّد PDF من بيانات التحليل.
    يرجع bytes.
    """
    html = build_html(data, thumbnail_bytes)

    def _render_sync() -> bytes:
        """الشغل الفعلي بـ sync mode"""
        with sync_playwright() as p:
            browser = p.chromium.launch()
            with browser:
                page = browser.new_page()
                
                # نحط المحتوى وننتظر لحد ما يستقر (networkidle)
                page.set_content(html)
                page.wait_for_load_state("networkidle")

                pdf_bytes = page.pdf(
                    format="A4",
                    margin={
                        "top":    "2cm",
                        "bottom": "2.2cm",
                        "left":   "1.8cm",
                        "right":  "1.8cm",
                    },
                    print_background=True,
                    display_header_footer=False,
                )
                
                return pdf_bytes

    # نشغل الـ sync code بـ thread منفصل عشان ما نعلق الـ async event loop
    loop = asyncio.get_running_loop()
    pdf_bytes = await loop.run_in_executor(_pdf_executor, _render_sync)

    logger.info(f"PDF generated via Playwright: {len(pdf_bytes)/1024:.1f}KB")
    return pdf_bytes