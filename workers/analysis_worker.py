from celery import Celery
import asyncio
import os
import logging
import sys
from config import get_app_config

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

cfg = get_app_config()

REDIS_URL = cfg.redis_url

celery_app = Celery(
    "urbaninsight",
    broker=REDIS_URL,
    backend=REDIS_URL
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1  # مشان ما يحمل أكثر من task وحدة بنفس الوقت
)


@celery_app.task(bind=True, max_retries=3, default_retry_delay=60)
def process_image_task(self, image_id: str):
    """
    Background task لتحليل الصورة
    بيتشغل بشكل async عبر Celery + Redis
    """
    try:
        from api.services.run_pipeline import process_image
        asyncio.run(process_image(image_id))
    except Exception as e:
        logger.error(f"process_image_task error: {e}")
        raise self.retry(exc=e)


@celery_app.task(bind=True, max_retries=3, default_retry_delay=30)
def generate_report_task(self, report_id: str, image_id: str):
    """
    Background task لتوليد PDF
    """
    try:
        from api.services.report_gen import generate_pdf
        asyncio.run(generate_pdf(report_id, image_id))
    except Exception as e:
        print(f"⚠️ generate_report_task error: {str(e)}")
        raise self.retry(exc=e)