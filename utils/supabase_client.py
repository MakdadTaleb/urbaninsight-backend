import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

from config import get_app_config
cfg = get_app_config()

SUPABASE_KEY = cfg.supabase_service_key

if not cfg.supabase_url or not SUPABASE_KEY:
    raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in .env")

supabase: Client = create_client(cfg.supabase_url, SUPABASE_KEY)