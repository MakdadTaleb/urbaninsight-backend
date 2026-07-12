import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Optional
from pysolar.solar import get_altitude, get_azimuth
import rasterio.transform as rt

logger = logging.getLogger(__name__)

# ============================================================
# Timestamp tag names — fuzzy search
# نبحث عن أي tag يحتوي هذه الكلمات
# ============================================================
_TIME_KEYWORDS = ["time", "date", "acqui", "capture", "imaging", "collect"]


# ============================================================
# extract_solar() — تُستدعى من validate_geotiff()
# ============================================================

def extract_solar(src) -> dict:
    """
    يحاول استخراج sun_azimuth و sun_elevation من GeoTIFF مفتوح.

    """
    result = {
        "sun_azimuth":  None,
        "sun_elevation": None,
        "captured_at":  None,
        "lat":          None,
        "lng":          None,
    }

    # استخراج lat/lng من مركز الصورة 
    lat, lng = _get_image_center_latlon(src)

    if lat is None:
        logger.warning("extract_solar: could not compute image center — HITL will be triggered")
        return result
    
    result["lng"] = round(lng, 6)
    result["lat"] = round(lat, 6)

    # البحث عن timestamp في TIFF tags
    tags = src.tags()
    timestamp = _extract_timestamp_from_tags(tags)

    if timestamp is None:
        logger.info("extract_solar: no timestamp found in TIFF tags — HITL will be triggered")
        return result

    result["captured_at"] = timestamp.isoformat()

    
    # حساب solar angles بـ pysolar 
    try:

        sun_elevation = get_altitude(lat, lng, timestamp)
        sun_azimuth   = get_azimuth(lat, lng, timestamp)

        # تحقق من أن الشمس فوق الأفق
        if sun_elevation <= 0:
            logger.warning(
                f"extract_solar: sun below horizon (elevation={sun_elevation:.1f}°) "
                "— image may be taken at night or polar region"
            )
            # نرجع الـ timestamp لكن بدون angles → HITL
            return result

        result["sun_azimuth"]   = round(sun_azimuth, 4)
        result["sun_elevation"] = round(sun_elevation, 4)
   

        logger.info(
            f"extract_solar: azimuth={sun_azimuth:.1f}°, "
            f"elevation={sun_elevation:.1f}°, center=({lat:.4f}, {lng:.4f})"
        )

    except ImportError:
        logger.error("extract_solar: pysolar is not installed — run: pip install pysolar")
    except Exception as e:
        logger.error(f"extract_solar: pysolar error — {e}")

    return result


# ============================================================
# HITL Option A — parse xml/json metadata
# ============================================================

def parse_xml_metadata(xml_contents: bytes) -> Optional[dict]:
    """
    يستخرج sun_azimuth و sun_elevation من ملف XML أو IMD.
    يدعم: WorldView IMD, Pleiades DIM, SPOT DIM, أي XML عام.

    يرجع dict أو None لو ما وجد شيئاً مفيداً.
    """
    try:
        text = xml_contents.decode("utf-8", errors="replace")

        # محاولة WorldView IMD (key = value)
        result = _parse_imd_text(text)
        if result:
            return result

        # محاولة XML
        try:
            root = ET.fromstring(xml_contents)
            result = _parse_xml_tree(root)
            if result:
                return result
        except ET.ParseError:
            pass

        logger.warning("parse_xml_metadata: no solar data found in file")
        return None

    except Exception as e:
        logger.error(f"parse_xml_metadata error: {e}")
        return None


def parse_json_metadata(json_contents: bytes) -> Optional[dict]:
    """
    يستخرج sun_azimuth و sun_elevation من ملف JSON.
    أولاً: يحاول S-EO format مباشرة.
    ثانياً: fuzzy search على أي key يشير للشمس.
    ثالثاً: يبحث عن timestamp لو ما وجد angles.
    """
    try:
        import json
        data = json.loads(json_contents.decode("utf-8"))

        result = {
            "sun_azimuth":  None,
            "sun_elevation": None,
            "captured_at":  None,
        }

        # ── 1. S-EO format مباشرة ─────────────────────────────────────
        if "sun_azimuth" in data and "sun_elevation" in data:
            try:
                result["sun_azimuth"]   = float(data["sun_azimuth"])
                result["sun_elevation"] = float(data["sun_elevation"])
                result["captured_at"]   = data.get("acquisition_date")
                return result
            except (ValueError, TypeError):
                pass

        # ── 2. fuzzy search على كل الـ keys ──────────────────────────
        found = False
        for key, val in _flatten_json(data).items():
            key_clean = key.lower().replace("_", "").replace(" ", "")

            if ("sun" in key_clean or "solar" in key_clean) and "az" in key_clean:
                try:
                    result["sun_azimuth"] = float(val)
                    found = True
                except (ValueError, TypeError):
                    pass

            elif ("sun" in key_clean or "solar" in key_clean) and ("el" in key_clean or "alt" in key_clean):
                try:
                    result["sun_elevation"] = float(val)
                    found = True
                except (ValueError, TypeError):
                    pass

            elif any(kw in key_clean for kw in _TIME_KEYWORDS) and result["captured_at"] is None:
                result["captured_at"] = str(val)

        return result if (found or result["captured_at"]) else None

    except Exception as e:
        logger.error(f"parse_json_metadata error: {e}")
        return None


def _flatten_json(data: dict, prefix: str = "") -> dict:
    """
    يحوّل JSON متداخل لـ dict مسطح.
    {"a": {"b": 1}} → {"a.b": 1}
    """
    result = {}
    for key, val in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            result.update(_flatten_json(val, full_key))
        elif not isinstance(val, (list,)):
            result[full_key] = val
    return result
    
# ============================================================
# HITL Option B — validate_manual_metadata()
# ============================================================

def validate_manual_metadata(data: dict) -> Optional[dict]:
    """
    يتحقق من صحة البيانات التي أدخلها المستخدم يدوياً.

    المدخلات:
        - sun_azimuth   (float): 0–360 درجة
        - sun_elevation (float): 0–90 درجة
        - captured_at   (str, optional)

    يرجع dict منظّف أو None لو القيم خارج النطاق.
    """
    try:
        azimuth   = float(data.get("sun_azimuth", -1))
        elevation = float(data.get("sun_elevation", -1))

        if not (0 <= azimuth <= 360):
            logger.warning(f"validate_manual_metadata: azimuth={azimuth} out of range [0, 360]")
            return None

        if not (0 < elevation <= 90):
            logger.warning(f"validate_manual_metadata: elevation={elevation} out of range (0, 90]")
            return None

        captured_at = data.get("captured_at")
        if captured_at:
            try:
                datetime.fromisoformat(str(captured_at))
            except ValueError:
                captured_at = None

        return {
            "sun_azimuth":     azimuth,
            "sun_elevation":   elevation,
            "captured_at":     captured_at,
            "solar_available": True,
        }

    except (TypeError, ValueError) as e:
        logger.warning(f"validate_manual_metadata: invalid values — {e}")
        return None


# ============================================================
# Private helpers
# ============================================================

def _extract_timestamp_from_tags(tags: dict) -> Optional[datetime]:
    """
    يبحث في TIFF tags عن timestamp بـ fuzzy search.
    يبحث عن أي key يحتوي كلمة تشير للوقت بغض النظر عن الاسم الدقيق.
    يرجع datetime object أو None.
    """
    candidates = []

    for key, val in tags.items():
        key_lower = key.lower().replace("_", "").replace(" ", "")
        if any(kw in key_lower for kw in _TIME_KEYWORDS):
            candidates.append((key, val))

    for key, val in candidates:
        parsed = _parse_datetime_string(str(val))
        if parsed:
            logger.info(f"extract_solar: found timestamp in tag '{key}' = '{val}'")
            return parsed

    return None


def _parse_datetime_string(s: str) -> Optional[datetime]:
    """
    يحاول parse string كـ datetime بصيغ مختلفة.
    يرجع datetime timezone-aware أو None.
    """
    # صيغ شائعة في الصور التجارية
    formats = [
        "%Y-%m-%dT%H:%M:%S",        # 2023-04-15T10:30:00
        "%Y-%m-%dT%H:%M:%SZ",       # 2023-04-15T10:30:00Z
        "%Y-%m-%dT%H:%M:%S.%f",     # 2023-04-15T10:30:00.123456
        "%Y-%m-%dT%H:%M:%S.%fZ",    # 2023-04-15T10:30:00.123456Z
        "%Y:%m:%d %H:%M:%S",        # 2023:04:15 10:30:00  (EXIF format)
        "%Y-%m-%d %H:%M:%S",        # 2023-04-15 10:30:00
        "%Y%m%d%H%M%S",             # 20230415103000
    ]

    s = s.strip()

    for fmt in formats:
        try:
            dt = datetime.strptime(s, fmt)
            # pysolar يحتاج timezone-aware datetime
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    return None


def _get_image_center_latlon(src) -> tuple:
    """
    يحسب lat/lng لمركز الصورة من الـ affine transform.
    يرجع (lat, lng) أو (None, None) لو فشل.
    """
    try:

        # مركز الصورة بالبكسل
        center_px = src.width  / 2
        center_py = src.height / 2

        # تحويل لـ geographic coordinates
        lon, lat = rt.xy(src.transform, center_py, center_px)

        # لو CRS مش geographic نحوّل
        if src.crs and not src.crs.is_geographic:
            from pyproj import Transformer
            transformer = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
            lon, lat = transformer.transform(lon, lat)

        return float(lat), float(lon)

    except Exception as e:
        logger.error(f"_get_image_center_latlon error: {e}")
        return None, None


def _parse_imd_text(text: str) -> Optional[dict]:
    """يحلل ملف WorldView IMD (key = value format)."""
    result = {"sun_azimuth": None, "sun_elevation": None, "captured_at": None}
    found = False

    for line in text.splitlines():
        line = line.strip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip().upper().replace(" ", "").replace("_", "")
        val = val.strip().strip(";").strip('"')

        if key in ("SUNAZ", "SUNAZIMUTH"):
            try:
                result["sun_azimuth"] = float(val)
                found = True
            except ValueError:
                pass
        elif key in ("SUNEL", "SUNELEVATION"):
            try:
                result["sun_elevation"] = float(val)
                found = True
            except ValueError:
                pass
        elif any(kw in key.lower() for kw in _TIME_KEYWORDS):
            if result["captured_at"] is None:
                result["captured_at"] = val

    return result if found else None


def _parse_xml_tree(root: ET.Element) -> Optional[dict]:
    """يبحث في XML tree عن solar angles بـ fuzzy search على أسماء الـ tags."""
    result = {"sun_azimuth": None, "sun_elevation": None, "captured_at": None}
    found = False

    for elem in root.iter():
        # إزالة namespace
        tag = elem.tag.split("}")[-1].lower().replace("_", "").replace(" ", "")
        val = (elem.text or "").strip()
        if not val:
            continue

        # Azimuth — أي tag يحتوي "sun" أو "solar" + "az"
        if ("sun" in tag or "solar" in tag) and "az" in tag:
            try:
                result["sun_azimuth"] = float(val)
                found = True
            except ValueError:
                pass

        # Elevation — أي tag يحتوي "sun" أو "solar" + "el" أو "alt"
        elif ("sun" in tag or "solar" in tag) and ("el" in tag or "alt" in tag):
            try:
                result["sun_elevation"] = float(val)
                found = True
            except ValueError:
                pass

        # Timestamp
        elif any(kw in tag for kw in _TIME_KEYWORDS):
            if result["captured_at"] is None:
                result["captured_at"] = val

    return result if found else None