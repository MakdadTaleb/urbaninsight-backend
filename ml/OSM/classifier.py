# =============================================================
# classifier.py  —  Building classification logic
# All classification decisions live here.
# To add a new rule: edit maps.py, not this file.
# =============================================================

from .maps import (
    BUILDING_TYPE_MAP, AMENITY_MAP, HEALTHCARE_MAP, LEISURE_MAP,
    TOURISM_MAP, MILITARY_MAP, OFFICE_MAP, RAILWAY_MAP,
    PUBLIC_TRANSPORT_MAP, LANDUSE_MAP, KEYWORDS_EN, KEYWORDS_AR,
)


# Ordered list of (tag_key, mapping) for functional tags
_FUNCTIONAL_TAGS = [
    ("amenity",          AMENITY_MAP),
    ("healthcare",       HEALTHCARE_MAP),
    ("leisure",          LEISURE_MAP),
    ("tourism",          TOURISM_MAP),
    ("military",         MILITARY_MAP),
    ("office",           OFFICE_MAP),
    ("railway",          RAILWAY_MAP),
    ("public_transport", PUBLIC_TRANSPORT_MAP),
    ("landuse",          LANDUSE_MAP),
]

# Name fields searched in order for keyword matching
_NAME_FIELDS = [
    "name:en", "name", "addr:housename:en",
    "addr:housename", "description", "alt_name",
]


def classify_building(tags: dict) -> tuple[str, str]:
    """
    Returns (class, reason).

    Priority:
      1.  building=<specific value>
      2.  amenity / healthcare / leisure / tourism / military /
          office / railway / public_transport / landuse
      3.  shop= (any value → commercial)
      4.  English keywords in name fields
      5.  Arabic keywords in name fields  (ordered list)
      6.  Fallback → 'unknown'
    """
    if not tags:
        return "unknown", "no tags"

    def _lookup(tag_key: str, mapping: dict):
        v = tags.get(tag_key, "").strip().lower()
        if v and v in mapping:
            return mapping[v], f"{tag_key}={v}"
        return None, None

    # 1. building=
    bval = tags.get("building", "").strip().lower()
    if bval and bval != "yes":
        cls = BUILDING_TYPE_MAP.get(bval)
        if cls:
            return cls, f"building={bval}"
        return f"building_{bval}", f"building={bval} (unmapped)"

    # 2. functional tags
    for tag_key, mapping in _FUNCTIONAL_TAGS:
        cls, reason = _lookup(tag_key, mapping)
        if cls:
            return cls, reason

    # 3. shop= any value → commercial
    if tags.get("shop"):
        return "commercial", f"shop={tags['shop']}"

    # 4 & 5. keywords in name fields
    for field in _NAME_FIELDS:
        val = tags.get(field, "")
        if not val:
            continue
        val_lower = val.lower()

        # English (dict — order doesn't matter for EN)
        for kw, cls in KEYWORDS_EN.items():
            if kw in val_lower:
                return cls, f"{field} contains '{kw}'"

        # Arabic (list — most-specific phrases first)
        for kw, cls in KEYWORDS_AR:
            if kw in val:
                return cls, f"{field} contains '{kw}'"

    return "unknown", "no identifiable function"


def apply_statistical_default(cls: str, reason: str,
                              fallback_class: str) -> tuple[str, str]:
    """
    Last-resort layer — only fires when cls is still 'unknown' after
    classify_building() (which already includes any POI-borrowed tags
    from poi_matcher.py). NOT derived from any OSM data or nearby
    evidence: a labeled statistical assumption, not a classification.
    fallback_class should be a name distinct from real classes (e.g.
    'residential_assumed') so it stays visually/analytically separable
    from tag-based or POI-matched results.
    """
    if cls != "unknown":
        return cls, reason
    return fallback_class, f"{fallback_class} — statistical default (no tags, no nearby POI match)"


def detect_granularity(tags: dict, cls: str) -> str:
    """
    Refines 'residential' into:
      - 'residential'      → full building (has a name, no unit number)
      - 'residential_unit' → individual flat/house (has addr:housenumber, no building name)

    All other classes pass through unchanged.
    """
    if cls != "residential":
        return cls

    has_unit_number = bool(tags.get("addr:housenumber"))
    has_bld_name    = bool(
        tags.get("name") or tags.get("name:en")
        or tags.get("addr:housename") or tags.get("addr:housename:en")
    )

    if has_unit_number and not has_bld_name:
        return "residential_unit"

    return "residential"


def get_display_label(tags: dict, cls: str) -> str:
    """
    Returns the text drawn on the image next to each dot.

    Rules:
      - residential_unit → fixed text 'residential unit'
      - residential      → fixed text 'building'
      - other known cls  → the class name itself
      - unknown          → best available name / address from tags,
                           fallback to 'unknown'
    """
    if cls == "residential_unit":
        return "residential unit"

    if cls == "residential":
        return "building"

    if cls != "unknown":
        return cls

    # unknown: try to find any meaningful name
    candidates = [
        tags.get("name:en"),
        tags.get("addr:housename:en"),
        tags.get("name"),
        tags.get("addr:housename"),
        tags.get("alt_name"),
    ]

    housenumber = tags.get("addr:housenumber", "")
    street      = tags.get("addr:street", "")
    if housenumber and street:
        candidates.append(f"#{housenumber} {street[:18]}")
    elif tags.get("ref"):
        candidates.append(f"Block {tags['ref']}")
    elif housenumber:
        candidates.append(f"#{housenumber}")

    for c in candidates:
        if c and c.strip():
            c = c.strip()
            return (c[:28] + "…") if len(c) > 28 else c

    return "unknown"