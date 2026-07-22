# =============================================================
# config.py — ml/OSM settings (backend context: no rendering
# settings here — this module never draws an image in the
# backend, so IMAGE_PATH / DX / DY / CLASS_COLORS / DOT_RADIUS /
# LEGEND_WIDTH from the standalone dev project are intentionally
# left out. Add them back only if you reuse renderer.py here too.)
# =============================================================

# ----- POI-based enrichment for buildings with no functional tags -----
# When a building classifies as 'unknown' (e.g. building=yes and nothing
# else), look for the nearest standalone OSM point (amenity/shop/office/...)
# within POI_MATCH_RADIUS_M meters and borrow its tags. This is a spatial
# approximation (nearest point, not true point-in-polygon) since only
# building centroids are kept, not full footprint geometry.
ENABLE_POI_ENRICHMENT = True
POI_MATCH_RADIUS_M    = 30

# ----- Statistical fallback for whatever is STILL unknown after that -----
# NOT derived from OSM data or any nearby evidence — a labeled assumption,
# clearly separated (own class name, own CSV/JSON source field) from
# anything tag-based or POI-matched.
ENABLE_STATISTICAL_FALLBACK = True
STATISTICAL_FALLBACK_CLASS  = "residential_assumed"
