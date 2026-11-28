"""Geometry helpers: great-circle distance, distance to the event box, ERA5 grid cell."""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0088
ERA5_DEG = 0.25              # ERA5 hourly grid spacing (degrees)


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlmb = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def bbox_distance_km(lon: float, lat: float, bbox: list | None) -> tuple[bool, float | None]:
    """(inside, km to the box; 0 inside). ``bbox`` = [min_lon, min_lat, max_lon, max_lat]; None -> (False, None)."""
    if not bbox:
        return False, None
    x0, y0, x1, y1 = bbox
    if x0 <= lon <= x1 and y0 <= lat <= y1:
        return True, 0.0
    cx, cy = min(max(lon, x0), x1), min(max(lat, y0), y1)
    return False, haversine_km(lon, lat, cx, cy)


def era5_cell(lat: float, lon: float) -> list[int]:
    """ERA5 grid cell [i, j] nearest to (lat, lon). Two places in one cell get the same hourly series, so
    the tie pass and the merge both use this key. Cell centres are assumed at multiples of ERA5_DEG
    (not checked against the Earth Engine asset)."""
    return [round(lat / ERA5_DEG), round(lon / ERA5_DEG)]
