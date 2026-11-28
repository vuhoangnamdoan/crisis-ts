"""Real shapes for area sites (tier B): counties, districts, islands.

The kind of shape follows the GeoNames feature code of the chosen row (``levels.outline_kind``).
- Counties and districts (A.ADM2, A.ADM3): geoBoundaries gbOpen ADM2, then ADM3, simplified GeoJSON, CC BY 4.0
  (https://www.geoboundaries.org). The polygon must contain the GeoNames point and its name must match.
- Islands (T.ISL...): the OpenStreetMap polygon from Nominatim (GeoNames has no island shapes).
- No shape -> None. The caller drops the site (``no_shape``); a centroid is never used.

Each found shape is written to ``outputs/shapes/<site_id>.geojson`` for the weather step.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import requests
from rapidfuzz import fuzz
from shapely.geometry import Point, mapping, shape
from shapely.strtree import STRtree

from ..levels import outline_kind
from ..records import Candidate
from ..store import OUTPUTS_DIR, load_config
from .download import RAW_DIR, Manifest, USER_AGENT, fetch
from .gazetteer import norm_name, stripped_admin
from .nominatim import Nominatim

API = "https://www.geoboundaries.org/api/current/gbOpen/{iso3}/{adm}/"
GB_DIR = RAW_DIR / "geoboundaries"
SHAPES_DIR = OUTPUTS_DIR / "shapes"
ISLAND_TYPES = {"island", "islet", "archipelago"}


def download(iso3: str, adm: str, gb_dir: Path = GB_DIR, manifest: Manifest | None = None,
             force: bool = False) -> Path | None:
    """Fetch the simplified GeoJSON of one (country, level). Returns None if geoBoundaries has no such layer."""
    dest = Path(gb_dir) / f"{iso3}_{adm}.geojson"
    if dest.exists() and not force:
        return dest
    r = requests.get(API.format(iso3=iso3, adm=adm), timeout=60, headers={"User-Agent": USER_AGENT})
    if r.status_code == 404:
        return None
    r.raise_for_status()
    meta = r.json()
    url = meta.get("simplifiedGeometryGeoJSON") or meta.get("gjDownloadURL")
    if not url:
        return None
    return fetch(url, dest, manifest, force, boundary_build_date=meta.get("buildDate", ""),
                 boundary_source=meta.get("boundarySource", ""), boundary_license=meta.get("boundaryLicense", ""))


def safe_id(site_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", site_id)


class Boundaries:
    def __init__(self, gb_dir: Path = GB_DIR, shapes_dir: Path = SHAPES_DIR,
                 nominatim: Nominatim | None = None, thresholds: dict | None = None):
        self.gb_dir = Path(gb_dir)
        self.shapes_dir = Path(shapes_dir)
        self.nominatim = nominatim
        t = (thresholds or load_config("thresholds.yaml"))["boundaries"]
        self.name_min = float(t["name_match_min"])
        self._layers: dict[tuple[str, str], tuple] = {}

    def _layer(self, iso3: str, adm: str):
        key = (iso3, adm)
        if key not in self._layers:
            path = self.gb_dir / f"{iso3}_{adm}.geojson"
            if not path.exists():
                self._layers[key] = ([], [], None)
            else:
                feats = json.loads(path.read_text())["features"]
                geoms = [shape(f["geometry"]) for f in feats]
                names = [str(f["properties"].get("shapeName", "")) for f in feats]
                self._layers[key] = (geoms, names, STRtree(geoms))
        return self._layers[key]

    def _name_score(self, a: str, b: str) -> float:
        na, nb = norm_name(a), norm_name(b)
        na, nb = stripped_admin(na) or na, stripped_admin(nb) or nb
        return fuzz.token_set_ratio(na, nb)

    def _admin_shape(self, cand: Candidate, iso3: str, levels_try: tuple[str, ...]):
        pt = Point(cand.lon, cand.lat)
        for adm in levels_try:
            geoms, names, tree = self._layer(iso3, adm)
            if tree is None:
                continue
            best = None
            for i in tree.query(pt, predicate="intersects"):
                score = self._name_score(cand.name, names[i])
                if score >= self.name_min and (best is None or score > best[0]):
                    best = (score, i)
            if best:
                return geoms[best[1]], f"geoboundaries:{iso3}_{adm}:{names[best[1]]}"
        return None, None

    def _osm_shape(self, cand: Candidate):
        if self.nominatim is None:
            return None, None
        results = self.nominatim.search(cand.name, [cand.country_code] if cand.country_code else [])
        pt = Point(cand.lon, cand.lat)
        for r in results:
            gj = r.get("geojson")
            if not gj or gj.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            g = shape(gj)
            if r.get("type") in ISLAND_TYPES and (g.contains(pt) or g.distance(pt) < 0.05):     # ~5 km tolerance
                return g, f"osm:{r['osm_type'][0].upper()}{r['osm_id']}"
        return None, None

    def shape_for(self, cand: Candidate, iso3: str | None) -> tuple[dict | None, str | None]:
        """Return (GeoJSON geometry, source description) or (None, None)."""
        geom, src = None, None
        kind = outline_kind(cand.feature_code)
        if kind == "admin" and iso3:
            geom, src = self._admin_shape(cand, iso3, ("ADM2", "ADM3"))
        elif kind == "island":
            geom, src = self._osm_shape(cand)
        return (mapping(geom), src) if geom is not None else (None, None)

    def save(self, site_id: str, geometry: dict, source: str) -> str:
        """Write the shape; return its path."""
        self.shapes_dir.mkdir(parents=True, exist_ok=True)
        path = self.shapes_dir / f"{safe_id(site_id)}.geojson"
        path.write_text(json.dumps({"type": "Feature", "geometry": geometry,
                                    "properties": {"site_id": site_id, "source": source}}))
        return str(path)
