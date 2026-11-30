"""Gazetteer lookup: a place name (with optional state, county, country filters) -> the matching real places.

Source: GeoNames per-country dumps (https://download.geonames.org/export/dump/, CC BY 4.0), loaded into
SQLite by ``build``. Alternate names come from the ``alternatenames`` column of the country files.

Lookup order: exact name match (name, ascii) or alternate name (alt, stripped "X County") -> country filter
-> admin1 filter -> admin2 filter (ignored if it empties the list) -> level filter (ignored if it empties
the list: ``level_relaxed``). Rows are filters, not a ranking; they are returned largest population first.
"""

from __future__ import annotations

import io
import re
import sqlite3
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .. import levels as L
from ..cache import Cache
from ..geo import bbox_distance_km
from ..records import Candidate
from .download import RAW_DIR, Manifest, fetch

GEONAMES_URL = "https://download.geonames.org/export/dump/"
DB_PATH = RAW_DIR / "gazetteer.sqlite"
ADMIN_SUFFIXES = (" county", " parish", " district", " borough", " municipality", " census area")
MATCH_RANK = {"exact": 0, "alternate": 1}

_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def norm_name(s: str) -> str:
    """Lowercase, strip accents, punctuation to spaces, collapse spaces."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower().replace("&", " and ")
    s = _PUNCT.sub(" ", s.replace("_", " "))
    return _SPACE.sub(" ", s).strip()


def stripped_admin(name_norm: str) -> str | None:
    for suf in ADMIN_SUFFIXES:
        if name_norm.endswith(suf) and len(name_norm) > len(suf):
            return name_norm[: -len(suf)].strip()
    return None


# --------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------
_DDL = """
CREATE TABLE places (geonameid INTEGER PRIMARY KEY, name TEXT, asciiname TEXT, lat REAL, lon REAL,
                     fclass TEXT, fcode TEXT, cc TEXT, admin1 TEXT, admin2 TEXT, population INTEGER);
CREATE TABLE names (name_norm TEXT, geonameid INTEGER, kind TEXT, cc TEXT);
CREATE TABLE admin1 (code TEXT PRIMARY KEY, name TEXT);
CREATE TABLE admin2 (code TEXT PRIMARY KEY, name TEXT);
CREATE TABLE countries (iso2 TEXT PRIMARY KEY, iso3 TEXT, name TEXT);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def download_geonames(countries: list[str], raw_dir: Path = RAW_DIR, manifest: Manifest | None = None,
                      force: bool = False) -> Path:
    """Fetch the per-country dumps and the shared code files into ``raw_dir/geonames``."""
    gdir = Path(raw_dir) / "geonames"
    for name in ("admin1CodesASCII.txt", "admin2Codes.txt", "countryInfo.txt"):
        fetch(GEONAMES_URL + name, gdir / name, manifest, force)
    for cc in countries:
        fetch(f"{GEONAMES_URL}{cc.upper()}.zip", gdir / f"{cc.upper()}.zip", manifest, force)
    return gdir


def _read_codes(path: Path, ncols_min: int) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= ncols_min and not line.startswith("#"):
                out[parts[0]] = parts[1]
    return out


def build(countries: list[str], geonames_dir: Path, db_path: Path = DB_PATH) -> dict:
    """Build the SQLite gazetteer from downloaded GeoNames files. Returns row counts."""
    countries = sorted({c.upper() for c in countries})
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(_DDL)

    gdir = Path(geonames_dir)
    db.executemany("INSERT INTO admin1 VALUES (?,?)", _read_codes(gdir / "admin1CodesASCII.txt", 2).items())
    db.executemany("INSERT INTO admin2 VALUES (?,?)", _read_codes(gdir / "admin2Codes.txt", 2).items())
    rows = []
    with open(gdir / "countryInfo.txt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            rows.append((p[0], p[1], p[4]))
    db.executemany("INSERT INTO countries VALUES (?,?,?)", rows)

    counts = {}
    for cc in countries:
        with zipfile.ZipFile(gdir / f"{cc}.zip") as zf, zf.open(f"{cc}.txt") as raw:
            places, names = [], []
            for line in io.TextIOWrapper(raw, encoding="utf-8"):
                p = line.rstrip("\n").split("\t")
                if len(p) < 19:
                    continue
                gid = int(p[0])
                places.append((gid, p[1], p[2], float(p[4]), float(p[5]), p[6], p[7], p[8], p[10], p[11],
                               int(p[14] or 0)))
                seen = set()

                def add(text, kind):
                    n = norm_name(text)
                    if len(n) >= 2 and (n, kind) not in seen:
                        seen.add((n, kind))
                        names.append((n, gid, kind, cc))

                add(p[1], "name")
                add(p[2], "ascii")
                for alt in p[3].split(","):
                    if alt and not alt.startswith("http"):
                        add(alt, "alt")
                if p[6] == "A" and p[7] in ("ADM2", "ADM3"):
                    s = stripped_admin(norm_name(p[1]))
                    if s:
                        add(s, "stripped")
            db.executemany("INSERT INTO places VALUES (?,?,?,?,?,?,?,?,?,?,?)", places)
            db.executemany("INSERT INTO names VALUES (?,?,?,?)", names)
            counts[cc] = {"places": len(places), "names": len(names)}

    db.execute("CREATE INDEX names_norm ON names (name_norm)")
    db.execute("CREATE INDEX names_cc_kind ON names (cc, kind)")
    _add_nospace(db)
    built = datetime.now(timezone.utc).isoformat(timespec="seconds")
    db.executemany("INSERT INTO meta VALUES (?,?)",
                   [("built_at", built), ("countries", ",".join(countries))])
    db.commit()
    db.close()
    tmp.replace(db_path)
    return counts


def _add_nospace(db) -> None:
    """Names without spaces, for hashtags: "#FortMcMurray" -> "fortmcmurray" finds "Fort McMurray"."""
    db.execute("CREATE TABLE names_ns AS SELECT replace(name_norm, ' ', '') AS ns, geonameid, kind, cc FROM names")
    db.execute("CREATE INDEX names_ns_ns ON names_ns (ns)")
    db.commit()


# --------------------------------------------------------------------------------------------
# search
# --------------------------------------------------------------------------------------------
class Gazetteer:
    def __init__(self, db_path: Path = DB_PATH, cache: Cache | None = None):
        if not Path(db_path).exists():
            raise FileNotFoundError(f"{db_path} missing: run scripts/build_gazetteer.py first")
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.cache = cache
        self.admin1 = dict(self.db.execute("SELECT code, name FROM admin1"))
        self.admin2 = dict(self.db.execute("SELECT code, name FROM admin2"))
        self.country_names = {r[0]: r[2] for r in self.db.execute("SELECT * FROM countries")}
        self.iso3 = {r[0]: r[1] for r in self.db.execute("SELECT * FROM countries")}
        self.version = dict(self.db.execute("SELECT key, value FROM meta")).get("built_at", "")
        if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'names_ns'").fetchone():
            print("gazetteer: adding the no-space name table for hashtags (once, a few minutes)", flush=True)
            _add_nospace(self.db)

    # ---- helpers ---------------------------------------------------------------------------
    def coords(self, place_id: str) -> tuple[float, float] | None:
        """(lat, lon) of a GeoNames id; None for an unknown id."""
        if not str(place_id).isdigit():
            return None
        row = self.db.execute("SELECT lat, lon FROM places WHERE geonameid = ?", (int(place_id),)).fetchone()
        return (row[0], row[1]) if row else None

    def admin1_names(self, cc: str) -> list[str]:
        """First-level division names of a country as GeoNames spells them (sorted); [] if it has none."""
        cc = cc.upper()
        return sorted({v for k, v in self.admin1.items() if k.split(".", 1)[0] == cc})

    def admin1_codes(self, cc: str) -> dict[str, str]:
        """Letter codes of a country's first-level divisions -> name ("TX" -> "Texas"). Numeric codes,
        used by most countries, are left out: nobody writes them in a tweet."""
        cc = cc.upper()
        out = {}
        for k, v in self.admin1.items():
            c, _, code = k.partition(".")
            if c == cc and code.isalpha():
                out[code.upper()] = v
        return out

    def admin_chain(self, cc: str, a1: str, a2: str) -> list[str]:
        return [self.country_names.get(cc, cc), self.admin1.get(f"{cc}.{a1}", ""),
                self.admin2.get(f"{cc}.{a1}.{a2}", "")]

    def _ids_for(self, name_norm: str, countries: list[str], nospace: bool = False) -> dict[int, str]:
        """geonameid -> best match type for an exact normalised name (``nospace``: spaces removed on both sides)."""
        q = ",".join("?" * len(countries))
        out: dict[int, str] = {}
        sql = (f"SELECT geonameid, kind FROM names_ns WHERE ns = ? AND cc IN ({q})" if nospace else
               f"SELECT geonameid, kind FROM names WHERE name_norm = ? AND cc IN ({q})")
        for gid, kind in self.db.execute(sql, (name_norm.replace(" ", "") if nospace else name_norm, *countries)):
            mt = "exact" if kind in ("name", "ascii") else "alternate"
            if gid not in out or MATCH_RANK[mt] < MATCH_RANK[out[gid]]:
                out[gid] = mt
        return out

    # ---- lookup ----------------------------------------------------------------------------
    def lookup(self, name: str, level: str, countries: list[str], admin1: str | None = None,
               admin2: str | None = None, bbox: list | None = None,
               nospace: bool = False) -> tuple[list[Candidate], bool]:
        """Return (matching rows, level_relaxed). ``admin1``/``admin2`` are names; None or "" = no filter.
        ``nospace``: match names with spaces removed (hashtags)."""
        countries = sorted({c.upper() for c in countries})
        key = {"name": name, "level": level, "countries": countries, "admin1": admin1 or "",
               "admin2": admin2 or "", "bbox": bbox, "db": self.version}
        if nospace:
            key["nospace"] = True                   # absent otherwise, so older cache rows still match
        if self.cache is not None:
            out = self.cache.cached_tool("gazetteer_lookup", key, lambda: self._lookup_dict(
                name, level, countries, admin1, admin2, bbox, nospace))
        else:
            out = self._lookup_dict(name, level, countries, admin1, admin2, bbox, nospace)
        return [Candidate(**c) for c in out["rows"]], out["level_relaxed"]

    def _lookup_dict(self, name, level, countries, admin1, admin2, bbox, nospace=False) -> dict:
        q = norm_name(name)
        matches = self._ids_for(q, countries, nospace) if q else {}

        rows = []
        ids = list(matches)
        for i in range(0, len(ids), 900):
            chunk = ids[i:i + 900]
            rows += self.db.execute(
                f"SELECT * FROM places WHERE geonameid IN ({','.join('?' * len(chunk))})", chunk).fetchall()
        cands = []
        for (gid, pname, _ascii, lat, lon, fclass, fcode, cc, a1, a2, pop) in rows:
            inside, dist = bbox_distance_km(lon, lat, bbox)
            cands.append(Candidate(
                id=str(gid), name=pname, feature_code=f"{fclass}.{fcode}", admin_chain=self.admin_chain(cc, a1, a2),
                match_type=matches[gid], population=int(pop), lat=lat, lon=lon, in_footprint=inside,
                dist_km=None if dist is None else round(dist, 1), source="geonames", country_code=cc))
        cands = filter_admin(cands, admin1, admin2)
        level_ok = [c for c in cands if L.feature_ok(level, c.feature_code)] if level else cands   # None: any code
        relaxed = bool(cands) and not level_ok
        cands = level_ok or cands
        cands.sort(key=lambda c: (-c.population, c.id))
        return {"rows": [c.__dict__ for c in cands], "level_relaxed": relaxed}


def filter_admin(cands: list[Candidate], admin1: str | None, admin2: str | None) -> list[Candidate]:
    """Keep rows whose admin1 equals ``admin1``; then rows whose admin2 matches ``admin2``, unless that
    would leave none (the county is a soft hint)."""
    if admin1:
        a1 = norm_name(admin1)
        cands = [c for c in cands if norm_name(c.admin_chain[1]) == a1]
    if admin2:
        a2 = norm_name(admin2)
        a2s = stripped_admin(a2) or a2
        hit = [c for c in cands if c.admin_chain[2] and
               (stripped_admin(norm_name(c.admin_chain[2])) or norm_name(c.admin_chain[2])) == a2s]
        cands = hit or cands
    return cands
