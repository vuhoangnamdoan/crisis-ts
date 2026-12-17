"""Stage 2: anchor resolution to canonical IDs (code only, no LLM).

ID schemes
- ticker:  upper-case symbol (validated later against the chosen price source).
- iso2:    country, ISO 3166-1 alpha-2 (GeoNames countryInfo).
- admin1:  GeoNames admin1 code, e.g. "US.NY".
- admin2:  GeoNames admin2 code, e.g. "US.NY.061" (US: state + county FIPS).
- topic:   lower-case topic text (health_topic, index_commodity, hazard); chosen series decide its meaning.

Places: country name / ISO code -> admin1 name -> city or county through the geoalign GeoNames gazetteer
(45 countries). A city is searched only when the anchor's qualifier names its country (no guessing between
"Paris, France" and "Paris, Texas"); a city in a country outside the gazetteer falls back to the country.

Primary anchor (the one the gate pairs): metadata anchor if any; else the most specific resolved place
(admin2 > admin1 > country), ties broken by role (subject, location_of_event first), then order.
"""

from __future__ import annotations

import re
import sqlite3
from functools import lru_cache

from ..records import Resolved, ResolveOutput
from ..store import REPO, to_dict
from . import new_counts, unique

STAGE = "resolve"
GAZ_DB = REPO / "raw" / "gazetteer.sqlite"   # built by scripts/build_gazetteer.py
LEVEL_RANK = {"admin2": 3, "admin1": 2, "country": 1}
ROLE_RANK = {"subject": 0, "location_of_event": 0, "author_location": 1, "comparison": 2, "other": 2}
TOPIC_TYPES = {"health_topic", "index_commodity", "hazard"}
_TICKER = re.compile(r"^[A-Z][A-Z.\-]{0,5}$")
# Common country names not in GeoNames countryInfo (checked before the admin1 / city search, so "America" is not
# matched to a US town or county of that name). Keys are norm() forms.
COUNTRY_ALIASES = {"america": "US", "united states of america": "US", "the united states": "US", "u s": "US",
                   "u s a": "US", "the us": "US", "the usa": "US", "uk": "GB", "u k": "GB", "the uk": "GB",
                   "britain": "GB", "great britain": "GB", "the netherlands": "NL", "holland": "NL",
                   "south korea": "KR", "north korea": "KP", "russia": "RU", "uae": "AE"}


def norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower().replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class Places:
    def __init__(self, db_path=GAZ_DB):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        rows = self.db.execute("SELECT iso2, iso3, name FROM countries").fetchall()
        self.country_name = {r[0]: r[2] for r in rows}
        self.country_by = {}
        for iso2, iso3, name in rows:
            for k in (iso2, iso3, name):
                self.country_by[norm(k)] = iso2
        self.admin1 = dict(self.db.execute("SELECT code, name FROM admin1"))
        self.admin2 = dict(self.db.execute("SELECT code, name FROM admin2"))
        self.admin1_by = {}
        for code, name in self.admin1.items():
            self.admin1_by.setdefault(norm(name), []).append(code)
        for code in list(self.admin1):                     # letter codes: "NY" -> US.NY (US, CA, AU style)
            cc, _, c = code.partition(".")
            if c.isalpha() and cc in ("US", "CA", "AU"):
                self.admin1_by.setdefault(norm(c), []).append(code)
        self.gaz_cc = {r[0] for r in self.db.execute("SELECT DISTINCT cc FROM places")}
        for k, iso2 in COUNTRY_ALIASES.items():
            if iso2 in self.country_name:
                self.country_by.setdefault(k, iso2)

    def chain(self, scheme: str, code: str) -> dict:
        """Codes and names of the place and every level above it, so a source that only has coarser
        units (e.g. countries) can still be used: {"iso2": .., "admin1": .., "admin2": .., "*_name": ..}."""
        parts = code.split(".")
        cc = parts[0]
        out = {"iso2": cc, "iso2_name": self.country_name.get(cc, cc)}
        if scheme in ("admin1", "admin2"):
            a1 = ".".join(parts[:2])
            out.update(admin1=a1, admin1_name=self.admin1.get(a1, ""))
        if scheme == "admin2":
            out.update(admin2=code, admin2_name=self.admin2.get(code, ""))
        return out

    def country_of(self, text: str) -> str | None:
        return self.country_by.get(norm(text))

    def qualifier_parts(self, qualifier: str) -> tuple[str | None, str | None]:
        """(iso2, admin1 code) named in a qualifier like "New York, United States"."""
        cc = a1 = None
        for part in [p.strip() for p in qualifier.split(",") if p.strip()]:
            c = self.country_of(part)
            if c:
                cc = c
                continue
            codes = self.admin1_by.get(norm(part), [])
            if len(codes) == 1:
                a1 = codes[0]
        if a1 and not cc:
            cc = a1.split(".")[0]
        if a1 and cc and not a1.startswith(cc + "."):
            a1 = None
        return cc, a1

    def city(self, name: str, cc: str, a1: str | None):
        """Largest-population populated place or admin2 row with this exact (or alternate) name."""
        q = ("SELECT p.geonameid, p.name, p.fclass, p.fcode, p.cc, p.admin1, p.admin2, p.population, p.lat, p.lon "
             "FROM names n JOIN places p ON p.geonameid = n.geonameid "
             "WHERE n.name_norm = ? AND n.cc = ? AND (p.fclass = 'P' OR p.fcode IN ('ADM2', 'ADM3'))")
        rows = self.db.execute(q, (norm(name), cc)).fetchall()
        if a1:
            rows = [r for r in rows if f"{r[4]}.{r[5]}" == a1]
        rows.sort(key=lambda r: -int(r[7] or 0))
        return rows[0] if rows else None

    def resolve(self, text: str, qualifier: str) -> tuple[Resolved | None, str]:
        """Returns (Resolved without anchor_index/type, reason)."""
        cc_q, a1_q = self.qualifier_parts(qualifier)
        cc = self.country_of(text)
        if cc and (cc_q in (None, cc)):
            return Resolved(-1, "place", "iso2", cc, self.country_name[cc], "country", cc), ""
        codes = self.admin1_by.get(norm(text), [])
        if cc_q:
            codes = [c for c in codes if c.startswith(cc_q + ".")]
        if len(codes) == 1:
            c = codes[0]
            return Resolved(-1, "place", "admin1", c, self.admin1[c], "admin1", c.split(".")[0]), ""
        if len(codes) > 1:
            return None, "ambiguous_admin1"
        if not cc_q:
            return None, "no_country_qualifier"
        if cc_q not in self.gaz_cc:
            if a1_q:
                return Resolved(-1, "place", "admin1", a1_q, self.admin1[a1_q], "admin1", cc_q), "city_to_admin1"
            return Resolved(-1, "place", "iso2", cc_q, self.country_name[cc_q], "country", cc_q), "city_to_country"
        row = self.city(text, cc_q, a1_q)
        if row is None:
            if a1_q:
                return Resolved(-1, "place", "admin1", a1_q, self.admin1[a1_q], "admin1", cc_q), "no_row_to_admin1"
            return Resolved(-1, "place", "iso2", cc_q, self.country_name[cc_q], "country", cc_q), "no_row_to_country"
        _, name, _, fcode, rcc, ra1, ra2, _, lat, lon = row
        pt = {"lat": lat, "lon": lon, "src": "admin2" if fcode in ("ADM2", "ADM3") else "city"}
        a2 = f"{rcc}.{ra1}.{ra2}"
        if ra2 and a2 in self.admin2:
            return Resolved(-1, "place", "admin2", a2, self.admin2[a2], "admin2", rcc, pt), ""
        a1 = f"{rcc}.{ra1}"
        if a1 in self.admin1:
            return Resolved(-1, "place", "admin1", a1, self.admin1[a1], "admin1", rcc, pt), "city_to_admin1"
        return Resolved(-1, "place", "iso2", rcc, self.country_name[rcc], "country", rcc, pt), "city_to_country"

    def point_of(self, scheme: str, code: str) -> dict | None:
        """GeoNames point of an admin unit or country (the ADM1 / ADM2 / PCLI row); None if the gazetteer lacks it."""
        parts = code.split(".")
        if scheme == "admin2":
            q, args = "fcode = 'ADM2' AND cc = ? AND admin1 = ? AND admin2 = ?", parts[:3]
        elif scheme == "admin1":
            q, args = "fcode = 'ADM1' AND cc = ? AND admin1 = ?", parts[:2]
        else:
            q, args = "fcode IN ('PCLI', 'PCLD', 'PCLF', 'PCLS', 'PCL') AND cc = ?", parts[:1]
        r = self.db.execute(f"SELECT lat, lon FROM places WHERE {q} ORDER BY population DESC LIMIT 1", args).fetchone()
        src = {"admin2": "admin2", "admin1": "admin1"}.get(scheme, "country")
        return {"lat": r[0], "lon": r[1], "src": src} if r else None


@lru_cache(maxsize=1)
def places() -> Places:
    return Places()


def resolve_post(post_id: str, anchors: list[dict], pl: Places | None) -> ResolveOutput:
    out = ResolveOutput(post_id)
    for i, a in enumerate(anchors):
        t = a["type"]
        if t == "ticker":
            sym = a["text"].upper().lstrip("$")
            if _TICKER.match(sym):
                out.resolved.append(to_dict(Resolved(i, t, "ticker", sym, sym)))
            else:
                out.unresolved.append({"anchor_index": i, "text": a["text"], "reason": "bad_ticker"})
        elif t == "place" and pl is not None:
            r, reason = pl.resolve(a["text"], a.get("qualifier", ""))
            if r is None:
                out.unresolved.append({"anchor_index": i, "text": a["text"], "reason": reason})
            else:
                r.anchor_index, r.type = i, t
                if r.point is None:
                    r.point = pl.point_of(r.id_scheme, r.id)
                d = to_dict(r)
                d["note"] = reason
                d["chain"] = pl.chain(r.id_scheme, r.id)
                out.resolved.append(d)
        elif t in TOPIC_TYPES:
            out.resolved.append(to_dict(Resolved(i, t, "topic", norm(a["text"]), a["text"])))
        else:
            out.unresolved.append({"anchor_index": i, "text": a["text"], "reason": f"no_resolver_{t}"})
    out.primary = pick_primary(anchors, out.resolved)
    return out


def pick_primary(anchors: list[dict], resolved: list[dict]) -> int | None:
    best, key = None, None
    for j, r in enumerate(resolved):
        a = anchors[r["anchor_index"]]
        if a.get("source") == "metadata":
            return j
        if r["type"] != "place":
            continue
        k = (-LEVEL_RANK[r["level"]], ROLE_RANK.get(a["role"], 2), r["anchor_index"])
        if key is None or k < key:
            best, key = j, k
    return best


def run(ctx, posts) -> dict:
    counts = new_counts()
    store = ctx.store(STAGE)
    anchors = {}
    for ds in {p.dataset for p in posts}:
        anchors.update(ctx.store("anchors").read_map(ds))
    need_places = any(a["type"] == "place" for r in anchors.values() for a in r["anchors"])
    pl = places() if need_places else None
    for p in store.pending(unique(posts)):
        if p.post_id not in anchors:
            counts["no_anchor_record"] += 1
            continue
        out = resolve_post(p.post_id, anchors[p.post_id]["anchors"], pl)
        store.append(p.dataset, [out])
        counts["posts"] += 1
        counts["resolved"] += len(out.resolved)
        counts["with_primary"] += int(out.primary is not None)
        for u in out.unresolved:
            counts[f"unresolved:{u['reason']}"] += 1
    return dict(counts)
