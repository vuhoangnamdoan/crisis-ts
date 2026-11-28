"""Shapes for area sites, and the Nominatim client (mocked HTTP)."""

import json

import pytest
import requests

from geoalign.records import Candidate
from geoalign.tools.boundaries import Boundaries
from geoalign.tools.nominatim import Nominatim

from .conftest import FakeNominatim, square


def cand(name, lat, lon, source="geonames", cid="1", cc="US", code="A.ADM2"):
    return Candidate(cid, name, code, ["United States", "North Carolina", ""], "exact", 0, lat, lon, True,
                     0.0, source=source, country_code=cc)


# ---- boundaries ---------------------------------------------------------------------------------
def test_county_shape_found_by_point_and_name(gb_dir, tmp_path, thresholds):
    b = Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds)
    geom, src = b.shape_for(cand("Dare County", 35.6, -75.77), "USA")
    assert geom["type"] == "Polygon" and "Dare" in src


def test_county_name_mismatch_gives_none(gb_dir, tmp_path, thresholds):
    b = Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds)
    assert b.shape_for(cand("Currituck County", 35.6, -75.77), "USA") == (None, None)


def test_missing_layer_gives_none(gb_dir, tmp_path, thresholds):
    b = Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds)
    assert b.shape_for(cand("Dare County", 35.6, -75.77), "ITA") == (None, None)


def test_island_from_osm(gb_dir, tmp_path, thresholds):
    nom = FakeNominatim([{"osm_type": "relation", "osm_id": 9, "type": "island", "geojson": square(-75.55, 35.25)}])
    b = Boundaries(gb_dir, tmp_path / "shapes", nominatim=nom, thresholds=thresholds)
    geom, src = b.shape_for(cand("Hatteras Island", 35.25, -75.55, code="T.ISL"), "USA")
    assert geom is not None and src == "osm:R9"


def test_island_polygon_far_from_point_rejected(gb_dir, tmp_path, thresholds):
    nom = FakeNominatim([{"osm_type": "relation", "osm_id": 9, "type": "island", "geojson": square(-70.0, 30.0)}])
    b = Boundaries(gb_dir, tmp_path / "shapes", nominatim=nom, thresholds=thresholds)
    assert b.shape_for(cand("Hatteras Island", 35.25, -75.55, code="T.ISL"), "USA") == (None, None)


def test_point_row_has_no_shape(gb_dir, tmp_path, thresholds):
    b = Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds)
    assert b.shape_for(cand("Dare County", 35.6, -75.77, code="P.PPL"), "USA") == (None, None)


def test_save_writes_geojson(gb_dir, tmp_path, thresholds):
    b = Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds)
    path = b.save("4470000", square(-75.55, 35.25), "osm:R9")
    data = json.loads(open(path).read())
    assert data["properties"]["site_id"] == "4470000" and path.endswith("4470000.geojson")


# ---- nominatim ------------------------------------------------------------------------------------
class Resp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params, headers))
        return self.responses.pop(0)


class Clock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def test_nominatim_cached_rate_limited_and_generic_agent(cache):
    clock = Clock()
    s = Session([Resp(200, [{"osm_type": "node", "osm_id": 1}]), Resp(200, [])])
    nom = Nominatim(cache, session=s, sleep=clock.sleep, clock=clock)
    assert nom.search("A", ["us"]) == [{"osm_type": "node", "osm_id": 1}]
    assert nom.search("A", ["US"]) == [{"osm_type": "node", "osm_id": 1}]    # cached (country case-insensitive)
    nom.search("B", ["us"])
    assert len(s.calls) == 2
    assert any(x >= 0.99 for x in clock.sleeps)                             # 1 request per second
    assert s.calls[0][2]["User-Agent"] == "geoalign-research/0.1"


def test_nominatim_retries_then_fails(cache):
    clock = Clock()
    nom = Nominatim(cache, session=Session([Resp(503, None), Resp(200, [])]), sleep=clock.sleep, clock=clock)
    assert nom.search("A", ["us"]) == []
    nom2 = Nominatim(cache, session=Session([Resp(503, None)] * 4), sleep=clock.sleep, clock=clock, retries=3)
    with pytest.raises(RuntimeError):
        nom2.search("Z", ["us"])
