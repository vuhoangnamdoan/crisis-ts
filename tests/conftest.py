"""Shared fixtures: a tiny GeoNames gazetteer, boundary layers and fakes. No network, no model."""

import io
import json
import zipfile

import pytest

from geoalign.cache import Cache
from geoalign.tools import gazetteer as G

COUNTRY_INFO = "#ISO\tISO3\tnum\tfips\tCountry\n" + "US\tUSA\t840\tUS\tUnited States\nIT\tITA\t380\tIT\tItaly\n"
ADMIN1 = ("US.SC\tSouth Carolina\tSouth Carolina\t1\nUS.AL\tAlabama\tAlabama\t2\n"
          "US.NC\tNorth Carolina\tNorth Carolina\t3\nUS.DE\tDelaware\tDelaware\t4\nIT.16\tTuscany\tTuscany\t5\n")
ADMIN2 = ("US.NC.055\tDare County\tDare County\t10\nUS.SC.041\tFlorence County\tFlorence County\t11\n"
          "US.SC.051\tHorry County\tHorry County\t12\n")


def row(gid, name, lat, lon, fclass, fcode, cc, a1, a2, pop, alt=""):
    cols = [str(gid), name, name, alt, str(lat), str(lon), fclass, fcode, cc, "", a1, a2, "", "", str(pop),
            "", "", "", "2024-01-01"]
    return "\t".join(cols)


US_ROWS = [
    row(4578737, "Florence", 34.1954, -79.7626, "P", "PPLA2", "US", "SC", "041", 38000),
    row(4062577, "Florence", 34.7998, -87.6773, "P", "PPLA2", "US", "AL", "077", 40000),
    row(4600000, "Florence County", 34.02, -79.70, "A", "ADM2", "US", "SC", "041", 138000),
    row(4462424, "Dare County", 35.6, -75.77, "A", "ADM2", "US", "NC", "055", 36000),
    row(4060000, "Dare", 33.0, -86.0, "S", "CH", "US", "AL", "", 0),                   # a church in Alabama
    row(4470000, "Hatteras Island", 35.25, -75.55, "T", "ISL", "US", "NC", "055", 0, alt="Hatteras"),
    row(4499379, "Wilmington", 34.2257, -77.9447, "P", "PPLA2", "US", "NC", "129", 115000),
    row(4145381, "Wilmington", 39.7459, -75.5466, "P", "PPLA2", "US", "DE", "003", 70000),
    row(4574324, "Conway", 33.8360, -79.0478, "P", "PPLA2", "US", "SC", "051", 24000),   # two Conway rows,
    row(4574330, "Conway", 33.8401, -79.0501, "P", "PPLX", "US", "SC", "051", 0),        # one ERA5 cell
    row(4597200, "Socastee", 33.6835, -79.0006, "P", "PPL", "US", "SC", "051", 22000),   # same cell as Conway
    row(4469160, "Greenville", 35.6127, -77.3664, "P", "PPLA2", "US", "NC", "147", 90000),  # two Greenville rows
    row(4580543, "Greenville", 34.8526, -82.3940, "P", "PPLA2", "US", "SC", "045", 70000),  # in the box: a tie
]
IT_ROWS = [row(3176959, "Florence", 43.7696, 11.2558, "P", "PPLA", "IT", "16", "", 350000, alt="Firenze,Florencia")]
BBOX = [-84.5, 31.5, -75.0, 37.0]       # fake Florence-2018 footprint


def _zip(path, name, rows):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(name, "\n".join(rows) + "\n")


@pytest.fixture(scope="session")
def geonames_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("geonames")
    (d / "countryInfo.txt").write_text(COUNTRY_INFO)
    (d / "admin1CodesASCII.txt").write_text(ADMIN1)
    (d / "admin2Codes.txt").write_text(ADMIN2)
    _zip(d / "US.zip", "US.txt", US_ROWS)
    _zip(d / "IT.zip", "IT.txt", IT_ROWS)
    return d


@pytest.fixture(scope="session")
def gaz_db(geonames_dir, tmp_path_factory):
    db = tmp_path_factory.mktemp("gaz") / "gazetteer.sqlite"
    G.build(["US", "IT"], geonames_dir, db)
    return db


TH = {"input_filter": {"days_before": 2, "days_after": 21},
      "gazetteer": {"event_words": ["fire", "fires", "wildfire", "flood", "floods", "flooding", "hurricane",
                                    "storm"],
                    "crisis_roles": ["event_site", "origin", "destination"], "max_candidates": 10,
                    "abbreviations": {"St": "Saint", "Ft": "Fort", "Mt": "Mount"}},
      "check": {"bbox_margin_km": 50},
      "boundaries": {"name_match_min": 85}}


@pytest.fixture
def thresholds():
    return json.loads(json.dumps(TH))


@pytest.fixture
def cache(tmp_path):
    c = Cache(tmp_path / "cache.sqlite")
    yield c
    c.close()


def square(lon, lat, half=0.2):
    return {"type": "Polygon", "coordinates": [[[lon - half, lat - half], [lon + half, lat - half],
                                                 [lon + half, lat + half], [lon - half, lat + half],
                                                 [lon - half, lat - half]]]}


@pytest.fixture
def gb_dir(tmp_path):
    d = tmp_path / "gb"
    d.mkdir()
    feats = [{"type": "Feature", "properties": {"shapeName": "Dare"}, "geometry": square(-75.77, 35.6)},
             {"type": "Feature", "properties": {"shapeName": "Hyde"}, "geometry": square(-76.2, 35.4, 0.1)}]
    (d / "USA_ADM2.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return d


class FakeNominatim:
    """Returns canned results; records queries."""

    def __init__(self, search_results=None):
        self.search_results = search_results or []
        self.queries = []

    def search(self, q, countrycodes, polygon=True, limit=5):
        self.queries.append((q, tuple(countrycodes)))
        return self.search_results
