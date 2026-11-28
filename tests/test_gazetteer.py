"""Gazetteer: build and lookup on a tiny fixture database."""

import pytest

from geoalign.tools.gazetteer import Gazetteer, bbox_distance_km, filter_admin, norm_name, stripped_admin

from .conftest import BBOX


@pytest.fixture
def gz(gaz_db, thresholds):
    return Gazetteer(gaz_db)


def ids(rows):
    return [c.id for c in rows]


def test_norm_name():
    assert norm_name("  Saint-Barthélemy ") == "saint barthelemy"
    assert norm_name("Dare County, N.C.") == "dare county n c"
    assert stripped_admin("dare county") == "dare"
    assert stripped_admin("county") is None


def test_build_counts(gz):
    assert gz.admin_chain("US", "SC", "041") == ["United States", "South Carolina", "Florence County"]
    assert gz.iso3["US"] == "USA"
    assert gz.coords("4578737") == (34.1954, -79.7626)
    assert gz.coords("osm:W5") is None


def test_admin1_names(gz):
    assert gz.admin1_names("us") == ["Alabama", "Delaware", "North Carolina", "South Carolina"]
    assert gz.admin1_names("IT") == ["Tuscany"] and gz.admin1_names("VG") == []


def test_admin1_filters_rows(gz):
    rows, relaxed = gz.lookup("Florence", "local", ["US"], "South Carolina", bbox=BBOX)
    assert ids(rows) == ["4578737"] and not relaxed            # Florence County removed by the level filter
    assert ids(gz.lookup("Florence", "local", ["US"], "Alabama")[0]) == ["4062577"]
    assert gz.lookup("Florence", "local", ["US"], "North Carolina")[0] == []


def test_no_admin1_returns_all_largest_first(gz):
    assert ids(gz.lookup("Florence", "local", ["US"])[0]) == ["4062577", "4578737"]
    assert ids(gz.lookup("Florence", "local", ["US", "IT"])[0])[0] == "3176959"


def test_level_filter_county(gz):
    assert ids(gz.lookup("Florence County", "county", ["US"])[0]) == ["4600000"]
    assert ids(gz.lookup("Dare", "county", ["US"], "North Carolina")[0]) == ["4462424"]   # stripped name


def test_admin2_is_a_soft_filter():
    from geoalign.records import Candidate
    a = Candidate("1", "Conway", "P.PPL", ["United States", "South Carolina", "Horry County"], "exact", 1, 0, 0, True)
    b = Candidate("2", "Conway", "P.PPL", ["United States", "South Carolina", "Other County"], "exact", 1, 0, 0, True)
    assert ids(filter_admin([a, b], "South Carolina", "Horry")) == ["1"]
    assert ids(filter_admin([a, b], "South Carolina", "Nowhere County")) == ["1", "2"]


def test_alternate_names(gz):
    rows, _ = gz.lookup("Firenze", "local", ["IT"], "Tuscany")
    assert ids(rows) == ["3176959"] and rows[0].match_type == "alternate"


def test_level_relaxed(gz):
    rows, relaxed = gz.lookup("Hatteras Island", "county", ["US"])
    assert ids(rows) == ["4470000"] and relaxed
    rows, relaxed = gz.lookup("Hatteras Island", "local", ["US"])      # an island is local
    assert ids(rows) == ["4470000"] and not relaxed


def test_state_filter_runs_before_level_filter(gz):
    # "Dare" + local + North Carolina: the only local "Dare" is a church in Alabama. The state filter must
    # remove it first, so the level is relaxed and Dare County is found (the Virginia Beach bug).
    rows, relaxed = gz.lookup("Dare", "local", ["US"], "North Carolina")
    assert ids(rows) == ["4462424"] and relaxed


def test_footprint_and_distance(gz):
    by = {c.id: c for c in gz.lookup("Florence", "local", ["US"], bbox=BBOX)[0]}
    assert by["4578737"].in_footprint and by["4578737"].dist_km == 0.0
    assert not by["4062577"].in_footprint and by["4062577"].dist_km > 250


def test_bbox_distance_none():
    assert bbox_distance_km(0, 0, None) == (False, None)


def test_lookup_is_cached(gaz_db, thresholds, cache):
    gz = Gazetteer(gaz_db, cache=cache)
    first = gz.lookup("Florence", "local", ["US"], "South Carolina")
    assert gz.lookup("Florence", "local", ["US"], "South Carolina") == first
    assert cache.llm_stats() == []                      # tool cache only, no LLM rows


def test_missing_db(tmp_path, thresholds):
    with pytest.raises(FileNotFoundError, match="build_gazetteer"):
        Gazetteer(tmp_path / "none.sqlite")
