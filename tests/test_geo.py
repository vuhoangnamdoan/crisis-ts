"""Geometry helpers and the event-box check."""

import pytest

from geoalign.geo import bbox_distance_km, era5_cell, haversine_km
from geoalign.records import Site
from geoalign.stages.sites import check_box

BOX = [-80.0, 34.0, -78.0, 36.0]


def site(i=0, lat=35.0, lon=-79.0):
    return Site(f"s{i}", "place", "local", "gazetteer", f"site{i}", lat, lon, "A", mention_idxs=[i])


def test_haversine_one_degree_latitude():
    assert haversine_km(0, 0, 0, 1) == pytest.approx(111.195, abs=0.01)


def test_bbox_distance():
    assert bbox_distance_km(-79.0, 35.0, BOX) == (True, 0.0)
    inside, d = bbox_distance_km(-79.0, 33.0, BOX)
    assert not inside and d == pytest.approx(111.195, abs=0.01)
    assert bbox_distance_km(0, 0, None) == (False, None)


def test_era5_cell():
    assert era5_cell(34.195, -79.763) == [137, -319]        # Florence SC
    assert era5_cell(34.195, -79.763) != era5_cell(33.689, -78.887)


def test_check_box_margin():
    near = site(1, lat=34.0 - 49 / 111.195)                  # 49 km outside: kept
    far = site(2, lat=34.0 - 51 / 111.195)                   # 51 km outside: dropped
    kept, reasons = check_box([site(0), near, far], BOX, 50)
    assert [s.site_id for s in kept] == ["s0", "s1"]
    assert reasons == [{"mention_idx": 2, "code": "outside_box", "detail": "51.0 km from the event box"}]


def test_check_box_without_box_drops_all():
    kept, reasons = check_box([site(0)], None, 50)
    assert kept == [] and reasons[0]["detail"] == "no bbox"
