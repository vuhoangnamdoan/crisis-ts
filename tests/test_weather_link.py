"""Weather tool and the weather and link stages, with a fake Earth Engine backend (no network)."""

import json

import pytest

from geoalign import pipeline
from geoalign.records import Site
from geoalign.store import load_config
from geoalign.tools import weather as W

from .test_stages import ctx, tweets  # noqa: F401  (fixture and helper reused)

HOUR = 3_600_000
T = 1_536_664_590_000                    # 2018-09-11 11:16:30 UTC
RAW = {"temperature_2m": 293.15, "dewpoint_temperature_2m": 283.15, "surface_pressure": 101_000.0,
       "mean_sea_level_pressure": 101_300.0, "u_component_of_wind_10m": 0.0,
       "v_component_of_wind_10m": -5.0, "instantaneous_10m_wind_gust": 9.0, "total_precipitation": 0.002,
       "total_cloud_cover": 0.5, "convective_available_potential_energy": 100.0,
       "total_column_water_vapour": 40.0, "runoff": 0.001, "volumetric_soil_water_layer_1": 0.3,
       "boundary_layer_height": 800.0}


class FakeBackend:
    def __init__(self, drop_hours=0):
        self.calls, self.drop_hours = [], drop_hours

    def fetch(self, geometry, start_ms, end_ms, bands):
        self.calls.append((geometry["type"], start_ms, end_ms))
        times = list(range(start_ms, end_ms + 1, HOUR))[self.drop_hours:]
        return {"times": times, "values": {b: [RAW[b]] * len(times) for b in bands}}


def point_site(tier="A", shape_ref=None):
    return Site("1", "place", "local", "gazetteer", "Florence", 34.2, -79.8, tier, shape_ref=shape_ref)


def test_window_hours_end_at_tweet_hour():
    hours = W.window_hours(T, 120)
    assert len(hours) == 120 and hours[-1] == T - T % HOUR and hours[-1] <= T
    assert hours[0] == hours[-1] - 119 * HOUR


def test_window_hours_end_at_6h_step():
    hours = W.window_hours(T, 120, 6)
    assert hours[-1] == T - T % (6 * HOUR) and hours[-1] % (6 * HOUR) == 0 and hours[-1] <= T
    assert hours[0] == hours[-1] - 119 * HOUR


def test_aggregate():
    assert W.aggregate([1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1], 6, "sum") == [21, 6]
    assert W.aggregate([1, 2, 3, 4, 5, 6], 6, "mean") == [3.5]
    assert W.aggregate([1, None, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1], 6, "mean") == [None, 1.0]


def test_derived_formulas():
    assert W.relative_humidity(20.0, 20.0) == pytest.approx(100.0)
    assert W.relative_humidity(20.0, 10.0) == pytest.approx(52.6, abs=0.3)
    assert W.wind_dir_deg(0.0, -5.0) == pytest.approx(0.0)       # blowing south = from the north
    assert W.wind_dir_deg(-5.0, 0.0) == pytest.approx(90.0)      # blowing west = from the east


def test_window_converts_and_caches(cache):
    be = FakeBackend()
    era5 = W.ERA5(be, cache, load_config("weather.yaml"))
    w = era5.window(point_site(), T)
    v = w["values"]
    assert w["complete"] and w["end_ms"] == T - T % (6 * HOUR) and w["n_steps"] == 20 and len(v["t2m_c"]) == 20
    assert w["start_ms"] == w["end_ms"] - 19 * 6 * HOUR and w["step_hours"] == 6
    assert v["t2m_c"][0] == pytest.approx(20.0) and v["sp_hpa"][0] == pytest.approx(1010.0)
    assert v["tp_mm"][0] == pytest.approx(12.0)                  # 2 mm per hour, summed over 6 hours
    assert v["wind_speed_ms"][0] == pytest.approx(5.0) and v["wind_dir_deg"][0] == pytest.approx(0.0)
    assert set(v) == {"tp_mm", "t2m_c", "msl_hpa", "sp_hpa", "swvl1", "wind_speed_ms", "wind_dir_deg", "rh_pct"}
    era5.window(point_site(), T)
    assert len(be.calls) == 1 and be.calls[0][0] == "Point"


def test_missing_hours_flagged():
    w = W.ERA5(FakeBackend(drop_hours=2), None, load_config("weather.yaml")).window(point_site(), T)
    assert not w["complete"] and w["missing"]["t2m_c"] == 1          # both missing hours are in step 0
    assert w["values"]["t2m_c"][0] is None and w["values"]["t2m_c"][1] == pytest.approx(20.0)


def test_tier_b_uses_outline(tmp_path):
    ref = tmp_path / "s.geojson"
    ref.write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [[[-80, 34], [-79, 34], [-79, 35], [-80, 35], [-80, 34]]]}}))
    be = FakeBackend()
    W.ERA5(be, None, load_config("weather.yaml")).window(point_site("B", str(ref)), T)
    assert be.calls[0][0] == "Polygon"
    with pytest.raises(ValueError, match="shape_ref"):
        W.site_geometry(point_site("B"))


def test_wind_dir_from_mean_vector():
    class Turning(FakeBackend):                  # wind from the north for 3 hours, from the east for 3
        def fetch(self, geometry, start_ms, end_ms, bands):
            out = super().fetch(geometry, start_ms, end_ms, bands)
            n = len(out["times"])
            out["values"]["u_component_of_wind_10m"] = [0.0, 0.0, 0.0, -5.0, -5.0, -5.0] * (n // 6)
            out["values"]["v_component_of_wind_10m"] = [-5.0, -5.0, -5.0, 0.0, 0.0, 0.0] * (n // 6)
            return out
    v = W.ERA5(Turning(), None, load_config("weather.yaml")).window(point_site(), T)["values"]
    assert v["wind_dir_deg"][0] == pytest.approx(45.0) and v["wind_speed_ms"][0] == pytest.approx(5.0)


def test_no_project_is_reported():
    cfg = dict(load_config("weather.yaml"), gee_project=None)
    with pytest.raises(ValueError, match="gee_project"):
        W.ERA5(None, None, cfg)


# ---- stages -----------------------------------------------------------------------------------------
def test_weather_and_link_stages(ctx):  # noqa: F811
    ctx.weather = W.ERA5(FakeBackend(), ctx.cache, load_config("weather.yaml"))
    tw = tweets()
    counts = pipeline.run_until(ctx, "link", tw)
    assert counts["weather"]["done"] == 6 and counts["weather"]["skipped"] == 2
    links = {r["tweet_id"]: r for r in ctx.store("link").read("e1")}
    l1, l2, l3, l4, l5, l6, l7, _l8 = (links[t.tweet_id] for t in tw)
    assert l1["status"] == "linked" and len(l1["links"]) == 1
    row = l1["links"][0]
    assert row["site"]["site_id"] == "4578737" and row["window_end_ms"] <= row["tweet_time_ms"]
    assert row["models"] == {"reader": "Qwen/Qwen3.5-9B"}             # settled by the gazetteer: no Resolver
    assert row["reason"] == "crisis; auto" and row["site"]["roles"] == ["event_site"]
    assert l2["status"] == "linked" and l2["links"][0]["site"]["tier"] == "B"
    assert l3["status"] == "dropped" and l3["drop"]["reason_code"] == "no_path1_mention"
    assert [x["reason"] for x in l4["links"]] == ["crisis; auto", 'crisis; picked; resolver "r"']
    assert len(l5["links"]) == 1 and "covers Conway, Socastee" in l5["links"][0]["reason"]
    assert l6["status"] == "dropped" and l6["drop"]["reason_code"] == "out_of_window"
    assert l7["links"][0]["models"] == {"reader": "Qwen/Qwen3.5-9B", "resolver": "Qwen/Qwen3.5-9B"}
    assert [x["site"]["site_id"] for x in l7["links"]] == ["4469160", "4145381"]


def test_link_drops_incomplete_weather(ctx):  # noqa: F811
    ctx.weather = W.ERA5(FakeBackend(drop_hours=1), ctx.cache, load_config("weather.yaml"))
    pipeline.run_until(ctx, "link", tweets())
    l1 = {r["tweet_id"]: r for r in ctx.store("link").read("e1")}[tweets()[0].tweet_id]
    assert l1["status"] == "dropped" and l1["drop"]["stage"] == "weather"
    assert l1["drop"]["reason_code"] == "weather_missing"


# ---- CSV export ------------------------------------------------------------------------------------
def _export():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("export_csv", Path(__file__).parents[1] / "scripts/export_csv.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex


def test_export_labels_follow_original_rules():
    ex = _export()
    assert ex.labels("not_humanitarian", "Hurricane") == {
        "label_useful": "not_humanitarian", "label_urgent": "not_humanitarian", "label_sudden": "Not_Crisis_period"}
    assert ex.labels("rescue_volunteering_or_donation_effort", "Flood")["label_urgent"] == "not_urgent"
    assert ex.labels("caution_and_advice", "Hurricane") == {
        "label_useful": "useful", "label_urgent": "urgent", "label_sudden": "Non_Sudden_Crisis"}
    assert ex.labels("injured_or_dead_people", "Wildfire")["label_sudden"] == "Sudden_Crisis"


def test_export_window_text_is_numpy_style():
    import numpy as np
    ex = _export()
    values = {name: [float(i * 10 + j) for i in range(20)] for j, (name, _) in enumerate(ex.FEATURES)}
    s = ex.window_text(values)
    assert "," not in s and s.count("[") == 21
    flat = np.array(s.replace("[", " ").replace("]", " ").split(), dtype=float).reshape(20, len(ex.FEATURES))
    assert flat[0, 1] == 1.0 and flat[19, 0] == 190.0
