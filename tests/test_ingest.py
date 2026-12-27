"""采集层测试：解析、缓存命中、离线缺失报错、多城市拼接（不联网）。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from aqi import config, ingest

AIR_PAYLOAD = {
    "hourly": {
        "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
        "pm2_5": [30.0, 35.0],
        "pm10": [50.0, 55.0],
        "carbon_monoxide": [400.0, 420.0],
        "nitrogen_dioxide": [20.0, 21.0],
        "sulphur_dioxide": [5.0, 6.0],
        "ozone": [80.0, 78.0],
    }
}
WX_PAYLOAD = {
    "hourly": {
        "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
        "temperature_2m": [20.0, 21.5],
        "relative_humidity_2m": [70.0, 68.0],
        "wind_speed_10m": [3.0, 4.0],
        "wind_direction_10m": [90.0, 120.0],
        "precipitation": [0.0, 0.2],
        "surface_pressure": [1010.0, 1009.5],
    }
}


def test_to_frame_maps_columns():
    df = ingest._to_frame(AIR_PAYLOAD, config.AIR_VARS, "三亚")
    assert list(df.columns) == ["city", "time", "pm25", "pm10", "co", "no2", "so2", "o3"]
    assert df["pm25"].tolist() == [30.0, 35.0]
    assert df["city"].unique().tolist() == ["三亚"]


def test_to_frame_raises_on_bad_payload():
    with pytest.raises(ingest.IngestError):
        ingest._to_frame({"hourly": {}}, config.AIR_VARS, "三亚")


def test_fetch_city_uses_cache(tmp_path, monkeypatch):
    (tmp_path / "三亚_air.json").write_text(json.dumps(AIR_PAYLOAD), encoding="utf-8")
    (tmp_path / "三亚_weather.json").write_text(json.dumps(WX_PAYLOAD), encoding="utf-8")

    def _boom(*args, **kwargs):
        raise AssertionError("缓存命中时不应发起网络请求")

    monkeypatch.setattr(ingest, "_http_json", _boom)
    df = ingest.fetch_city("三亚", 18.2, 109.5, raw_dir=tmp_path)
    assert len(df) == 2
    assert {"pm25", "temp", "wind_dir"} <= set(df.columns)
    assert df["time"].dtype.kind == "M"


def test_fetch_city_offline_without_cache_raises(tmp_path):
    with pytest.raises(ingest.IngestError):
        ingest.fetch_city("三亚", 18.2, 109.5, raw_dir=tmp_path, offline=True)


def test_fetch_city_writes_cache(tmp_path, monkeypatch):
    calls = []

    def fake(url, params, **_):
        calls.append(url)
        return AIR_PAYLOAD if "air-quality" in url else WX_PAYLOAD

    monkeypatch.setattr(ingest, "_http_json", fake)
    ingest.fetch_city("测试市", 1.0, 2.0, raw_dir=tmp_path)
    assert (tmp_path / "测试市_air.json").exists()
    assert (tmp_path / "测试市_weather.json").exists()
    assert len(calls) == 2

    # 第二次应完全走缓存
    calls.clear()
    ingest.fetch_city("测试市", 1.0, 2.0, raw_dir=tmp_path)
    assert calls == []


def test_load_all_concatenates_cities(tmp_path):
    for name in ("甲市", "乙市"):
        (tmp_path / f"{name}_air.json").write_text(json.dumps(AIR_PAYLOAD), encoding="utf-8")
        (tmp_path / f"{name}_weather.json").write_text(json.dumps(WX_PAYLOAD), encoding="utf-8")

    cities = {"甲市": (1.0, 2.0), "乙市": (3.0, 4.0)}
    df = ingest.load_all(cities=cities, raw_dir=tmp_path, offline=True)
    assert set(df["city"]) == {"甲市", "乙市"}
    assert len(df) == 4
    assert df.groupby("city")["time"].apply(lambda s: s.is_monotonic_increasing).all()


def test_save_raw_roundtrip(tmp_path):
    df = ingest._to_frame(AIR_PAYLOAD, config.AIR_VARS, "三亚")
    path = ingest.save_raw(df, tmp_path / "raw.csv")
    back = pd.read_csv(path)
    assert len(back) == 2
