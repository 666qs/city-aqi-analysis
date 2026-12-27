"""清洗层测试：AQI 口径、异常值处理、缺失插补边界、去重。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqi import clean


class TestIAQI:
    def test_pm25_boundary_values(self):
        # HJ 633-2012 表1：PM2.5 = 35 μg/m³ 对应 IAQI 50，75 对应 100
        s = pd.Series([0.0, 35.0, 75.0, 115.0, 150.0, 250.0])
        got = clean.iaqi(s, "pm25").round(2).tolist()
        assert got == [0.0, 50.0, 100.0, 150.0, 200.0, 300.0]

    def test_pm25_linear_interpolation(self):
        # 35~75 区间线性插值：55 μg/m³ -> 75
        assert clean.iaqi(pd.Series([55.0]), "pm25").iloc[0] == pytest.approx(75.0)

    def test_co_unit_conversion(self):
        # 国标 CO 分档以 mg/m³ 计，本项目浓度是 μg/m³，1000 μg/m³ = 1 mg/m³ -> IAQI 25
        assert clean.iaqi(pd.Series([1000.0]), "co").iloc[0] == pytest.approx(25.0)

    def test_upper_clip(self):
        assert clean.iaqi(pd.Series([5000.0]), "pm25").iloc[0] == 500.0

    def test_nan_passthrough(self):
        assert np.isnan(clean.iaqi(pd.Series([np.nan]), "pm25").iloc[0])


class TestAqiLevel:
    @pytest.mark.parametrize(
        "value,expected",
        [(20, "优"), (50, "优"), (51, "良"), (100, "良"), (120, "轻度污染"),
         (180, "中度污染"), (260, "重度污染"), (420, "严重污染")],
    )
    def test_levels(self, value, expected):
        assert clean.aqi_level(value) == expected

    def test_nan_level(self):
        assert clean.aqi_level(np.nan) == "无数据"


class TestCleanPipeline:
    def test_duplicates_removed(self, hourly_df):
        doubled = pd.concat([hourly_df, hourly_df.head(10)], ignore_index=True)
        out, qr = clean.clean(doubled)
        assert qr.dup_removed == 10

    def test_out_of_physical_range_becomes_nan_then_filled(self, hourly_df):
        df = hourly_df.copy()
        idx = df.index[df["city"] == "三亚"][5]
        df.loc[idx, "pm25"] = 9999.0  # 明显超物理上限
        out, qr = clean.clean(df)
        assert qr.clipped.get("pm25", 0) == 1
        # 单点异常被裁剪后由相邻小时插补，不留 NaN
        assert out["pm25"].isna().sum() == 0

    def test_long_gap_is_dropped_not_fabricated(self, hourly_df):
        df = hourly_df.copy()
        part = df["city"] == "北京"
        positions = df.index[part][100:120]
        df.loc[positions, "pm25"] = np.nan
        out, qr = clean.clean(df)
        # 连续 20 小时缺口远超插补上限，应有行被丢弃
        assert qr.dropped_rows >= 15

    def test_output_has_aqi_columns(self, cleaned_df):
        for col in ("aqi", "aqi_level", "primary_pollutant"):
            assert col in cleaned_df.columns
        assert cleaned_df["aqi"].between(0, 500).all()

    def test_time_is_dense_hourly(self, cleaned_df):
        part = cleaned_df[cleaned_df["city"] == "三亚"].sort_values("time")
        deltas = part["time"].diff().dropna().unique()
        assert list(deltas) == [pd.Timedelta("1h")]

    def test_no_duplicate_city_time(self, cleaned_df):
        dup = cleaned_df.duplicated(subset=["city", "time"]).sum()
        assert dup == 0


class TestDailySummary:
    def test_daily_aqi_from_daily_mean(self, cleaned_df):
        daily = clean.daily_summary(cleaned_df)
        assert {"city", "time", "aqi_daily", "aqi_level"} <= set(daily.columns)
        assert len(daily) == cleaned_df.groupby(["city", cleaned_df["time"].dt.date]).ngroups
