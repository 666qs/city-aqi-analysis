"""特征层测试：滞后与滚动的"只用过去"性质、行数对齐、城市隔离。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aqi import features


def test_lag_is_previous_hour_within_city(cleaned_df):
    out = features.add_lag_features(cleaned_df).sort_values(["city", "time"])
    part = out[out["city"] == "三亚"].reset_index(drop=True)
    # lag1 应该等于上一行的当期值
    assert np.allclose(part["pm25_lag1"].iloc[1:].to_numpy(), part["pm25"].iloc[:-1].to_numpy())


def test_lag_does_not_cross_city_boundary(cleaned_df):
    out = features.add_lag_features(cleaned_df).sort_values(["city", "time"])
    for city in out["city"].unique():
        first = out[out["city"] == city].iloc[0]
        assert pd.isna(first["pm25_lag1"]), f"{city} 的首行不应继承上一个城市的尾值"


def test_rolling_mean_matches_manual_calc(cleaned_df):
    out = features.add_rolling_features(cleaned_df, windows=(3,), cols=["pm25"])
    part = out[out["city"] == "三亚"].sort_values("time").reset_index(drop=True)
    expected = part["pm25"].iloc[1:4].mean()   # 3 小时窗口 = t-3..t-1
    assert part["pm25_roll3_mean"].iloc[4] == pytest.approx(expected, rel=1e-6)


def test_rolling_uses_no_current_value(cleaned_df):
    """把某一行当期 pm25 改成极端值，其自身的滚动均值不应变化（防泄漏）。"""
    base = features.add_rolling_features(cleaned_df, windows=(3,), cols=["pm25"])
    mutated = cleaned_df.copy()
    target_idx = mutated.index[mutated["city"] == "北京"][50]
    mutated.loc[target_idx, "pm25"] = 1e6
    after = features.add_rolling_features(mutated, windows=(3,), cols=["pm25"])
    pos = list(cleaned_df.index).index(target_idx)
    assert base["pm25_roll3_mean"].iloc[pos] == pytest.approx(
        after["pm25_roll3_mean"].iloc[pos], rel=1e-9
    )


def test_dataset_shapes_and_no_nan(dataset):
    X, y, meta = dataset
    assert len(X) == len(y) == len(meta)
    assert not X.isna().any().any()
    assert not y.isna().any()
    # 尾部 horizon 行没有标签，必然少于输入行数
    assert len(X) > 0


def test_feature_matrix_has_expected_families(dataset):
    X, _, _ = dataset
    cols = " ".join(X.columns)
    for token in ("pm25_lag1", "pm25_roll24_mean", "temp", "wind_dir_sin", "hour_sin", "city_"):
        assert token in cols


def test_target_is_next_hour(dataset, cleaned_df):
    X, y, meta = dataset
    part = meta["city"] == "三亚"
    m = meta[part].reset_index(drop=True)
    yy = y[part].reset_index(drop=True)
    source = cleaned_df[cleaned_df["city"] == "三亚"].sort_values("time").reset_index(drop=True)
    idx = source.index[source["time"] == m["time"].iloc[100]][0]
    assert yy.iloc[100] == pytest.approx(source["pm25"].iloc[idx + 1])


def test_describe_features_covers_all_columns(dataset):
    X, _, _ = dataset
    desc = features.describe_features(X)
    assert len(desc) == X.shape[1]
    assert set(desc["kind"]) <= {"滞后", "滚动", "差分", "类别", "时间", "周期", "原始"}


def test_build_dataset_is_deterministic(cleaned_df):
    X1, y1, _ = features.build_dataset(cleaned_df)
    X2, y2, _ = features.build_dataset(cleaned_df)
    assert X1.equals(X2) and y1.equals(y2)
