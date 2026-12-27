"""特征工程层：时间特征、滞后特征、滚动统计、气象派生特征、城市哑变量。

防泄漏原则
----------
预测目标为 t+h 时刻的 PM2.5，所有滞后/滚动特征一律只用 t 及以前的信息：
先 shift(lag)，再 rolling，保证第 t 行的特征里不含 y(t+1)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "pm25"

# 参与滞后与滚动统计的源列
LAG_COLS = ["pm25", "pm10", "no2", "o3", "co", "temp", "rh", "wind_speed", "pressure"]
LAGS = (1, 2, 3, 6, 12, 24)
ROLL_WINDOWS = (3, 6, 24)
ROLL_COLS = ["pm25", "pm10", "no2"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    t = df["time"]
    df["hour"] = t.dt.hour
    df["month"] = t.dt.month
    df["dayofweek"] = t.dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["dayofyear"] = t.dt.dayofyear
    # 季节性用正余弦编码，避免 12 月与 1 月被当成相距最远的两个点
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


def add_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rad = np.deg2rad(pd.to_numeric(df["wind_dir"], errors="coerce"))
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    # 静风占比：风速 < 1 m/s 时污染物易累积
    df["is_calm"] = (pd.to_numeric(df["wind_speed"], errors="coerce") < 1.0).astype("float")
    return df


def add_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    df = df.copy()
    grouped = df.groupby("city", sort=False)
    for col in LAG_COLS:
        if col not in df.columns:
            continue
        for lag in lags:
            df[f"{col}_lag{lag}"] = grouped[col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = ROLL_WINDOWS,
    cols: list[str] | None = None,
) -> pd.DataFrame:
    """滚动均值/标准差。用 transform 保证结果按索引对齐，不依赖分组顺序。"""
    df = df.copy()
    cols = cols or ROLL_COLS
    g = df.groupby("city", sort=False)
    for col in cols:
        if col not in df.columns:
            continue
        for w in windows:
            min_periods = max(2, w // 2)

            def _roll_mean(s: pd.Series, _w: int = w, _mp: int = min_periods) -> pd.Series:
                # 先 shift(1) 再 rolling：窗口内只含 t-1 及更早的值
                return s.shift(1).rolling(_w, min_periods=_mp).mean()

            def _roll_std(s: pd.Series, _w: int = w, _mp: int = min_periods) -> pd.Series:
                return s.shift(1).rolling(_w, min_periods=_mp).std()

            df[f"{col}_roll{w}_mean"] = g[col].transform(_roll_mean)
            df[f"{col}_roll{w}_std"] = g[col].transform(_roll_std)
    return df


def add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    """一阶差分，刻画"正在变好还是变差"的趋势。"""
    df = df.copy()
    grouped = df.groupby("city", sort=False)
    for col in ("pm25", "pm10", "temp"):
        if col not in df.columns:
            continue
        df[f"{col}_diff1"] = grouped[col].diff(1)
        df[f"{col}_diff3"] = grouped[col].diff(3)
    return df


def add_city_dummies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dummies = pd.get_dummies(df["city"], prefix="city", dtype="float")
    return pd.concat([df, dummies], axis=1)


def build_dataset(
    df: pd.DataFrame,
    horizon: int = 1,
    target: str = TARGET,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """构造监督学习数据集。

    返回 (X, y, meta)，其中 meta 保留 city/time 便于分组评估与作图。
    行数会比输入少，因为尾部 horizon 行没有标签、头部 24 行没有完整滞后。
    """
    base = (
        df.sort_values(["city", "time"])
        .reset_index(drop=True)
        .pipe(add_time_features)
        .pipe(add_wind_features)
        .pipe(add_lag_features)
        .pipe(add_rolling_features)
        .pipe(add_delta_features)
        .pipe(add_city_dummies)
    )

    y = base.groupby("city", sort=False)[target].shift(-horizon)
    meta = base[["city", "time"]].copy()

    drop_cols = {"city", "time", "aqi", "aqi_level", "primary_pollutant", target}
    feature_cols = [c for c in base.columns if c not in drop_cols]
    X = base[feature_cols].copy()

    valid = y.notna() & X.notna().all(axis=1)
    X = X.loc[valid].astype("float64").reset_index(drop=True)
    y = y.loc[valid].astype("float64").reset_index(drop=True)
    meta = meta.loc[valid].reset_index(drop=True)
    return X, y, meta


def describe_features(X: pd.DataFrame) -> pd.DataFrame:
    """特征清单，用于详细设计文档与答辩时说明"每个特征为什么在"。"""
    rows = []
    for col in X.columns:
        if "lag" in col:
            kind, desc = "滞后", "历史同期值"
        elif "roll" in col:
            kind, desc = "滚动", "滑动窗口均值/标准差"
        elif "diff" in col:
            kind, desc = "差分", "短期变化量"
        elif col.startswith("city_"):
            kind, desc = "类别", "城市哑变量"
        elif col in ("hour", "month", "dayofweek", "dayofyear"):
            kind, desc = "时间", "周期刻度"
        elif "sin" in col or "cos" in col:
            kind, desc = "周期", "正余弦编码"
        else:
            kind, desc = "原始", "当期观测值"
        rows.append({"feature": col, "kind": kind, "meaning": desc})
    return pd.DataFrame(rows)
