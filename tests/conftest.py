"""测试公共夹具：用确定性合成数据构造"像真数据"的小时级长表。

合成数据的 PM2.5 由均值 + 日周期 + 季节 + AR(1) 噪声组成，
因此模型必须真的学到滞后结构才能拿到较高 R²，否则相关测试会失败。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_city_series(hours: int = 480, seed: int = 7, base: float = 45.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time = pd.date_range("2024-01-01", periods=hours, freq="h")
    hour = time.hour.to_numpy()
    doy = time.dayofyear.to_numpy()

    diurnal = 8 * np.sin(2 * np.pi * (hour - 7) / 24)
    seasonal = 12 * np.cos(2 * np.pi * (doy - 15) / 365.25)

    ar = np.zeros(hours)
    for i in range(1, hours):
        ar[i] = 0.85 * ar[i - 1] + rng.normal(0, 4.0)

    pm25 = np.clip(base + diurnal + seasonal + ar, 2, None)
    temp = 18 + 10 * np.cos(2 * np.pi * (doy - 15) / 365.25) + rng.normal(0, 1.0, hours)
    rh = np.clip(70 - 1.2 * temp + rng.normal(0, 5, hours), 20, 100)
    wind = np.clip(rng.gamma(2.0, 1.1, hours), 0, 20)

    return pd.DataFrame(
        {
            "time": time,
            "pm25": np.round(pm25, 2),
            "pm10": np.round(pm25 * 1.6 + rng.normal(0, 5, hours), 2),
            "co": np.round(rng.uniform(200, 1200, hours), 2),
            "no2": np.round(15 + 0.35 * pm25 + rng.normal(0, 3, hours), 2),
            "so2": np.round(rng.uniform(3, 30, hours), 2),
            "o3": np.round(np.clip(120 - 0.9 * pm25 + rng.normal(0, 12, hours), 1, None), 2),
            "temp": np.round(temp, 2),
            "rh": np.round(rh, 2),
            "wind_speed": np.round(wind, 2),
            "wind_dir": np.round(rng.uniform(0, 359, hours), 1),
            "precip": np.round(rng.choice([0.0, 0.0, 0.0, 1.2], hours), 2),
            "pressure": np.round(rng.normal(1008, 4, hours), 1),
        }
    )


@pytest.fixture(scope="session")
def hourly_df() -> pd.DataFrame:
    frames = []
    for city, base in zip(["三亚", "北京", "哈尔滨"], [22.0, 55.0, 62.0], strict=True):
        part = make_city_series(hours=480, seed=hash(city) % 1000, base=base)
        part.insert(0, "city", city)
        frames.append(part)
    return pd.concat(frames, ignore_index=True).sort_values(["city", "time"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def cleaned_df(hourly_df) -> pd.DataFrame:
    from aqi import clean

    cleaned, _ = clean.clean(hourly_df)
    return cleaned


@pytest.fixture(scope="session")
def dataset(cleaned_df):
    from aqi import features

    return features.build_dataset(cleaned_df)
