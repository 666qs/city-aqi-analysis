"""清洗层：单位统一、异常值裁剪、重复时间戳处理、短缺口插补、AQI 计算。

清洗规则全部可被单测覆盖；每一步都会写回 QualityReport，最终产出清洗报告。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


@dataclass
class QualityReport:
    rows_in: int = 0
    rows_out: int = 0
    dup_removed: int = 0
    clipped: dict[str, int] = field(default_factory=dict)
    interpolated: dict[str, int] = field(default_factory=dict)
    dropped_rows: int = 0
    missing_rate_in: dict[str, float] = field(default_factory=dict)
    missing_rate_out: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "dup_removed": self.dup_removed,
            "clipped": self.clipped,
            "interpolated": self.interpolated,
            "dropped_rows": self.dropped_rows,
            "missing_rate_in": self.missing_rate_in,
            "missing_rate_out": self.missing_rate_out,
        }

    def summary(self) -> str:
        return (
            f"输入 {self.rows_in} 行 -> 输出 {self.rows_out} 行；"
            f"去重 {self.dup_removed} 行，裁剪 {sum(self.clipped.values())} 个异常值，"
            f"插补 {sum(self.interpolated.values())} 个缺失值，丢弃 {self.dropped_rows} 行；"
            f"整体缺失率 {self.missing_rate_in.get('__all__', 0):.3%} -> "
            f"{self.missing_rate_out.get('__all__', 0):.3%}"
        )


VALUE_COLS = list(config.VALUE_BOUNDS)
POLLUTANTS = ["pm25", "pm10", "co", "no2", "so2", "o3"]


def _clip_bounds(df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
    """把超出物理合理区间的值置为 NaN（而非截断到边界），避免制造假峰值。"""
    df = df.copy()
    for col, (lo, hi) in config.VALUE_BOUNDS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        bad = series.notna() & ((series < lo) | (series > hi))
        n_bad = int(bad.sum())
        if n_bad:
            report.clipped[col] = n_bad
        df[col] = series.mask(bad)
    return df


def _interpolate_short_gaps(df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
    """按城市分组，对 ≤MAX_INTERPOLATE_GAP 小时的缺口做时间插值，超长缺口保持缺失。"""
    df = df.copy()
    frames = []
    for city, part in df.groupby("city", sort=False):
        part = part.set_index("time").sort_index()
        full_index = pd.date_range(part.index.min(), part.index.max(), freq="h")
        part = part.reindex(full_index)
        part["city"] = city
        for col in VALUE_COLS:
            if col not in part.columns:
                continue
            before = part[col].isna()
            if not before.any():
                continue
            # limit 表示"最多连续插补几个点"，超过即保留 NaN
            filled = part[col].interpolate(method="time", limit=config.MAX_INTERPOLATE_GAP)
            n_fill = int((before & filled.notna()).sum())
            if n_fill:
                report.interpolated[col] = report.interpolated.get(col, 0) + n_fill
            part[col] = filled
        frames.append(part.reset_index().rename(columns={"index": "time"}))
    out = pd.concat(frames, ignore_index=True)
    return out


def _missing_rate(df: pd.DataFrame) -> dict[str, float]:
    rate = {c: float(df[c].isna().mean()) for c in VALUE_COLS if c in df.columns}
    rate["__all__"] = float(df[VALUE_COLS].isna().to_numpy().mean())
    return {k: round(v, 6) for k, v in rate.items()}


IAQI_BREAKPOINTS = {
    # 浓度上限, IAQI 上限；一一对应分段线性
    "pm25": ([0, 35, 75, 115, 150, 250, 350, 500], [0, 50, 100, 150, 200, 300, 400, 500]),
    "pm10": ([0, 50, 150, 250, 350, 420, 500, 600], [0, 50, 100, 150, 200, 300, 400, 500]),
    "no2": ([0, 40, 80, 180, 280, 565, 750, 940], [0, 50, 100, 150, 200, 300, 400, 500]),
    "so2": ([0, 50, 150, 475, 800, 1600, 2100, 2620], [0, 50, 100, 150, 200, 300, 400, 500]),
    "co": ([0, 2, 4, 14, 24, 36, 48, 60], [0, 50, 100, 150, 200, 300, 400, 500]),
    "o3": ([0, 100, 160, 215, 265, 800, 1000, 1200], [0, 50, 100, 150, 200, 300, 400, 500]),
}


def iaqi(concentration: pd.Series, pollutant: str) -> pd.Series:
    """按 HJ 633-2012 分段线性计算单项空气质量指数（IAQI）。

    CO 的浓度单位在本项目为 μg/m³，而标准表以 mg/m³ 给出，因此先做单位换算。
    """
    c = pd.to_numeric(concentration, errors="coerce")
    if pollutant == "co":
        c = c / 1000.0
    bp_conc, bp_iaqi = IAQI_BREAKPOINTS[pollutant]
    bp_conc = np.asarray(bp_conc, dtype=float)
    bp_iaqi = np.asarray(bp_iaqi, dtype=float)
    values = np.interp(c.to_numpy(dtype=float), bp_conc, bp_iaqi)
    out = pd.Series(values, index=c.index)
    return out.clip(upper=500.0)


def aqi_from_row(row: pd.Series) -> float:
    """AQI = max(各污染物 IAQI)；任一污染物缺测时忽略该项。"""
    vals = []
    for pol in POLLUTANTS:
        if pol in row and pd.notna(row[pol]):
            vals.append(float(iaqi(pd.Series([row[pol]]), pol).iloc[0]))
    return max(vals) if vals else np.nan


def aqi_level(value: float) -> str:
    if pd.isna(value):
        return "无数据"
    for upper, name in config.AQI_LEVELS:
        if value <= upper:
            return name
    return "严重污染"


def add_aqi(df: pd.DataFrame) -> pd.DataFrame:
    """逐行计算 AQI 与等级（按小时浓度近似，报告中已声明该口径）。"""
    df = df.copy()
    iq = {pol: iaqi(df[pol], pol) for pol in POLLUTANTS if pol in df.columns}
    if not iq:
        raise ValueError("缺少污染物列，无法计算 AQI")
    df["aqi"] = pd.concat(iq.values(), axis=1).max(axis=1).round(1)
    df["aqi_level"] = df["aqi"].map(aqi_level)
    # 首要污染物：IAQI 最大的那一项
    df["primary_pollutant"] = (
        pd.concat(iq.values(), axis=1)
        .idxmax(axis=1)
        .map({c: c.upper() for c in iq})
    )
    return df


def clean(df: pd.DataFrame, report: QualityReport | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """主清洗流程：类型规范 -> 去重 -> 裁剪 -> 补缺口 -> 丢弃关键缺测行 -> AQI。"""
    report = report or QualityReport()
    report.rows_in = len(df)
    df = df.copy()

    df["time"] = pd.to_datetime(df["time"])
    df["city"] = df["city"].astype(str)
    for col in VALUE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    report.missing_rate_in = _missing_rate(df)

    before = len(df)
    df = df.drop_duplicates(subset=["city", "time"]).sort_values(["city", "time"])
    report.dup_removed = before - len(df)

    df = _clip_bounds(df, report)
    df = _interpolate_short_gaps(df, report)

    # 关键字段（PM2.5 与气温）缺测的行直接丢弃：既无法建模也无法作为标签
    before = len(df)
    df = df.dropna(subset=["pm25", "temp"]).reset_index(drop=True)
    report.dropped_rows = before - len(df)

    df = add_aqi(df)
    report.rows_out = len(df)
    report.missing_rate_out = _missing_rate(df)
    return df, report


def daily_summary(df: pd.DataFrame) -> pd.DataFrame:
    """按城市-日聚合：日均浓度、日 AQI（由日均浓度计算，符合日报口径）。"""
    g = df.groupby(["city", pd.Grouper(key="time", freq="D")])
    daily = g.agg(
        pm25=("pm25", "mean"),
        pm10=("pm10", "mean"),
        temp=("temp", "mean"),
        wind_speed=("wind_speed", "mean"),
        rh=("rh", "mean"),
    ).reset_index()
    daily["aqi_daily"] = [
        aqi_from_row(pd.Series({"pm25": r.pm25, "pm10": r.pm10})) for r in daily.itertuples()
    ]
    daily["aqi_level"] = daily["aqi_daily"].map(aqi_level)
    return daily
